"""Orchestration layer for live mempool inference and block generation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import List, Optional

import pandas as pd
from xgboost import XGBRanker, XGBRegressor

from block_builder import build_ai_block, build_miner_block, calculate_block_size
from blockchain_simulator import SequentialBlockEngine
from config import (
    BLOCK_SIZE_LIMIT,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
    INITIAL_MEMPOOL_TRANSACTIONS,
    LIVE_FEATURE_RECOMPUTE_SECONDS,
    LIVE_FEATURE_DIAGNOSTICS,
    LIVE_FEATURE_EW_ALPHA,
    LIVE_DRIFT_WARN_ZSCORE,
    LIVE_MAX_BLOCKS_PER_CYCLE,
    LIVE_RECENT_TX_LIMIT,
    LIVE_SEQUENTIAL_STRATEGY,
    MIN_REALISTIC_POOL_SIZE,
    MODEL_FEATURES,
    TRAINING_REFERENCE_STATS_PATH,
    SEED_INFERENCE_BATCH_SIZE,
    SEED_MEMPOOL_FROM_DATASET,
)
from feature_engineering import generate_live_features
from live_diagnostics import compute_strategy_divergence, pool_is_realistic
from live_mempool import RollingMempoolState, bootstrap_live_pool, get_live_mempool_snapshot
from utils import ensure_utc, seconds_since, utc_now
from metrics import compare_blocks, summarize_block
from models import apply_live_inference_incremental, load_model
from optimizer import optimize_miner_with_ranker
from scoring import HybridScoreCalibrator
DIAG_FEATURES = (
    "fee_rate",
    "arrival_rank",
    "mempool_density",
    "fee_rank",
    "fee_per_weight",
    "tx_age_seconds",
    "urgency_score",
    "higher_fee_competitor_count",
    "fee_gap_to_pool_max",
    "relative_age_percentile",
)


def _load_training_reference_stats() -> dict:
    if not TRAINING_REFERENCE_STATS_PATH.exists():
        return {}
    try:
        payload = json.loads(TRAINING_REFERENCE_STATS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload.get("feature_reference_stats", {}) if isinstance(payload, dict) else {}


def _build_feature_diagnostics(
    featured: pd.DataFrame,
    previous: Optional[dict] = None,
) -> dict:
    if featured.empty or not LIVE_FEATURE_DIAGNOSTICS:
        return previous or {}
    prev = previous or {}
    ew_prev = prev.get("ew_means", {})
    ew_means: dict[str, float] = {}
    rows = []
    refs = _load_training_reference_stats()
    for col in DIAG_FEATURES:
        if col not in featured.columns:
            continue
        vals = pd.to_numeric(featured[col], errors="coerce").dropna()
        if vals.empty:
            continue
        live_mean = float(vals.mean())
        live_std = float(vals.std()) if len(vals) > 1 else 0.0
        p05 = float(vals.quantile(0.05))
        p95 = float(vals.quantile(0.95))
        prev_ew = float(ew_prev.get(col, live_mean))
        ew_now = (LIVE_FEATURE_EW_ALPHA * live_mean) + ((1 - LIVE_FEATURE_EW_ALPHA) * prev_ew)
        ew_means[col] = float(ew_now)

        ref = refs.get(col, {})
        ref_mean = ref.get("mean")
        ref_std = ref.get("std")
        drift_z = None
        warn = False
        if ref_mean is not None and ref_std not in (None, 0):
            drift_z = float((live_mean - float(ref_mean)) / float(ref_std))
            warn = abs(drift_z) >= LIVE_DRIFT_WARN_ZSCORE
        rows.append(
            {
                "feature": col,
                "live_mean": live_mean,
                "live_std": live_std,
                "live_p05": p05,
                "live_p95": p95,
                "ew_mean": float(ew_now),
                "train_mean": float(ref_mean) if ref_mean is not None else None,
                "train_std": float(ref_std) if ref_std is not None else None,
                "drift_z": drift_z,
                "drift_warn": warn,
            }
        )
    return {"rows": rows, "ew_means": ew_means}



def load_inference_models() -> tuple[XGBRegressor, XGBRanker]:
    """Load persisted models for runtime inference (no retraining)."""
    regressor = load_model("regressor.pkl")
    ranker = load_model("ranker.pkl")
    return regressor, ranker


def prepare_live_batch(snapshot_df: pd.DataFrame) -> pd.DataFrame:
    """Feature-engineer a live mempool snapshot for model inference."""
    if snapshot_df.empty:
        return snapshot_df
    return generate_live_features(snapshot_df)


def _run_live_sequential_drain(
    scored: pd.DataFrame,
    ranker: XGBRanker,
    strategy: str,
    rank_weight: float,
    fee_weight: float,
    efficiency_weight: float,
    latency_weight: float,
    calibrator: Optional[HybridScoreCalibrator],
    removal_rate: float,
) -> List[dict]:
    """Build up to LIVE_MAX_BLOCKS_PER_CYCLE blocks from the local pool (copy)."""
    engine = SequentialBlockEngine(
        ranker=ranker,
        features=MODEL_FEATURES,
        calibrator=calibrator,
        rank_weight=rank_weight,
        fee_weight=fee_weight,
        efficiency_weight=efficiency_weight,
        latency_weight=latency_weight,
        removal_rate=removal_rate,
        max_blocks=LIVE_MAX_BLOCKS_PER_CYCLE,
    )
    engine.initialize_mempool(scored.copy())
    engine.run_until_empty(
        strategy=strategy,
        max_blocks=LIVE_MAX_BLOCKS_PER_CYCLE,
    )
    return engine.blocks


def run_live_ingest_cycle(
    state: Optional[RollingMempoolState] = None,
    regressor: Optional[XGBRegressor] = None,
    ranker: Optional[XGBRanker] = None,
    poll_limit: int = LIVE_RECENT_TX_LIMIT,
) -> dict:
    """
    Poll mempool, accumulate rolling pool, feature-engineer, and run inference.

    Does not build blocks — use dashboard buttons or run_live_block_cycle for that.
    """
    if regressor is None or ranker is None:
        regressor, ranker = load_inference_models()

    snapshot, mempool_stats, rolling_state = get_live_mempool_snapshot(
        state=state,
        limit=poll_limit,
        bootstrap_mode=False,
    )

    pool_size = len(snapshot)
    realistic = pool_is_realistic(pool_size)

    result = {
        "state": rolling_state,
        "mempool_stats": mempool_stats,
        "featured_df": pd.DataFrame(),
        "pool_realistic": realistic,
        "pool_size": pool_size,
        "updated_at": datetime.now(timezone.utc),
    }

    if snapshot.empty:
        return result

    if "txid" in snapshot.columns:
        known_ids = set(snapshot["txid"].astype(str))
        rolling_state.inference_cache = {
            k: v
            for k, v in rolling_state.inference_cache.items()
            if k in known_ids
        }

    featured = prepare_live_batch(snapshot)
    scored = apply_live_inference_incremental(
        featured,
        regressor,
        ranker,
        MODEL_FEATURES,
        inference_cache=rolling_state.inference_cache,
    )

    mempool_stats["pool_realistic"] = realistic
    mempool_stats["batch_added"] = rolling_state.last_batch_added
    result["featured_df"] = scored
    result["mempool_stats"] = mempool_stats
    result["pool_size"] = pool_size
    result["pool_realistic"] = realistic
    return result


def apply_live_inference_batched(
    df: pd.DataFrame,
    regressor: XGBRegressor,
    ranker: XGBRanker,
    features: list[str],
    inference_cache: Optional[dict[str, dict]] = None,
    batch_size: int = SEED_INFERENCE_BATCH_SIZE,
) -> pd.DataFrame:
    """Score large mempools in chunks to limit peak memory use."""
    if df.empty:
        return df

    cache = inference_cache if inference_cache is not None else {}
    parts: list[pd.DataFrame] = []
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start : start + batch_size].copy()
        scored = apply_live_inference_incremental(
            chunk,
            regressor,
            ranker,
            features,
            inference_cache=cache,
        )
        parts.append(scored)
    return pd.concat(parts, ignore_index=True)


def seed_initial_mempool_from_dataset(
    regressor: XGBRegressor,
    ranker: XGBRanker,
    n: int = INITIAL_MEMPOOL_TRANSACTIONS,
) -> dict:
    """
    Build the startup mempool from historical parquet (default 1M transactions).

    Uses a disk cache of featured rows; ML scoring runs once, then is cached in state.
    """
    from mempool_seed import load_or_build_seed_cache, seed_pool_stats

    if not SEED_MEMPOOL_FROM_DATASET:
        return poll_live_mempool_only()

    featured = load_or_build_seed_cache(n=n)
    state = RollingMempoolState()
    if featured.empty:
        return poll_live_mempool_only(state=state)

    scored = apply_live_inference_batched(
        featured,
        regressor,
        ranker,
        MODEL_FEATURES,
        inference_cache=state.inference_cache,
    )
    state.bulk_load_dataframe(scored)

    now = datetime.now(timezone.utc)
    stats = seed_pool_stats(scored)
    stats["pool_realistic"] = pool_is_realistic(len(scored))

    return {
        "state": state,
        "mempool_stats": stats,
        "featured_df": scored,
        "pool_size": len(scored),
        "pool_realistic": pool_is_realistic(len(scored)),
        "updated_at": now,
        "batch_added": len(scored),
        "last_feature_ts": now,
        "poll_only": False,
        "seeded_from_dataset": True,
    }


def _align_scored_to_snapshot(snapshot: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Merge ML score columns onto the full rolling snapshot."""
    if snapshot.empty:
        return scored.copy() if isinstance(scored, pd.DataFrame) else pd.DataFrame()
    if not isinstance(scored, pd.DataFrame) or scored.empty or "txid" not in snapshot.columns:
        return snapshot.copy()
    if "txid" not in scored.columns:
        return snapshot.copy()

    snap_ids = set(snapshot["txid"].astype(str))
    scored_ids = set(scored["txid"].astype(str))
    if len(scored) == len(snapshot) and snap_ids == scored_ids:
        return scored.copy()

    score_cols = [
        c
        for c in scored.columns
        if c
        in (
            "rank_score",
            "score",
            "predicted_waittime",
            "waittime",
            "final_score",
        )
        or c.startswith("normalized_")
    ]
    keep = ["txid"] + [c for c in score_cols if c != "txid"]
    sub = scored[keep].drop_duplicates("txid", keep="last").copy()
    base = snapshot.copy()
    base["txid"] = base["txid"].astype(str)
    sub["txid"] = sub["txid"].astype(str)
    merged = base.merge(sub, on="txid", how="left", suffixes=("", "_scored"))
    for col in score_cols:
        if col == "txid":
            continue
        dup = f"{col}_scored"
        if dup in merged.columns:
            merged[col] = merged[col].combine_first(merged.pop(dup))
    return merged


def poll_live_mempool_only(
    state: Optional[RollingMempoolState] = None,
    poll_limit: int = LIVE_RECENT_TX_LIMIT,
    *,
    bootstrap_mode: bool = False,
    fast_tick: bool = False,
) -> dict:
    """API poll + rolling pool update only (no feature engineering or ML)."""
    if bootstrap_mode:
        snapshot, mempool_stats, rolling_state = bootstrap_live_pool(state=state)
    else:
        snapshot, mempool_stats, rolling_state = get_live_mempool_snapshot(
            state=state,
            limit=poll_limit,
            bootstrap_mode=False,
            fast_tick=fast_tick,
        )
    now = datetime.now(timezone.utc)
    pool_size = len(snapshot)
    mempool_stats["pool_realistic"] = pool_is_realistic(pool_size)
    mempool_stats["batch_added"] = rolling_state.last_batch_added
    return {
        "state": rolling_state,
        "mempool_stats": mempool_stats,
        "featured_df": snapshot,
        "pool_size": pool_size,
        "pool_realistic": pool_is_realistic(pool_size),
        "updated_at": now,
        "batch_added": int(rolling_state.last_batch_added),
        "last_feature_ts": None,
        "poll_only": True,
    }


def run_fast_live_ingest(
    state: Optional[RollingMempoolState] = None,
    regressor: Optional[XGBRegressor] = None,
    ranker: Optional[XGBRanker] = None,
    poll_limit: int = LIVE_RECENT_TX_LIMIT,
    last_feature_ts: Optional[datetime] = None,
    cached_scored: Optional[pd.DataFrame] = None,
    previous_feature_diagnostics: Optional[dict] = None,
) -> dict:
    """
    Fast live ingest for dashboard polling.

    - Always polls mempool API and accumulates tx.
    - Recomputes engineered features on the full pool only every
      LIVE_FEATURE_RECOMPUTE_SECONDS (not every UI tick).
    - Reuses inference cache for unchanged transactions.
    """
    if regressor is None or ranker is None:
        regressor, ranker = load_inference_models()

    snapshot, mempool_stats, rolling_state = get_live_mempool_snapshot(
        state=state,
        limit=poll_limit,
        bootstrap_mode=False,
    )
    pool_size = len(snapshot)
    now = utc_now()
    last_feature_ts = ensure_utc(last_feature_ts)

    if snapshot.empty:
        scored = cached_scored.copy() if cached_scored is not None else pd.DataFrame()
        return {
            "state": rolling_state,
            "mempool_stats": mempool_stats,
            "featured_df": scored,
            "pool_size": pool_size,
            "pool_realistic": pool_is_realistic(pool_size),
            "updated_at": now,
            "batch_added": 0,
            "last_feature_ts": last_feature_ts,
            "feature_diagnostics": previous_feature_diagnostics or {},
        }

    if "txid" in snapshot.columns:
        known_ids = set(snapshot["txid"].astype(str))
        rolling_state.inference_cache = {
            k: v for k, v in rolling_state.inference_cache.items() if k in known_ids
        }

    need_feature_recompute = (
        last_feature_ts is None
        or seconds_since(last_feature_ts, now=now) >= LIVE_FEATURE_RECOMPUTE_SECONDS
        or cached_scored is None
        or len(cached_scored) != pool_size
    )

    feature_ts_out = last_feature_ts
    if need_feature_recompute:
        featured = prepare_live_batch(snapshot)
        feature_ts_out = now
    else:
        featured = cached_scored.copy()

    if need_feature_recompute or rolling_state.last_batch_added > 0:
        scored = apply_live_inference_incremental(
            featured,
            regressor,
            ranker,
            MODEL_FEATURES,
            inference_cache=rolling_state.inference_cache,
        )
    elif cached_scored is not None and not cached_scored.empty:
        scored = cached_scored
    else:
        scored = featured

    scored = _align_scored_to_snapshot(snapshot, scored)

    mempool_stats["pool_realistic"] = pool_is_realistic(pool_size)
    mempool_stats["batch_added"] = rolling_state.last_batch_added

    return {
        "state": rolling_state,
        "mempool_stats": mempool_stats,
        "featured_df": scored,
        "pool_size": pool_size,
        "pool_realistic": pool_is_realistic(pool_size),
        "updated_at": now,
        "batch_added": int(rolling_state.last_batch_added),
        "last_feature_ts": feature_ts_out,
        "feature_diagnostics": _build_feature_diagnostics(
            scored,
            previous=previous_feature_diagnostics,
        ),
    }


def score_existing_snapshot(
    snapshot: pd.DataFrame,
    *,
    state: Optional[RollingMempoolState] = None,
    regressor: Optional[XGBRegressor] = None,
    ranker: Optional[XGBRanker] = None,
    last_feature_ts: Optional[datetime] = None,
    cached_scored: Optional[pd.DataFrame] = None,
    previous_feature_diagnostics: Optional[dict] = None,
    mempool_stats: Optional[dict] = None,
) -> dict:
    """
    Score an already-fetched rolling snapshot (no extra API poll).

    Used by Streamlit UI ticker to avoid duplicate poll requests that can cause
    brief feed stalls and visible buffering.
    """
    if regressor is None or ranker is None:
        regressor, ranker = load_inference_models()

    rolling_state = state or RollingMempoolState()
    now = utc_now()
    stats = dict(mempool_stats or {})
    pool_size = len(snapshot)
    last_feature_ts = ensure_utc(last_feature_ts)

    if snapshot.empty:
        scored = cached_scored.copy() if cached_scored is not None else pd.DataFrame()
        stats["pool_realistic"] = pool_is_realistic(pool_size)
        stats["batch_added"] = 0
        return {
            "state": rolling_state,
            "mempool_stats": stats,
            "featured_df": scored,
            "pool_size": pool_size,
            "pool_realistic": pool_is_realistic(pool_size),
            "updated_at": now,
            "batch_added": 0,
            "last_feature_ts": last_feature_ts,
            "feature_diagnostics": previous_feature_diagnostics or {},
        }

    if "txid" in snapshot.columns:
        known_ids = set(snapshot["txid"].astype(str))
        rolling_state.inference_cache = {
            k: v for k, v in rolling_state.inference_cache.items() if k in known_ids
        }

    need_feature_recompute = (
        last_feature_ts is None
        or seconds_since(last_feature_ts, now=now) >= LIVE_FEATURE_RECOMPUTE_SECONDS
        or cached_scored is None
        or len(cached_scored) != pool_size
    )

    feature_ts_out = last_feature_ts
    if need_feature_recompute:
        featured = prepare_live_batch(snapshot)
        feature_ts_out = now
    else:
        featured = cached_scored.copy()

    if need_feature_recompute or rolling_state.last_batch_added > 0:
        scored = apply_live_inference_incremental(
            featured,
            regressor,
            ranker,
            MODEL_FEATURES,
            inference_cache=rolling_state.inference_cache,
        )
    elif cached_scored is not None and not cached_scored.empty:
        scored = cached_scored
    else:
        scored = featured

    scored = _align_scored_to_snapshot(snapshot, scored)
    stats["pool_realistic"] = pool_is_realistic(pool_size)
    stats["batch_added"] = int(rolling_state.last_batch_added)
    stats["rolling_count"] = int(pool_size)

    return {
        "state": rolling_state,
        "mempool_stats": stats,
        "featured_df": scored,
        "pool_size": pool_size,
        "pool_realistic": pool_is_realistic(pool_size),
        "updated_at": now,
        "batch_added": int(rolling_state.last_batch_added),
        "last_feature_ts": feature_ts_out,
        "feature_diagnostics": _build_feature_diagnostics(
            scored,
            previous=previous_feature_diagnostics,
        ),
    }


def run_live_block_cycle(
    state: Optional[RollingMempoolState] = None,
    regressor: Optional[XGBRegressor] = None,
    ranker: Optional[XGBRanker] = None,
    poll_limit: int = LIVE_RECENT_TX_LIMIT,
    removal_rate: float = 0.1,
    rank_weight: float = HYBRID_RANK_WEIGHT,
    fee_weight: float = HYBRID_FEE_WEIGHT,
    efficiency_weight: float = HYBRID_EFFICIENCY_WEIGHT,
    latency_weight: float = HYBRID_LATENCY_WEIGHT,
    calibrator: Optional[HybridScoreCalibrator] = None,
) -> dict:
    """
    End-to-end live cycle:
    poll -> accumulate pool -> features -> inference -> blocks -> optional chain drain.
    """
    if regressor is None or ranker is None:
        regressor, ranker = load_inference_models()

    if calibrator is None:
        calibrator = HybridScoreCalibrator.load_or_none()

    ingest = run_live_ingest_cycle(
        state=state,
        regressor=regressor,
        ranker=ranker,
        poll_limit=poll_limit,
    )

    rolling_state = ingest["state"]
    mempool_stats = ingest["mempool_stats"]
    scored = ingest["featured_df"]
    pool_size = ingest["pool_size"]
    realistic = ingest["pool_realistic"]

    empty_result = {
        **ingest,
        "miner_block": pd.DataFrame(),
        "ai_block": pd.DataFrame(),
        "optimized_block": pd.DataFrame(),
        "comparison": pd.DataFrame(),
        "divergence": {},
        "live_chain_blocks": [],
        "live_chain_summary": pd.DataFrame(),
    }

    if scored.empty or not realistic:
        return empty_result

    miner_block = build_miner_block(scored)
    ai_block = build_ai_block(
        scored,
        ranker,
        MODEL_FEATURES,
        rank_weight=rank_weight,
        fee_weight=fee_weight,
        efficiency_weight=efficiency_weight,
        latency_weight=latency_weight,
        calibrator=calibrator,
    )
    optimized_block = optimize_miner_with_ranker(
        miner_block=miner_block,
        full_df=scored,
        ranker=ranker,
        features=MODEL_FEATURES,
        removal_rate=removal_rate,
        rank_weight=rank_weight,
        fee_weight=fee_weight,
        efficiency_weight=efficiency_weight,
        latency_weight=latency_weight,
        calibrator=calibrator,
    )

    summaries = {
        "PoW Miner": summarize_block(miner_block, "PoW Miner Block"),
        "AI Ranker": summarize_block(ai_block, "AI Ranker Block", score_col="rank_score"),
        "Optimized": summarize_block(optimized_block, "Optimized Block"),
    }

    divergence = compute_strategy_divergence(miner_block, ai_block, optimized_block)

    live_chain_blocks: List[dict] = []
    live_chain_summary = pd.DataFrame()
    pool_total_bytes = float(scored["size"].sum()) if "size" in scored.columns else 0.0
    if realistic and pool_total_bytes > BLOCK_SIZE_LIMIT:
        live_chain_blocks = _run_live_sequential_drain(
            scored,
            ranker=ranker,
            strategy=LIVE_SEQUENTIAL_STRATEGY,
            rank_weight=rank_weight,
            fee_weight=fee_weight,
            efficiency_weight=efficiency_weight,
            latency_weight=latency_weight,
            calibrator=calibrator,
            removal_rate=removal_rate,
        )
        if live_chain_blocks:
            live_chain_summary = pd.DataFrame(
                [
                    {
                        "block_id": b["block_id"],
                        "tx_count": b["tx_count"],
                        "total_size": b["total_size"],
                        "avg_fee_rate": b["avg_fee_rate"],
                        "remaining_after": None,
                    }
                    for b in live_chain_blocks
                ]
            )
            remaining = pool_size - sum(b["tx_count"] for b in live_chain_blocks)
            if not live_chain_summary.empty:
                live_chain_summary.loc[
                    live_chain_summary.index[-1], "remaining_after"
                ] = max(0, remaining)

    return {
        "state": rolling_state,
        "mempool_stats": mempool_stats,
        "featured_df": scored,
        "miner_block": miner_block,
        "ai_block": ai_block,
        "optimized_block": optimized_block,
        "comparison": compare_blocks(summaries),
        "divergence": divergence,
        "live_chain_blocks": live_chain_blocks,
        "live_chain_summary": live_chain_summary,
        "pool_realistic": realistic,
        "pool_size": pool_size,
        "updated_at": datetime.now(timezone.utc),
    }
