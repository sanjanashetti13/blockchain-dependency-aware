"""Reusable block construction logic for miner and AI flows."""



from __future__ import annotations



from time import perf_counter
from typing import Optional, Sequence
import random



import numpy as np
import pandas as pd

from config import (

    AI_HIGH_SCORE_PERCENTILE,

    BLOCK_CONSTRAINED_FILL_TARGET,

    BLOCK_CONSTRAINED_MIN_LIMIT,

    BLOCK_FULL_POOL_RATIO,

    BLOCK_SIZE_LIMIT,

    HYBRID_DENSITY_WEIGHT,

    HYBRID_EFFICIENCY_WEIGHT,

    HYBRID_FEE_WEIGHT,

    HYBRID_LATENCY_BONUS_WEIGHT,

    HYBRID_RANK_WEIGHT,

    HYBRID_SCORE_COL,

    HYBRID_UTILIZATION_WEIGHT,

    MIN_AI_FEE_RATE_PERCENTILE,

)

from models import predict_rank
from scoring import HybridScoreCalibrator, compute_hybrid_score, _safe_minmax_normalize_local
from feature_engineering import generate_live_features





def calculate_block_size(block_df: pd.DataFrame, size_col: str = "size") -> float:

    """Return total block size from transaction size column."""

    if size_col not in block_df.columns:

        return 0.0

    return float(pd.to_numeric(block_df[size_col], errors="coerce").fillna(0).sum())





def compute_effective_block_limit(

    mempool_df: pd.DataFrame,

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    size_col: str = "size",

) -> int:

    """

    Block byte limit for the next block.



    If the whole mempool fits under BLOCK_SIZE_LIMIT, returns a smaller cap

    (~70% of pool bytes) so miner (fee) and AI (hybrid score) pick different txs.

    """

    pool_bytes = calculate_block_size(mempool_df, size_col=size_col)

    if pool_bytes <= 0:

        return block_size_limit

    if pool_bytes >= block_size_limit * BLOCK_FULL_POOL_RATIO:

        return block_size_limit



    target = int(pool_bytes * BLOCK_CONSTRAINED_FILL_TARGET)

    capped = max(target, BLOCK_CONSTRAINED_MIN_LIMIT)

    return min(capped, block_size_limit - 1, max(pool_bytes - 1, 1))





def greedy_block_fill(

    df: pd.DataFrame,

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    size_col: str = "size",

) -> pd.DataFrame:

    """Greedily fill block while preserving block_size_limit.

    Walks the frame in its current order. Non-positive and non-finite sizes are
    skipped. A row is taken when adding it still fits. This is the same first-fit
    rule as the previous row loop; only the scan avoids building a Series per row.
    """

    if size_col not in df.columns:

        raise ValueError(f"Missing required size column: {size_col}")



    sizes = pd.to_numeric(df[size_col], errors="coerce").to_numpy(dtype=float, copy=False)

    limit = float(block_size_limit)

    current_size = 0.0

    keep: list[int] = []

    for index, tx_size in enumerate(sizes):

        if not np.isfinite(tx_size) or tx_size <= 0:

            continue

        if current_size + tx_size <= limit:

            keep.append(index)

            current_size += tx_size



    if not keep:

        return df.iloc[0:0].reset_index(drop=True)

    return df.iloc[keep].reset_index(drop=True)


def _randomized_greedy_fill(
    df: pd.DataFrame,
    fee_col: str,
    size_col: str,
    block_size_limit: int,
    rng: random.Random,
    shortlist: int = 5,
    weaker: bool = False,
) -> pd.DataFrame:
    """Fill by fee rate, picking at random among the best transactions that still fit.

    ``weaker=True`` draws from the lower half of that shortlist, so the fill
    stays below a strict fee-rate pack when the block cannot hold every candidate.
    """
    work = df.reset_index(drop=True)
    rates = pd.to_numeric(work[fee_col], errors="coerce").to_numpy(dtype=float)
    sizes = pd.to_numeric(work[size_col], errors="coerce").to_numpy(dtype=float)
    order = [
        index
        for index, (rate, size) in enumerate(zip(rates, sizes))
        if np.isfinite(rate) and rate > 0 and np.isfinite(size) and size > 0
    ]
    order.sort(key=lambda index: rates[index], reverse=True)
    chosen: list[int] = []
    used = 0.0
    limit = float(block_size_limit)
    window = max(1, int(shortlist))
    while order:
        fit = [index for index in order if used + sizes[index] <= limit]
        if not fit:
            break
        band = fit[:window]
        if weaker and len(band) > 1:
            band = band[max(1, len(band) // 2):]
        pick = rng.choice(band)
        chosen.append(pick)
        used += float(sizes[pick])
        order.remove(pick)
    if not chosen:
        return work.iloc[0:0].reset_index(drop=True)
    return work.iloc[chosen].reset_index(drop=True)





MINER_BUILDER_VERSION = "miner-fee-rate-greedy-1"


def build_miner_block(

    df: pd.DataFrame,

    fee_col: str = "fee_rate",

    size_col: str = "size",

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    randomize: bool = False,

    seed: int | None = None,

    shortlist: int = 5,

    weaker: bool = False,

) -> pd.DataFrame:

    """Build a miner block by fee rate. Randomized greedy picks among the current best fits."""

    if fee_col not in df.columns:

        raise ValueError(f"Missing required fee column: {fee_col}")



    if randomize:

        rng = random.Random() if seed is None else random.Random(seed)

        block_df = _randomized_greedy_fill(
            df, fee_col, size_col, block_size_limit, rng, shortlist=shortlist, weaker=weaker,
        )

    else:

        df_sorted = df.sort_values(by=fee_col, ascending=False)

        block_df = greedy_block_fill(

            df=df_sorted,

            block_size_limit=block_size_limit,

            size_col=size_col,

        )

    block_df.attrs["block_name"] = "PoW Miner Block"

    block_df.attrs["build_strategy"] = "miner_randomized_greedy" if randomize else "miner_fee"

    return block_df


def ancestor_closed_subset(frame: pd.DataFrame, txids: list[str], graph: dict) -> list[str]:
    """Drop greedy picks whose parents or conflicts are not satisfied.

    Nothing is added. The returned order is a valid ancestor order of the
    surviving picks, so a randomized miner fill cannot keep a child it did
    not pay for.
    """
    from dependency_selector import _topological

    nodes = {str(node["txid"]): node for node in graph.get("nodes") or []}
    present = set(nodes)
    selected = {str(txid) for txid in txids if str(txid) in present}
    fee_of: dict[str, float] = {}
    if isinstance(frame, pd.DataFrame) and not frame.empty and "txid" in frame.columns and "fee" in frame.columns:
        for txid, fee in zip(frame["txid"].astype(str).tolist(), frame["fee"].tolist()):
            try:
                fee_of[txid] = float(fee)
            except (TypeError, ValueError):
                fee_of[txid] = 0.0
    changed = True
    while changed:
        changed = False
        for txid in list(selected):
            parents = (nodes.get(txid) or {}).get("direct_parent_txids") or []
            if any(str(parent) in present and str(parent) not in selected for parent in parents):
                selected.remove(txid)
                changed = True
        for group in graph.get("conflicts") or []:
            members = [str(txid) for txid in group.get("txids") or [] if str(txid) in selected]
            if len(set(members)) < 2:
                continue
            ranked = sorted(set(members), key=lambda txid: (fee_of.get(txid, 0.0), txid))
            for loser in ranked[:-1]:
                selected.discard(loser)
                changed = True
    ordered, error = _topological(sorted(selected), graph)
    if error:
        return []
    return ordered





def _ensure_model_features(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Ensure ranker feature columns exist (engineer on the fly for frozen/live pools)."""
    work = df.copy()
    missing = [f for f in features if f not in work.columns]
    if not missing:
        return work

    if "found_at" not in work.columns:
        work["found_at"] = pd.Timestamp.now(tz="UTC")
    if "weight" not in work.columns and "size" in work.columns:
        work["weight"] = pd.to_numeric(work["size"], errors="coerce") * 4

    try:
        engineered = generate_live_features(work)
    except ValueError:
        return work

    if engineered.empty:
        return work

    if "txid" in work.columns and "txid" in engineered.columns:
        feat_cols = [f for f in features if f in engineered.columns]
        if not feat_cols:
            return work
        eng_sub = engineered[["txid", *feat_cols]].drop_duplicates("txid", keep="last")
        return work.merge(eng_sub, on="txid", how="left", suffixes=("", "_eng"))

    if len(engineered) == len(work):
        for col in features:
            if col in engineered.columns:
                work[col] = engineered[col].values
    return work


def _score_pool_for_ai(

    df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    calibrator: Optional[HybridScoreCalibrator],

    *,

    economic_mode: bool = True,

    latency_bonus_weight: Optional[float] = None,

    reuse_existing_scores: bool = False,

    rank_weight: Optional[float] = None,

) -> pd.DataFrame:

    scored_df = _ensure_model_features(df, features)
    missing = [f for f in features if f not in scored_df.columns]

    if missing:
        if "rank_score" in df.columns and pd.to_numeric(df["rank_score"], errors="coerce").notna().sum() >= 3:
            scored_df = df.copy()
            if "fee_per_weight" not in scored_df.columns and "fee_rate" in scored_df.columns:
                weight = pd.to_numeric(scored_df.get("weight"), errors="coerce")
                fee = pd.to_numeric(scored_df["fee_rate"], errors="coerce")
                scored_df["fee_per_weight"] = np.where(weight > 0, fee / weight, np.nan)
        else:
            raise ValueError(f"Missing required feature columns: {missing}")
    else:
        have_rank = (
            reuse_existing_scores
            and "rank_score" in scored_df.columns
            and pd.to_numeric(scored_df["rank_score"], errors="coerce").notna().any()
        )
        if not have_rank:
            scored_df["rank_score"] = predict_rank(ranker=ranker, df=scored_df, features=features)

    if "rank_score" not in scored_df.columns or scored_df["rank_score"].isna().all():
        if "rank_score" in df.columns:
            scored_df["rank_score"] = pd.to_numeric(df["rank_score"], errors="coerce")
        else:
            raise ValueError("rank_score unavailable for AI block construction")

    bonus_w = HYBRID_LATENCY_BONUS_WEIGHT if latency_bonus_weight is None else latency_bonus_weight
    rank_w = HYBRID_RANK_WEIGHT if rank_weight is None else rank_weight

    scored_df = compute_hybrid_score(
        scored_df,
        rank_weight=rank_w,
        fee_weight=HYBRID_FEE_WEIGHT,
        efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
        density_weight=HYBRID_DENSITY_WEIGHT,
        utilization_weight=HYBRID_UTILIZATION_WEIGHT,
        latency_bonus_weight=bonus_w,
        latency_weight=0.0,
        calibrator=calibrator,
        economic_mode=economic_mode,
        pool_local_blend=0.55,
    )

    return scored_df





def build_ai_block(

    df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    sort_col: str = HYBRID_SCORE_COL,

    size_col: str = "size",

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    rank_weight: Optional[float] = None,

    fee_weight: Optional[float] = None,

    efficiency_weight: Optional[float] = None,

    density_weight: Optional[float] = None,

    latency_weight: Optional[float] = None,

    calibrator: Optional[HybridScoreCalibrator] = None,

    reuse_existing_scores: bool = False,

) -> pd.DataFrame:

    """

    Build AI block using economics-first hybrid scoring (latency is secondary).

    """

    _ = rank_weight, fee_weight, efficiency_weight, density_weight, latency_weight



    scored_df = _score_pool_for_ai(
        df,
        ranker,
        features,
        calibrator,
        economic_mode=True,
        reuse_existing_scores=reuse_existing_scores,
    )

    if sort_col not in scored_df.columns:
        raise ValueError(f"Missing sort column: {sort_col}")

    scored_df[sort_col] = pd.to_numeric(scored_df[sort_col], errors="coerce").fillna(0.0)

    # Drop only extreme low-fee spam; keep pool large enough for tight block packing.
    if MIN_AI_FEE_RATE_PERCENTILE > 0 and "fee_rate" in scored_df.columns:
        fee_cutoff = scored_df["fee_rate"].quantile(MIN_AI_FEE_RATE_PERCENTILE)
        score_high = scored_df[sort_col].quantile(AI_HIGH_SCORE_PERCENTILE)
        if pd.notna(fee_cutoff):
            keep_mask = scored_df["fee_rate"] >= fee_cutoff
            if pd.notna(score_high):
                keep_mask = keep_mask | (scored_df[sort_col] >= score_high)
            filtered = scored_df.loc[keep_mask].copy()
            min_keep = max(int(len(scored_df) * 0.85), 50)
            if len(filtered) >= min_keep:
                scored_df = filtered

    # Pack-friendly ordering: hybrid score, then fee rate, then smaller txs (better fill).
    df_sorted = scored_df.sort_values(
        by=[sort_col, "fee_rate", size_col],
        ascending=[False, False, True],
    )
    block_df = greedy_block_fill(df_sorted, block_size_limit=block_size_limit, size_col=size_col)

    if block_df.empty and block_size_limit > 0:
        # Small byte limits: pack smallest txs with best scores first.
        small_first = scored_df.sort_values(
            by=[sort_col, size_col],
            ascending=[False, True],
        )
        block_df = greedy_block_fill(small_first, block_size_limit=block_size_limit, size_col=size_col)

    block_df.attrs["block_name"] = "AI Ranker Block"

    block_df.attrs["build_strategy"] = "ai_economic_hybrid"

    block_df.attrs["scored_pool"] = scored_df

    return block_df


def build_dependency_aware_ai_block(
    df: pd.DataFrame,
    ranker: object,
    features: Sequence[str],
    capacity: dict,
    *,
    calibrator: Optional[HybridScoreCalibrator] = None,
    model: Optional[dict] = None,
    graph: Optional[dict] = None,
    trace_memory: bool = False,
    learned_ranking: bool = True,
    latency_bonus_weight: Optional[float] = None,
    fee_primary: bool = False,
) -> dict:
    """Score with the existing hybrid pipeline, then select feasible ancestor packages.

    This is the primary dependency-aware AI path. It does not change
    build_ai_block. Hybrid final_score is an experimental ranking signal,
    not a satoshi fee and not a validated waiting time. Graph structure is
    not added to the feature matrix.

    ``learned_ranking=False`` is the ablation. It sets only the rank weight
    to zero. Fee, efficiency, density, utilization, and the latency bonus
    stay at their production values, and the same selector still closes
    ancestors and rejects conflicts.
    """
    from dependency_selector import select_dependency_ml, select_fee_rate_with_score_tiebreak

    started = perf_counter()
    rank_weight = HYBRID_RANK_WEIGHT if learned_ranking else 0.0
    bonus_weight = HYBRID_LATENCY_BONUS_WEIGHT if latency_bonus_weight is None else float(latency_bonus_weight)
    scored = _score_pool_for_ai(
        df,
        ranker,
        features,
        calibrator,
        economic_mode=True,
        rank_weight=rank_weight,
        latency_bonus_weight=bonus_weight,
    )
    score_seconds = perf_counter() - started
    if "txid" in scored.columns and HYBRID_SCORE_COL in scored.columns:
        scores = {
            txid: value
            for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist())
            if txid
        }
    else:
        scores = {}
    if fee_primary:
        result = select_fee_rate_with_score_tiebreak(
            df,
            capacity,
            scores,
            graph=graph,
            trace_memory=trace_memory,
        )
        result["model"] = {
            "active_version": (model or {}).get("active_version"),
            "model_role": (model or {}).get("model_role"),
            "predictions_are_validated": False,
            "ml_fee_optimization_validated": False,
            "ranking_method": "ancestor_fee_rate_ml_tiebreak",
            "selection_policy": (
                "Feasible ancestor packages are ordered by satoshi fee rate. "
                "The hybrid score, including the XGBoost term, breaks equal fee rates only."
            ),
            "warning": (model or {}).get("warning"),
        }
    else:
        result = select_dependency_ml(
            df,
            capacity,
            scores,
            model=model or {},
            graph=graph,
            trace_memory=trace_memory,
        )
    runtime = dict(result.get("runtime") or {})
    runtime["score_seconds"] = score_seconds
    runtime["total_seconds"] = float(runtime.get("total_seconds") or 0) + score_seconds
    result["runtime"] = runtime
    result["ai_role"] = "fee_primary_dependency_aware" if fee_primary else "primary_dependency_aware"
    result["ablation"] = {
        "learned_ranking": bool(learned_ranking),
        "rank_weight": rank_weight,
        "fee_weight": HYBRID_FEE_WEIGHT,
        "efficiency_weight": HYBRID_EFFICIENCY_WEIGHT,
        "density_weight": HYBRID_DENSITY_WEIGHT,
        "utilization_weight": HYBRID_UTILIZATION_WEIGHT,
        "latency_bonus_weight": bonus_weight,
        "definition": (
            "Full AI uses the production hybrid weights, including the learned rank_score term. "
            "The no-ML ablation sets that rank weight to 0 before the positive terms are renormalized. "
            "Fee, efficiency, density, utilization, and the latency bonus stay at their production settings. "
            "Dependency closure and conflict handling are the same selector."
        ),
    }
    if not learned_ranking and not fee_primary:
        model_block = dict(result.get("model") or {})
        model_block["ranking_method"] = "learned_rank_weight_zero"
        model_block["selection_policy"] = (
            "Same ancestor-package greedy as full AI, with the learned rank_score weight set to 0. "
            "The score is still not a satoshi fee."
        )
        result["model"] = model_block
    return result





def build_ai_block_economic_fallback(

    df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    size_col: str = "size",

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    calibrator: Optional[HybridScoreCalibrator] = None,

) -> pd.DataFrame:

    """

    Miner-preserving fallback: maximize fee economics with light ML rank tie-break.

    No latency bonus — avoids latency-minimization scheduling.

    """

    scored_df = _score_pool_for_ai(

        df,

        ranker,

        features,

        calibrator,

        economic_mode=True,

        latency_bonus_weight=0.0,

    )

    fee_norm = _safe_minmax_normalize_local(scored_df["fee_rate"])

    eff_norm = _safe_minmax_normalize_local(scored_df["fee_per_weight"])

    rank_norm = _safe_minmax_normalize_local(scored_df["rank_score"])

    scored_df["economic_sort_score"] = 0.55 * fee_norm + 0.30 * eff_norm + 0.15 * rank_norm

    fee_cutoff = scored_df["fee_rate"].quantile(MIN_AI_FEE_RATE_PERCENTILE)
    pool = scored_df.loc[scored_df["fee_rate"] >= fee_cutoff].copy() if pd.notna(fee_cutoff) else scored_df
    if len(pool) < max(int(len(scored_df) * 0.85), 50):
        pool = scored_df

    pool = pool.sort_values(
        by=["economic_sort_score", "fee_rate", size_col],
        ascending=[False, False, True],
    )

    block_df = greedy_block_fill(pool, block_size_limit=block_size_limit, size_col=size_col)

    block_df.attrs["block_name"] = "AI Ranker Block (economic fallback)"

    block_df.attrs["build_strategy"] = "ai_economic_fallback"

    block_df.attrs["scored_pool"] = scored_df

    return block_df





def build_ai_block_from_miner_seed(

    pool_df: pd.DataFrame,

    miner_block_df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    calibrator: Optional[HybridScoreCalibrator] = None,

    size_col: str = "size",

) -> pd.DataFrame:

    """

    Start from miner block composition, allow only utility-positive replacements.

    """

    miner_ids = set(miner_block_df["txid"].astype(str)) if "txid" in miner_block_df.columns else set()

    scored_pool = _score_pool_for_ai(pool_df, ranker, features, calibrator, economic_mode=True)



    block = miner_block_df.copy()

    block_size = float(calculate_block_size(block, size_col))

    if "txid" not in scored_pool.columns:

        block.attrs["build_strategy"] = "ai_miner_seed_no_txid"

        return block



    candidates = scored_pool[~scored_pool["txid"].astype(str).isin(miner_ids)].copy()

    if candidates.empty:

        block.attrs["build_strategy"] = "ai_miner_seed_unchanged"

        return block



    candidates = candidates.sort_values(HYBRID_SCORE_COL, ascending=False)

    for _, cand in candidates.iterrows():

        cand_size = float(cand[size_col])

        if cand_size <= 0:

            continue

        if block_size + cand_size > block_size_limit:

            continue

        if block.empty or HYBRID_SCORE_COL not in block.columns:

            break

        worst_idx = block[HYBRID_SCORE_COL].idxmin()

        worst = block.loc[worst_idx]

        worst_size = float(worst[size_col])

        if float(cand[HYBRID_SCORE_COL]) <= float(worst[HYBRID_SCORE_COL]):

            continue

        if float(cand.get("fee_rate", 0)) < float(worst.get("fee_rate", 0)) * 0.95:

            continue

        block = block.drop(index=worst_idx)

        block = pd.concat([block, pd.DataFrame([cand])], ignore_index=True)

        block_size = block_size - worst_size + cand_size



    block.attrs["block_name"] = "AI Ranker Block (miner-seeded)"

    block.attrs["build_strategy"] = "ai_miner_seed"

    block.attrs["scored_pool"] = scored_pool

    return block


