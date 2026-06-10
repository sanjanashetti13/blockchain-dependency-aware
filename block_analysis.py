"""Block KPI summaries for model-analysis dashboards (mirrors main app economics)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from block_builder import (
    build_ai_block,
    build_miner_block,
    calculate_block_size,
    compute_effective_block_limit,
)
from block_economics import (
    build_economic_efficiency_reference,
    build_utility_reference,
    economic_efficiency_score_pct,
    utility_score_pct,
)
from config import (
    BLOCK_SIZE_LIMIT,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
    MODEL_FEATURES,
)
from live_diagnostics import normalize_strategy_score
from metrics import build_efficiency_reference, efficiency_score_pct, summarize_block
from models import predict_rank
from optimizer import optimize_miner_with_ranker
from scoring import HybridScoreCalibrator


def _quality_score_pct(block_df: pd.DataFrame, block_limit_bytes: int) -> float:
    if block_df is None or block_df.empty:
        return 0.0
    total_size = float(calculate_block_size(block_df))
    fill = (total_size / block_limit_bytes) * 100.0 if block_limit_bytes else 0.0
    if "final_score" in block_df.columns:
        hybrid = float(normalize_strategy_score(block_df["final_score"]).mean()) * 100.0
    elif "rank_score" in block_df.columns:
        hybrid = float(normalize_strategy_score(block_df["rank_score"]).mean()) * 100.0
    else:
        hybrid = 50.0
    return float(min(100.0, 0.6 * fill + 0.4 * hybrid))


def summarize_block_record(
    block_record: Optional[dict],
    strategy_label: str,
    refs: Optional[tuple[dict, dict, dict]] = None,
) -> Optional[dict]:
    """Build a KPI row from a session block record (`block_df` inside dict)."""
    if not block_record or block_record.get("block_df") is None:
        return None

    block_df = block_record["block_df"]
    if block_df.empty:
        return None

    limit_used = int(block_record.get("block_size_limit_used") or BLOCK_SIZE_LIMIT)
    metrics = summarize_block(
        block_df,
        block_name=f"{strategy_label} Block",
        score_col="rank_score" if "rank_score" in block_df.columns else "score",
    )
    total_size = float(block_record.get("total_size") or calculate_block_size(block_df))
    avg_latency = block_record.get("avg_latency")
    if avg_latency is None:
        if "predicted_waittime" in block_df.columns:
            avg_latency = float(block_df["predicted_waittime"].mean())
        elif "waittime" in block_df.columns:
            avg_latency = float(block_df["waittime"].mean())
        else:
            avg_latency = float(metrics.get("latency", 0.0) or 0.0)

    summary = {
        "block_name": strategy_label,
        "strategy": strategy_label,
        "tx_count": int(block_record.get("tx_count") or len(block_df)),
        "throughput": int(metrics["throughput"]),
        "total_size": total_size,
        "fill_pct": (total_size / limit_used) * 100.0 if limit_used else 0.0,
        "block_limit_bytes": limit_used,
        "miner_incentive": float(metrics["miner_incentive"]),
        "avg_latency": float(avg_latency),
        "avg_predicted_wait": float(avg_latency),
        "latency": float(metrics.get("latency", avg_latency) or avg_latency),
        "fairness": float(metrics.get("fairness", 0.0) or 0.0),
        "quality_score_pct": _quality_score_pct(block_df, limit_used),
        "throughput_density": float(int(metrics["throughput"]) / max(1.0, total_size)),
        "fee_density": float(float(metrics["miner_incentive"]) / max(1.0, total_size)),
    }

    eff_ref, econ_ref, util_ref = refs if refs else (None, None, None)
    if eff_ref is None:
        eff_ref = build_efficiency_reference([summary])
    if econ_ref is None:
        econ_ref = build_economic_efficiency_reference([summary])
    if util_ref is None:
        util_ref = build_utility_reference([summary])

    summary["efficiency_score_pct"] = efficiency_score_pct(summary, eff_ref)
    summary["economic_efficiency_pct"] = economic_efficiency_score_pct(summary, econ_ref)
    summary["utility_score_pct"] = utility_score_pct(summary, util_ref)
    return summary


def summarize_three_blocks(
    miner_record: Optional[dict],
    ai_record: Optional[dict],
    optimized_record: Optional[dict],
) -> list[dict]:
    """Summaries with shared normalization references across strategies."""
    provisional = []
    for rec, label in (
        (miner_record, "Miner"),
        (ai_record, "AI"),
        (optimized_record, "Optimized"),
    ):
        row = summarize_block_record(rec, label)
        if row:
            provisional.append(row)

    if not provisional:
        return []

    eff_ref = build_efficiency_reference(provisional)
    econ_ref = build_economic_efficiency_reference(provisional)
    util_ref = build_utility_reference(provisional)
    refs = (eff_ref, econ_ref, util_ref)

    out = []
    for rec, label in (
        (miner_record, "Miner"),
        (ai_record, "AI"),
        (optimized_record, "Optimized"),
    ):
        row = summarize_block_record(rec, label, refs=refs)
        if row:
            out.append(row)
    return out


def _ensure_scored_pool(pool: pd.DataFrame, ranker, regressor) -> pd.DataFrame:
    work = pool.copy()
    if "txid" not in work.columns:
        work["txid"] = [f"tx_{i}" for i in range(len(work))]
    if "size" not in work.columns:
        if "weight" in work.columns:
            work["size"] = pd.to_numeric(work["weight"], errors="coerce").fillna(400) / 4
        else:
            work["size"] = 400
    if "fee_rate" not in work.columns and "fee_per_weight" in work.columns:
        work["fee_rate"] = pd.to_numeric(work["fee_per_weight"], errors="coerce").fillna(1.0)
    if "rank_score" not in work.columns and ranker is not None:
        work["rank_score"] = predict_rank(ranker, work, MODEL_FEATURES)
    if regressor is not None:
        scores = regressor.predict(work[MODEL_FEATURES])
        work["score"] = scores
        work["predicted_waittime"] = np.expm1(scores)
    return work


def _block_record(block_df: pd.DataFrame, label: str, block_size_limit: int) -> dict:
    return {
        "block_id": 1,
        "tx_count": len(block_df),
        "total_size": float(calculate_block_size(block_df)),
        "avg_fee_rate": float(block_df["fee_rate"].mean()) if "fee_rate" in block_df.columns else None,
        "avg_latency": float(block_df["predicted_waittime"].mean())
        if "predicted_waittime" in block_df.columns
        else None,
        "block_type": f"{label} Block",
        "block_size_limit_used": block_size_limit,
        "block_df": block_df.copy(),
    }


def build_blocks_from_pool(
    pool: pd.DataFrame,
    ranker,
    regressor,
    *,
    block_size_limit: int = BLOCK_SIZE_LIMIT,
    calibrator: Optional[HybridScoreCalibrator] = None,
) -> Tuple[dict, dict, dict]:
    """Build miner / AI / optimized block records for analysis charts."""
    scored = _ensure_scored_pool(pool, ranker, regressor)
    limit = int(compute_effective_block_limit(scored, block_size_limit=block_size_limit))

    miner_df = build_miner_block(scored, block_size_limit=limit)
    ai_df = build_ai_block(
        scored,
        ranker,
        MODEL_FEATURES,
        rank_weight=HYBRID_RANK_WEIGHT,
        fee_weight=HYBRID_FEE_WEIGHT,
        efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
        latency_weight=HYBRID_LATENCY_WEIGHT,
        calibrator=calibrator,
        block_size_limit=limit,
    )
    opt_df = optimize_miner_with_ranker(
        miner_block=miner_df,
        full_df=scored,
        ranker=ranker,
        features=MODEL_FEATURES,
        removal_rate=0.15,
        rank_weight=HYBRID_RANK_WEIGHT,
        fee_weight=HYBRID_FEE_WEIGHT,
        efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
        latency_weight=HYBRID_LATENCY_WEIGHT,
        calibrator=calibrator,
        block_size_limit=limit,
    )
    return (
        _block_record(miner_df, "Miner", limit),
        _block_record(ai_df, "AI", limit),
        _block_record(opt_df, "Optimized", limit),
    )


def resolve_blocks_for_analysis(
    *,
    miner_record: Optional[dict],
    ai_record: Optional[dict],
    optimized_record: Optional[dict],
    pool: Optional[pd.DataFrame],
    ranker,
    regressor,
    calibrator: Optional[HybridScoreCalibrator] = None,
) -> Tuple[Optional[dict], Optional[dict], Optional[dict], Optional[str]]:
    """
    Prefer dashboard session blocks; otherwise auto-build from live or eval pool.

    Returns (miner, ai, optimized, source_label).
    """
    if (
        miner_record
        and ai_record
        and optimized_record
        and miner_record.get("block_df") is not None
        and ai_record.get("block_df") is not None
        and optimized_record.get("block_df") is not None
    ):
        return miner_record, ai_record, optimized_record, "dashboard"

    if pool is None or pool.empty or ranker is None or regressor is None:
        return None, None, None, None

    try:
        miner, ai, opt = build_blocks_from_pool(pool, ranker, regressor, calibrator=calibrator)
        return miner, ai, opt, "auto_built"
    except Exception:
        return None, None, None, None
