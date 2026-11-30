"""Hybrid block optimizer utilities."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import (
    BLOCK_SIZE_LIMIT,
    HYBRID_DENSITY_WEIGHT,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
    HYBRID_SCORE_COL,
    OPTIMIZER_MAX_REPLACEMENT_PCT,
    OPTIMIZER_MIN_MINER_OVERLAP_PCT,
)
from models import predict_rank
from scoring import HybridScoreCalibrator, compute_hybrid_score


def score_block_transactions(
    block_df: pd.DataFrame,
    ranker: object,
    features: Sequence[str],
    score_col: str = HYBRID_SCORE_COL,
    rank_weight: Optional[float] = None,
    fee_weight: Optional[float] = None,
    efficiency_weight: Optional[float] = None,
    density_weight: Optional[float] = None,
    latency_weight: Optional[float] = None,
    calibrator: Optional[HybridScoreCalibrator] = None,
    reuse_existing_scores: bool = False,
) -> pd.DataFrame:
    """Score transactions with ML rank + globally calibrated hybrid final_score."""
    rank_w = HYBRID_RANK_WEIGHT if rank_weight is None else rank_weight
    fee_w = HYBRID_FEE_WEIGHT if fee_weight is None else fee_weight
    eff_w = HYBRID_EFFICIENCY_WEIGHT if efficiency_weight is None else efficiency_weight
    dens_w = HYBRID_DENSITY_WEIGHT if density_weight is None else density_weight
    lat_w = HYBRID_LATENCY_WEIGHT if latency_weight is None else latency_weight

    scored = block_df.copy()
    have_rank = (
        reuse_existing_scores
        and "rank_score" in scored.columns
        and pd.to_numeric(scored["rank_score"], errors="coerce").notna().any()
    )
    if not have_rank:
        scored["rank_score"] = predict_rank(ranker=ranker, df=scored, features=features)
    scored = compute_hybrid_score(
        scored,
        rank_weight=rank_w,
        fee_weight=fee_w,
        efficiency_weight=eff_w,
        density_weight=dens_w,
        latency_weight=lat_w,
        output_col=score_col,
        calibrator=calibrator,
    )
    return scored


def _tx_ids(df: pd.DataFrame) -> set[str]:
    if "txid" in df.columns:
        return set(df["txid"].astype(str))
    return {str(i) for i in df.index}


def remove_low_priority_transactions(
    scored_block_df: pd.DataFrame,
    removal_rate: float = 0.1,
    score_col: str = HYBRID_SCORE_COL,
) -> Tuple[pd.DataFrame, int]:
    """Remove lowest-priority transactions based on hybrid final_score."""
    n = len(scored_block_df)
    if n <= 1:
        return scored_block_df.copy(), 0

    remove_count = int(removal_rate * n)
    remove_count = max(1, remove_count)
    remove_count = min(remove_count, n - 1)

    ranked = scored_block_df.sort_values(by=score_col, ascending=False)
    kept_block = ranked.iloc[:-remove_count].copy()
    return kept_block, remove_count


def refill_block(
    kept_block_df: pd.DataFrame,
    full_df: pd.DataFrame,
    ranker: object,
    features: Sequence[str],
    block_size_limit: int = BLOCK_SIZE_LIMIT,
    size_col: str = "size",
    score_col: str = HYBRID_SCORE_COL,
    rank_weight: Optional[float] = None,
    fee_weight: Optional[float] = None,
    efficiency_weight: Optional[float] = None,
    density_weight: Optional[float] = None,
    latency_weight: Optional[float] = None,
    calibrator: Optional[HybridScoreCalibrator] = None,
    reuse_existing_scores: bool = False,
) -> Tuple[pd.DataFrame, int, float]:
    """
    Refill using hybrid-scored txs from the pool (by txid, not DataFrame index).

    Fills until the full remaining block capacity is used (or no candidates fit),
    so optimized blocks are not artificially underfilled.
    """
    kept_ids = _tx_ids(kept_block_df)
    if "txid" in full_df.columns:
        remaining_pool = full_df[~full_df["txid"].astype(str).isin(kept_ids)].copy()
    else:
        remaining_pool = full_df[~full_df.index.isin(kept_block_df.index)].copy()

    if remaining_pool.empty:
        return kept_block_df.copy(), 0, float(kept_block_df[size_col].sum())

    remaining_pool = score_block_transactions(
        remaining_pool,
        ranker=ranker,
        features=features,
        score_col=score_col,
        rank_weight=rank_weight,
        fee_weight=fee_weight,
        efficiency_weight=efficiency_weight,
        density_weight=density_weight,
        latency_weight=latency_weight,
        calibrator=calibrator,
        reuse_existing_scores=reuse_existing_scores,
    )
    latency_col = "predicted_waittime" if "predicted_waittime" in remaining_pool.columns else "waittime"

    # Candidate utility balances score, fee competitiveness, and latency quality.
    util = remaining_pool.copy()
    util["candidate_size"] = pd.to_numeric(util[size_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    util["score_norm"] = pd.to_numeric(util[score_col], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    util["fee_norm"] = pd.to_numeric(util.get("fee_rate"), errors="coerce").fillna(0.0)
    fee_min = float(util["fee_norm"].min()) if not util.empty else 0.0
    fee_max = float(util["fee_norm"].max()) if not util.empty else 1.0
    if fee_max > fee_min:
        util["fee_norm"] = (util["fee_norm"] - fee_min) / (fee_max - fee_min)
    else:
        util["fee_norm"] = 0.5

    if latency_col in util.columns:
        lat_values = pd.to_numeric(util[latency_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(util[latency_col].median())
        lat_min = float(lat_values.min()) if len(lat_values) else 0.0
        lat_max = float(lat_values.max()) if len(lat_values) else 1.0
        if lat_max > lat_min:
            util["latency_good"] = 1.0 - ((lat_values - lat_min) / (lat_max - lat_min))
        else:
            util["latency_good"] = 0.5
    else:
        util["latency_good"] = 0.5

    util["candidate_utility"] = (
        0.50 * util["score_norm"]
        + 0.30 * util["fee_norm"]
        + 0.20 * util["latency_good"]
    )
    util["utility_per_byte"] = util["candidate_utility"] / util["candidate_size"].replace(0, np.nan)
    util["utility_per_byte"] = util["utility_per_byte"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    remaining_pool = util.sort_values(
        by=["utility_per_byte", score_col, "fee_norm"],
        ascending=False,
    )

    current_size = float(kept_block_df[size_col].sum())
    byte_budget = max(0.0, float(block_size_limit) - current_size)

    sizes = pd.to_numeric(remaining_pool[size_col], errors="coerce").to_numpy(dtype=float, copy=False)
    added_idx: list[int] = []
    added_bytes = 0.0

    for index, tx_size in enumerate(sizes):
        # Same comparisons as the previous row loop, including non-finite sizes.
        if tx_size <= 0:
            continue
        if added_bytes + tx_size > byte_budget:
            continue
        if current_size + tx_size > block_size_limit:
            continue
        added_idx.append(index)
        added_bytes += float(tx_size)
        current_size += float(tx_size)
        if added_bytes >= byte_budget - 1e-9:
            break

    if not added_idx:
        return kept_block_df.copy(), 0, float(kept_block_df[size_col].sum())

    added_df = remaining_pool.iloc[added_idx]
    final_block = pd.concat([kept_block_df, added_df], ignore_index=True)

    return final_block, len(added_df), current_size


def validate_block_constraints(
    block_df: pd.DataFrame,
    block_size_limit: int = BLOCK_SIZE_LIMIT,
    size_col: str = "size",
) -> bool:
    """Check that resulting block size is within configured limit."""
    return float(block_df[size_col].sum()) <= float(block_size_limit)


def optimize_miner_with_ranker(
    miner_block: pd.DataFrame,
    full_df: pd.DataFrame,
    ranker: object,
    features: Sequence[str],
    block_size_limit: int = BLOCK_SIZE_LIMIT,
    removal_rate: float = 0.1,
    size_col: str = "size",
    score_col: str = HYBRID_SCORE_COL,
    rank_weight: Optional[float] = None,
    fee_weight: Optional[float] = None,
    efficiency_weight: Optional[float] = None,
    density_weight: Optional[float] = None,
    latency_weight: Optional[float] = None,
    calibrator: Optional[HybridScoreCalibrator] = None,
    reuse_existing_scores: bool = False,
) -> pd.DataFrame:
    """
    Optimize a miner block with hybrid remove-and-refill flow.

    Uses globally calibrated final_score when calibrator is provided.
    """
    scored_block = score_block_transactions(
        block_df=miner_block,
        ranker=ranker,
        features=features,
        score_col=score_col,
        rank_weight=rank_weight,
        fee_weight=fee_weight,
        efficiency_weight=efficiency_weight,
        density_weight=density_weight,
        latency_weight=latency_weight,
        calibrator=calibrator,
        reuse_existing_scores=reuse_existing_scores,
    )

    n = len(scored_block)
    if n <= 1:
        return scored_block

    bounded_rate = min(float(removal_rate), float(OPTIMIZER_MAX_REPLACEMENT_PCT))
    kept_block, removed_count = remove_low_priority_transactions(
        scored_block_df=scored_block,
        removal_rate=bounded_rate,
        score_col=score_col,
    )

    final_block, _, _ = refill_block(
        kept_block_df=kept_block,
        full_df=full_df,
        ranker=ranker,
        features=features,
        block_size_limit=block_size_limit,
        size_col=size_col,
        score_col=score_col,
        rank_weight=rank_weight,
        fee_weight=fee_weight,
        efficiency_weight=efficiency_weight,
        density_weight=density_weight,
        latency_weight=latency_weight,
        calibrator=calibrator,
        reuse_existing_scores=reuse_existing_scores,
    )

    if not validate_block_constraints(final_block, block_size_limit, size_col):
        raise ValueError("Optimized block exceeds block size limit.")

    miner_ids = _tx_ids(miner_block)
    opt_ids = _tx_ids(final_block)
    overlap = len(miner_ids.intersection(opt_ids)) / max(1, len(miner_ids))
    if overlap < OPTIMIZER_MIN_MINER_OVERLAP_PCT:
        raise ValueError(
            f"Optimized block drifted too far from miner baseline (overlap={overlap:.2f})."
        )

    return final_block
