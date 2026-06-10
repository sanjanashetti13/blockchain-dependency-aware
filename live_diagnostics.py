"""Live block strategy diagnostics and score normalization."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config import MIN_REALISTIC_POOL_SIZE


def normalize_strategy_score(
    values: pd.Series,
    higher_is_better: bool = True,
) -> pd.Series:
    """Min-max normalize scores to [0, 1] for display as quality %."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.dropna().empty:
        return pd.Series([0.5] * len(values), index=values.index)

    lo = float(numeric.min())
    hi = float(numeric.max())
    if hi == lo:
        return pd.Series([0.5] * len(values), index=values.index)

    norm = (numeric - lo) / (hi - lo)
    if not higher_is_better:
        norm = 1.0 - norm
    return norm.clip(0.0, 1.0)


def block_txid_set(block_df: pd.DataFrame) -> set:
    if block_df.empty:
        return set()
    if "txid" in block_df.columns:
        return set(block_df["txid"].astype(str))
    return set(block_df.index.astype(str))


def block_overlap_pct(block_a: pd.DataFrame, block_b: pd.DataFrame) -> float:
    """Percentage of block_a transactions also present in block_b."""
    set_a = block_txid_set(block_a)
    set_b = block_txid_set(block_b)
    if not set_a:
        return 0.0
    return float(len(set_a & set_b) / len(set_a) * 100.0)


def compute_strategy_divergence(
    miner_block: pd.DataFrame,
    ai_block: pd.DataFrame,
    optimized_block: pd.DataFrame,
) -> Dict[str, float | int]:
    """
    Compare three live candidate blocks: overlap, uniqueness, metric deltas.
    """
    blocks = {
        "miner": miner_block,
        "ai": ai_block,
        "optimized": optimized_block,
    }
    unique_counts = {name: len(block_txid_set(df)) for name, df in blocks.items()}

    overlap_miner_ai = block_overlap_pct(miner_block, ai_block)
    overlap_miner_opt = block_overlap_pct(miner_block, optimized_block)
    overlap_ai_opt = block_overlap_pct(ai_block, optimized_block)

    def _mean_col(df: pd.DataFrame, col: str) -> float:
        if df.empty or col not in df.columns:
            return 0.0
        return float(pd.to_numeric(df[col], errors="coerce").mean())

    fee_delta = _mean_col(ai_block, "fee_rate") - _mean_col(miner_block, "fee_rate")
    lat_delta = _mean_col(ai_block, "predicted_waittime") - _mean_col(miner_block, "predicted_waittime")

    score_col = "final_score" if "final_score" in ai_block.columns else "rank_score"
    score_delta = _mean_col(ai_block, score_col) - _mean_col(miner_block, score_col)

    union = block_txid_set(miner_block) | block_txid_set(ai_block) | block_txid_set(optimized_block)
    if not union:
        divergence = 0.0
    else:
        intersection = block_txid_set(miner_block) & block_txid_set(ai_block) & block_txid_set(optimized_block)
        divergence = float(1.0 - len(intersection) / len(union))

    return {
        "unique_miner": unique_counts["miner"],
        "unique_ai": unique_counts["ai"],
        "unique_optimized": unique_counts["optimized"],
        "overlap_miner_ai_pct": overlap_miner_ai,
        "overlap_miner_opt_pct": overlap_miner_opt,
        "overlap_ai_opt_pct": overlap_ai_opt,
        "fee_delta_ai_vs_miner": fee_delta,
        "latency_delta_ai_vs_miner": lat_delta,
        "score_delta_ai_vs_miner": score_delta,
        "strategy_divergence_score": divergence,
    }


def pool_is_realistic(pool_size: int) -> bool:
    return pool_size >= MIN_REALISTIC_POOL_SIZE


def sparse_chart_threshold() -> int:
    return 100


def format_quality_pct(score_01: float) -> str:
    return f"{float(score_01) * 100:.0f}%"
