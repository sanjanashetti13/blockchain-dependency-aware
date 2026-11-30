"""Reusable block evaluation and consensus metric utilities."""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
import pandas as pd


def _require_columns(block: pd.DataFrame, required: list[str]) -> None:
    missing = [col for col in required if col not in block.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _resolve_latency_col(
    block: pd.DataFrame,
    preferred: str = "waittime",
) -> str:
    """Use historical waittime or live predicted latency column."""
    if preferred in block.columns:
        return preferred
    if "predicted_waittime" in block.columns:
        return "predicted_waittime"
    if "waittime" in block.columns:
        return "waittime"
    return preferred


def calculate_latency(block: pd.DataFrame, waittime_col: str = "waittime") -> float:
    """Latency = average waittime."""
    _require_columns(block, [waittime_col])
    return float(block[waittime_col].mean())


def calculate_throughput(block: pd.DataFrame) -> int:
    """Throughput = number of transactions in block."""
    return int(len(block))


def calculate_fairness(block: pd.DataFrame, waittime_col: str = "waittime") -> float:
    """Fairness proxy = standard deviation of waittime."""
    _require_columns(block, [waittime_col])
    return float(block[waittime_col].std())


def _gini(values: np.ndarray) -> float:
    """Notebook-aligned Gini implementation."""
    array = np.sort(values)
    n = len(array)
    if n == 0:
        return 0.0
    total = np.sum(array)
    if total == 0:
        return 0.0
    index = np.arange(1, n + 1)
    gini = np.sum((2 * index - n - 1) * array) / (n * total)
    return float(gini)


def calculate_decentralization(block: pd.DataFrame, fee_col: str = "fee_rate") -> float:
    """Decentralization proxy = Gini coefficient of fee_rate."""
    _require_columns(block, [fee_col])
    fee_values = pd.to_numeric(block[fee_col], errors="coerce").dropna().values
    return _gini(fee_values)


def calculate_avg_fee_per_weight(
    block: pd.DataFrame,
    fee_weight_col: str = "fee_per_weight",
    fee_col: str = "fee_rate",
    weight_col: str = "weight",
) -> float:
    """Average fee efficiency (fee per weight unit)."""
    if fee_weight_col in block.columns:
        return float(pd.to_numeric(block[fee_weight_col], errors="coerce").mean())
    _require_columns(block, [fee_col, weight_col])
    weight = pd.to_numeric(block[weight_col], errors="coerce")
    fee = pd.to_numeric(block[fee_col], errors="coerce")
    values = np.where(weight > 0, fee / weight, np.nan)
    return float(np.nanmean(values))


def calculate_tx_density(block: pd.DataFrame, size_col: str = "size") -> float:
    """Transactions per byte of block space used."""
    _require_columns(block, [size_col])
    total_size = float(block[size_col].sum())
    if total_size <= 0:
        return 0.0
    return float(len(block) / total_size)


def calculate_block_efficiency(
    block: pd.DataFrame,
    fee_col: str = "fee_rate",
    size_col: str = "size",
) -> float:
    """Fee quality per unit of block space (avg fee rate × tx density)."""
    return float(calculate_avg_fee_per_weight(block, fee_col=fee_col) * calculate_tx_density(block, size_col))


def calculate_miner_incentive(block: pd.DataFrame, fee_col: str = "fee_rate") -> float:
    """
    Legacy notebook metric: sum of the fee_rate column.

    This is not total transaction fees and not miner revenue.
    """
    _require_columns(block, [fee_col])
    return float(block[fee_col].sum())


def calculate_total_fee_satoshis(block: pd.DataFrame, fee_col: str = "fee") -> float | None:
    """
    Sum source-reported per-transaction fees.

    Returns None when the column is missing or any value is missing or negative,
    so callers do not present a partial sum as a complete total.
    """
    if block is None or block.empty or fee_col not in block.columns:
        return None
    fees = pd.to_numeric(block[fee_col], errors="coerce")
    if fees.isna().any() or (fees < 0).any():
        return None
    return float(fees.sum())


def summarize_block(
    block: pd.DataFrame,
    block_name: str | None = None,
    size_col: str = "size",
    fee_col: str = "fee_rate",
    score_col: str = "score",
    waittime_col: str = "waittime",
) -> Dict[str, float | int | str | None]:
    """
    Aggregate core block metrics into one reusable summary dictionary.

    Includes notebook evaluate_block outputs and consensus metrics.
    """
    if block.empty:
        return {
            "block_name": block_name,
            "throughput": 0,
            "total_size": 0.0,
            "avg_fee_rate": 0.0,
            "avg_score": None,
            "avg_hybrid_score": None,
            "avg_fee_per_weight": 0.0,
            "tx_density": 0.0,
            "block_efficiency": 0.0,
            "latency": 0.0,
            "fairness": 0.0,
            "decentralization": 0.0,
            "miner_incentive": 0.0,
        }

    latency_col = _resolve_latency_col(block, waittime_col)
    _require_columns(block, [size_col, fee_col, latency_col])
    avg_score = float(block[score_col].mean()) if score_col in block.columns else None

    avg_hybrid = (
        float(block["final_score"].mean()) if "final_score" in block.columns else None
    )

    return {
        "block_name": block_name,
        "throughput": calculate_throughput(block),
        "total_size": float(block[size_col].sum()),
        "avg_fee_rate": float(block[fee_col].mean()),
        "avg_score": avg_score,
        "avg_hybrid_score": avg_hybrid,
        "avg_fee_per_weight": calculate_avg_fee_per_weight(block),
        "tx_density": calculate_tx_density(block, size_col=size_col),
        "block_efficiency": calculate_block_efficiency(block, fee_col=fee_col, size_col=size_col),
        "latency": calculate_latency(block, waittime_col=latency_col),
        "fairness": calculate_fairness(block, waittime_col=latency_col),
        "decentralization": calculate_decentralization(block, fee_col=fee_col),
        "miner_incentive": calculate_miner_incentive(block, fee_col=fee_col),
    }


_EFFICIENCY_FIELDS = (
    "fill_pct",
    "throughput_density",
    "miner_incentive",
    "quality_score_pct",
    "avg_latency",
)


def build_efficiency_reference(summaries: list[dict]) -> dict[str, tuple[float, float]]:
    """Min/max ranges for cross-block efficiency normalization."""
    ref: dict[str, tuple[float, float]] = {}
    for field in _EFFICIENCY_FIELDS:
        values = [float(s.get(field, 0.0) or 0.0) for s in summaries if s]
        if not values:
            ref[field] = (0.0, 1.0)
            continue
        ref[field] = (min(values), max(values))
    return ref


def _normalize_efficiency_component(
    value: float,
    bounds: tuple[float, float],
    *,
    higher_is_better: bool,
) -> float:
    vmin, vmax = bounds
    if vmax <= vmin:
        return 1.0
    scaled = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    return scaled if higher_is_better else 1.0 - scaled


def efficiency_score_pct(summary: dict, ref: dict[str, tuple[float, float]]) -> float:
    """
    Block Efficiency Score (0–100): utilization, throughput density, incentive,
  quality, and latency quality combined.
    """
    norm_fill = _normalize_efficiency_component(
        float(summary.get("fill_pct", 0.0) or 0.0),
        ref["fill_pct"],
        higher_is_better=True,
    )
    norm_tp = _normalize_efficiency_component(
        float(summary.get("throughput_density", 0.0) or 0.0),
        ref["throughput_density"],
        higher_is_better=True,
    )
    norm_incentive = _normalize_efficiency_component(
        float(summary.get("miner_incentive", 0.0) or 0.0),
        ref["miner_incentive"],
        higher_is_better=True,
    )
    norm_quality = float(summary.get("quality_score_pct", 0.0) or 0.0) / 100.0
    norm_quality = float(np.clip(norm_quality, 0.0, 1.0))
    latency_quality = _normalize_efficiency_component(
        float(summary.get("avg_latency", 0.0) or 0.0),
        ref["avg_latency"],
        higher_is_better=False,
    )

    efficiency = (
        0.25 * norm_fill
        + 0.25 * norm_tp
        + 0.20 * norm_incentive
        + 0.15 * norm_quality
        + 0.15 * latency_quality
    )
    return float(np.clip(efficiency * 100.0, 0.0, 100.0))


def compare_blocks(block_summaries: Mapping[str, Dict[str, float | int | str | None]]) -> pd.DataFrame:
    """Create a comparison DataFrame from named block summaries."""
    rows = []
    for name, summary in block_summaries.items():
        row = dict(summary)
        if not row.get("block_name"):
            row["block_name"] = name
        rows.append(row)
    return pd.DataFrame(rows)
