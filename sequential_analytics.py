"""Analytics helpers for sequential blockchain simulation (dashboard layer)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from blockchain_simulator import BlockStrategy, SequentialBlockEngine
from config import BLOCK_SIZE_LIMIT, RANDOM_STATE
from metrics import summarize_block


def prepare_simulation_mempool(sample_df: pd.DataFrame, n_transactions: int) -> pd.DataFrame:
    """Return a mempool subset for simulation without altering the full session dataset."""
    if n_transactions <= 0 or n_transactions >= len(sample_df):
        return sample_df.copy()
    return sample_df.sample(n=n_transactions, random_state=RANDOM_STATE).copy()


def run_sequential_chain(
    mempool_df: pd.DataFrame,
    engine: SequentialBlockEngine,
    strategy: BlockStrategy,
) -> SequentialBlockEngine:
    """Initialize mempool and run until stop conditions; returns the same engine instance."""
    engine.initialize_mempool(mempool_df)
    engine.run_until_empty(strategy=strategy)
    return engine


def build_progression_frame(
    engine: SequentialBlockEngine,
    initial_mempool_size: int,
) -> pd.DataFrame:
    """
    Per-block analytics for mempool depletion and sequential metrics.

    Columns include remaining mempool, utilization, throughput, fairness,
    and cumulative miner incentive.
    """
    rows: List[Dict[str, Any]] = []
    remaining = int(initial_mempool_size)
    cumulative_incentive = 0.0

    for record in engine.blocks:
        block_df = record["block_df"]
        block_name = f"Block {record['block_id']}"
        metrics = summarize_block(block_df, block_name=block_name)

        tx_count = int(record["tx_count"])
        remaining = max(0, remaining - tx_count)
        miner_inc = float(metrics["miner_incentive"])
        cumulative_incentive += miner_inc
        total_size = float(record["total_size"])
        utilization = (total_size / BLOCK_SIZE_LIMIT) * 100.0 if BLOCK_SIZE_LIMIT else 0.0

        rows.append(
            {
                "block_id": record["block_id"],
                "block_label": block_name,
                "tx_count": tx_count,
                "remaining_mempool": remaining,
                "processed_cumulative": initial_mempool_size - remaining,
                "total_size": total_size,
                "size_utilization_pct": utilization,
                "avg_fee_rate": record["avg_fee_rate"],
                "avg_latency": record["avg_latency"],
                "throughput": metrics["throughput"],
                "fairness": metrics["fairness"],
                "miner_incentive": miner_inc,
                "cumulative_miner_incentive": cumulative_incentive,
                "block_type": record["block_type"],
            }
        )

    return pd.DataFrame(rows)


def build_block_explorer_table(
    engine: SequentialBlockEngine,
    initial_mempool_size: int,
) -> pd.DataFrame:
    """Expandable block explorer rows with per-block consensus metrics."""
    progression = build_progression_frame(engine, initial_mempool_size=initial_mempool_size)
    if progression.empty:
        return progression

    return progression[
        [
            "block_id",
            "tx_count",
            "total_size",
            "avg_fee_rate",
            "avg_latency",
            "throughput",
            "fairness",
            "size_utilization_pct",
            "miner_incentive",
            "cumulative_miner_incentive",
            "remaining_mempool",
            "block_type",
        ]
    ].rename(
        columns={
            "size_utilization_pct": "block_utilization_%",
            "avg_fee_rate": "avg_fee_rate",
            "avg_latency": "avg_latency",
        }
    )


def build_strategy_comparison(progressions: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compare miner / AI / optimized chains on drainage and incentive metrics.

    Keys in `progressions` should be human-readable labels (e.g. "Miner", "AI").
    """
    rows: List[Dict[str, Any]] = []
    for label, prog in progressions.items():
        if prog.empty:
            rows.append(
                {
                    "strategy": label,
                    "total_blocks": 0,
                    "total_tx_processed": 0,
                    "final_avg_latency": None,
                    "drainage_tx_per_block": 0.0,
                    "cumulative_miner_incentive": 0.0,
                    "final_remaining_mempool": 0,
                }
            )
            continue

        total_tx = int(prog["tx_count"].sum())
        n_blocks = len(prog)
        weighted_latency = None
        if prog["avg_latency"].notna().any() and total_tx > 0:
            weighted_latency = float(
                (prog["avg_latency"] * prog["tx_count"]).sum() / total_tx
            )

        rows.append(
            {
                "strategy": label,
                "total_blocks": n_blocks,
                "total_tx_processed": total_tx,
                "final_avg_latency": weighted_latency,
                "drainage_tx_per_block": float(total_tx / n_blocks) if n_blocks else 0.0,
                "cumulative_miner_incentive": float(prog["cumulative_miner_incentive"].iloc[-1]),
                "final_remaining_mempool": int(prog["remaining_mempool"].iloc[-1]),
            }
        )

    return pd.DataFrame(rows)


def progression_to_explorer_table(progression: pd.DataFrame) -> pd.DataFrame:
    """Build block explorer table from progression analytics (no engine required)."""
    if progression.empty:
        return progression

    out = progression.copy()
    if "block_utilization_%" not in out.columns and "size_utilization_pct" in out.columns:
        out["block_utilization_%"] = out["size_utilization_pct"]

    columns = [
        "block_id",
        "tx_count",
        "total_size",
        "avg_fee_rate",
        "avg_latency",
        "throughput",
        "fairness",
        "block_utilization_%",
        "miner_incentive",
        "cumulative_miner_incentive",
        "remaining_mempool",
        "block_type",
    ]
    present = [c for c in columns if c in out.columns]
    return out[present]


def truncate_progression(progression: pd.DataFrame, reveal_block: int) -> pd.DataFrame:
    """Filter progression analytics for lightweight progressive reveal."""
    if progression.empty:
        return progression
    reveal = max(1, int(reveal_block))
    return progression[progression["block_id"] <= reveal].copy()
