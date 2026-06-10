"""Sequential blockchain construction engine (continuous block generation)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence

import pandas as pd

from block_builder import (
    build_ai_block,
    build_miner_block,
    calculate_block_size,
    compute_effective_block_limit,
)
from config import (
    BLOCK_SIZE_LIMIT,
    HYBRID_DENSITY_WEIGHT,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
    HYBRID_UTILIZATION_WEIGHT,
    MODEL_FEATURES,
    SEQUENTIAL_MAX_BLOCKS,
    SEQUENTIAL_MIN_TX_THRESHOLD,
)
from optimizer import optimize_miner_with_ranker
from scoring import HybridScoreCalibrator

BlockStrategy = Literal["miner", "ai", "optimized"]


class SequentialBlockEngine:
    """
    Orchestrates sequential block creation from a shrinking mempool.

    Reuses existing block_builder and optimizer modules without duplicating
    block-construction logic.
    """

    def __init__(
        self,
        features: Sequence[str] = MODEL_FEATURES,
        ranker: Optional[object] = None,
        regressor: Optional[object] = None,
        block_size_limit: int = BLOCK_SIZE_LIMIT,
        min_tx_threshold: int = SEQUENTIAL_MIN_TX_THRESHOLD,
        max_blocks: int = SEQUENTIAL_MAX_BLOCKS,
        calibrator: Optional[HybridScoreCalibrator] = None,
        rank_weight: Optional[float] = None,
        fee_weight: Optional[float] = None,
        efficiency_weight: Optional[float] = None,
        density_weight: Optional[float] = None,
        utilization_weight: Optional[float] = None,
        latency_weight: Optional[float] = None,
        removal_rate: float = 0.1,
    ) -> None:
        self.features = list(features)
        self.ranker = ranker
        self.regressor = regressor
        self.block_size_limit = block_size_limit
        self.min_tx_threshold = min_tx_threshold
        self.max_blocks = max_blocks
        self.calibrator = calibrator
        self.rank_weight = HYBRID_RANK_WEIGHT if rank_weight is None else rank_weight
        self.fee_weight = HYBRID_FEE_WEIGHT if fee_weight is None else fee_weight
        self.efficiency_weight = (
            HYBRID_EFFICIENCY_WEIGHT if efficiency_weight is None else efficiency_weight
        )
        self.latency_weight = HYBRID_LATENCY_WEIGHT if latency_weight is None else latency_weight
        self.density_weight = HYBRID_DENSITY_WEIGHT if density_weight is None else density_weight
        self.utilization_weight = (
            HYBRID_UTILIZATION_WEIGHT if utilization_weight is None else utilization_weight
        )
        self.removal_rate = removal_rate

        self.mempool: pd.DataFrame = pd.DataFrame()
        self.blocks: List[Dict[str, Any]] = []
        self._tx_id_col: Optional[str] = None

    def initialize_mempool(self, mempool_df: pd.DataFrame) -> pd.DataFrame:
        """Load the working mempool and reset sequential block history."""
        if mempool_df.empty:
            self.mempool = mempool_df.copy()
            self.blocks = []
            self._tx_id_col = None
            return self.mempool

        self.mempool = mempool_df.copy()
        self.blocks = []
        self._tx_id_col = self._detect_tx_id_column(self.mempool)
        return self.mempool

    @staticmethod
    def _detect_tx_id_column(df: pd.DataFrame) -> Optional[str]:
        for col in ("txid", "tx_id"):
            if col in df.columns:
                return col
        return None

    def get_remaining_mempool(self) -> pd.DataFrame:
        """Return the current unprocessed mempool."""
        return self.mempool.copy()

    def build_next_block(
        self,
        strategy: BlockStrategy = "miner",
        block_size_limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Build one block from the current mempool using the selected strategy.

        Does not remove transactions — call remove_block_transactions() after.

        Parameters
        ----------
        block_size_limit:
            Max block size in bytes for this block. When omitted, uses automatic
            effective limit (network cap or constrained pool heuristic).
        """
        if self.mempool.empty:
            return pd.DataFrame()

        if block_size_limit is not None:
            effective_limit = int(max(1, min(block_size_limit, self.block_size_limit)))
        else:
            effective_limit = compute_effective_block_limit(
                self.mempool,
                block_size_limit=self.block_size_limit,
            )

        if strategy == "miner":
            block_df = build_miner_block(
                self.mempool,
                block_size_limit=effective_limit,
            )
            block_type = "PoW Miner Block"
        elif strategy == "ai":
            if self.ranker is None:
                raise ValueError("AI strategy requires a trained ranker.")
            block_df = build_ai_block(
                self.mempool,
                ranker=self.ranker,
                features=self.features,
                block_size_limit=effective_limit,
                rank_weight=self.rank_weight,
                fee_weight=self.fee_weight,
                efficiency_weight=self.efficiency_weight,
                density_weight=self.density_weight,
                latency_weight=self.latency_weight,
                calibrator=self.calibrator,
            )
            block_type = "AI Ranker Block"
        elif strategy == "optimized":
            if self.ranker is None:
                raise ValueError("Optimized strategy requires a trained ranker.")
            miner_block = build_miner_block(
                self.mempool,
                block_size_limit=effective_limit,
            )
            block_df = optimize_miner_with_ranker(
                miner_block=miner_block,
                full_df=self.mempool,
                ranker=self.ranker,
                features=self.features,
                block_size_limit=effective_limit,
                removal_rate=self.removal_rate,
                rank_weight=self.rank_weight,
                fee_weight=self.fee_weight,
                efficiency_weight=self.efficiency_weight,
                density_weight=self.density_weight,
                latency_weight=self.latency_weight,
                calibrator=self.calibrator,
            )
            block_type = "Optimized Block"
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        if block_df.empty:
            return block_df

        block_record = self._build_block_record(
            block_df,
            block_type,
            block_size_limit_used=effective_limit,
        )
        self.blocks.append(block_record)
        return block_df

    def _build_block_record(
        self,
        block_df: pd.DataFrame,
        block_type: str,
        block_size_limit_used: Optional[int] = None,
    ) -> Dict[str, Any]:
        avg_latency = None
        if not block_df.empty:
            if "waittime" in block_df.columns:
                avg_latency = float(block_df["waittime"].mean())
            elif "predicted_waittime" in block_df.columns:
                avg_latency = float(block_df["predicted_waittime"].mean())

        avg_fee_rate = None
        if not block_df.empty and "fee_rate" in block_df.columns:
            avg_fee_rate = float(block_df["fee_rate"].mean())

        limit_used = block_size_limit_used or self.block_size_limit
        return {
            "block_id": len(self.blocks) + 1,
            "tx_count": int(len(block_df)),
            "total_size": float(calculate_block_size(block_df)),
            "avg_fee_rate": avg_fee_rate,
            "avg_latency": avg_latency,
            "block_type": block_type,
            "block_size_limit_used": int(limit_used),
            "block_df": block_df.copy(),
        }

    def remove_block_transactions(self, block_df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove transactions included in a block from the working mempool.

        Uses txid/tx_id when available; otherwise falls back to DataFrame index.
        """
        if block_df.empty or self.mempool.empty:
            return self.get_remaining_mempool()

        if self._tx_id_col and self._tx_id_col in block_df.columns:
            included_ids = set(block_df[self._tx_id_col].astype(str))
            mask = ~self.mempool[self._tx_id_col].astype(str).isin(included_ids)
            self.mempool = self.mempool.loc[mask].copy()
        else:
            self.mempool = self.mempool.drop(index=block_df.index, errors="ignore").copy()

        return self.get_remaining_mempool()

    def run_until_empty(
        self,
        strategy: BlockStrategy = "miner",
        min_tx_threshold: Optional[int] = None,
        max_blocks: Optional[int] = None,
        per_block_size_limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Repeatedly build blocks until mempool is empty or a stop condition triggers.

        Stop when:
        - remaining tx count < min_tx_threshold
        - block count reaches max_blocks
        - next block is empty (no fit / no progress)
        """
        threshold = self.min_tx_threshold if min_tx_threshold is None else min_tx_threshold
        block_cap = self.max_blocks if max_blocks is None else max_blocks

        while len(self.mempool) >= threshold and len(self.blocks) < block_cap:
            before_count = len(self.mempool)
            block_df = self.build_next_block(
                strategy=strategy,
                block_size_limit=per_block_size_limit,
            )

            if block_df.empty:
                break

            self.remove_block_transactions(block_df)
            after_count = len(self.mempool)

            if after_count >= before_count:
                break

        return self.blocks

    def get_blockchain_summary(self) -> pd.DataFrame:
        """Return metadata for all blocks produced in this run."""
        rows = []
        for record in self.blocks:
            rows.append(
                {
                    "block_id": record["block_id"],
                    "tx_count": record["tx_count"],
                    "total_size": record["total_size"],
                    "avg_fee_rate": record["avg_fee_rate"],
                    "avg_latency": record["avg_latency"],
                    "block_type": record["block_type"],
                }
            )
        return pd.DataFrame(rows)


def _synthetic_mempool(n: int = 6000) -> pd.DataFrame:
    """Build a test mempool with txid for duplicate-prevention tests."""
    import numpy as np

    rng = np.random.default_rng(42)
    sizes = rng.integers(100, 2500, size=n)
    return pd.DataFrame(
        {
            "txid": [f"tx_{i}" for i in range(n)],
            "fee_rate": rng.exponential(8, size=n) + 1,
            "size": sizes,
            "weight": sizes * 4,
            "waittime": rng.exponential(400, size=n) + 10,
            "found_at": pd.date_range("2025-01-01", periods=n, freq="s"),
            "arrival_rank": rng.random(n),
            "mempool_density": rng.integers(1, 50, size=n),
            "fee_rank": rng.random(n),
            "fee_per_weight": rng.random(n) * 0.01,
        }
    )


if __name__ == "__main__":
    engine = SequentialBlockEngine()
    pool = _synthetic_mempool(6000)
    engine.initialize_mempool(pool)

    print("Initial mempool:", len(pool))
    engine.run_until_empty(strategy="miner", min_tx_threshold=1, max_blocks=500)

    summary = engine.get_blockchain_summary()
    print("\nBlockchain summary:")
    print(summary.to_string(index=False))

    remaining = len(engine.get_remaining_mempool())
    print("\nRemaining mempool:", remaining)

    all_txids = []
    for record in engine.blocks:
        block_ids = set(record["block_df"]["txid"].astype(str))
        overlap = block_ids.intersection(all_txids)
        assert not overlap, f"Duplicate tx found in block {record['block_id']}"
        all_txids.extend(block_ids)

    assert remaining == 0, f"Expected empty mempool, got {remaining}"
    assert summary["tx_count"].sum() == 6000, "All transactions should be included exactly once"
    print("\nSequential simulation test passed.")
