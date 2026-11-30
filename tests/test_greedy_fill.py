"""The faster fill scan must select the same transactions as the original row loop."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from block_builder import ancestor_closed_subset, build_miner_block, greedy_block_fill
from optimizer import refill_block


def _legacy_greedy(df: pd.DataFrame, limit: int, size_col: str = "size") -> pd.DataFrame:
    block = []
    current_size = 0
    for _, row in df.iterrows():
        tx_size = row[size_col]
        if tx_size <= 0:
            continue
        if current_size + tx_size <= limit:
            block.append(row)
            current_size += tx_size
    return pd.DataFrame(block)


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(50, 2500, size=n).astype(float)
    sizes[0] = 0
    sizes[1] = -3
    sizes[2] = np.nan
    return pd.DataFrame(
        {
            "txid": [f"tx{i:05d}" for i in range(n)],
            "fee": rng.integers(1, 10000, size=n).astype(float),
            "fee_rate": rng.random(n) * 80,
            "size": sizes,
            "rank_score": rng.random(n),
            "predicted_waittime": rng.random(n) * 50,
            "fee_per_weight": rng.random(n),
        }
    )


def test_greedy_fill_matches_the_original_row_scan():
    frame = _frame(4000, seed=11).sort_values("fee_rate", ascending=False)
    legacy = _legacy_greedy(frame, 1_000_000, "size")
    current = greedy_block_fill(frame, 1_000_000, "size")
    assert current["txid"].astype(str).tolist() == legacy["txid"].astype(str).tolist()
    assert np.allclose(pd.to_numeric(current["size"]), pd.to_numeric(legacy["size"]), equal_nan=True)
    assert np.allclose(pd.to_numeric(current["fee"]), pd.to_numeric(legacy["fee"]), equal_nan=True)
    assert list(current.columns) == list(legacy.columns)


def test_miner_block_order_is_fee_rate_then_first_fit():
    frame = _frame(500, seed=3)
    built = build_miner_block(frame, block_size_limit=50_000, size_col="size")
    ordered = frame.sort_values("fee_rate", ascending=False)
    expected = _legacy_greedy(ordered, 50_000, "size")
    assert built["txid"].astype(str).tolist() == expected["txid"].astype(str).tolist()
    assert float(built["size"].sum()) <= 50_000


def test_refill_matches_the_original_budget_scan(monkeypatch: pytest.MonkeyPatch):
    import optimizer as optimizer_module
    from config import HYBRID_SCORE_COL

    def _score(block_df: pd.DataFrame, *args, **kwargs) -> pd.DataFrame:
        del args, kwargs
        out = block_df.copy()
        out[HYBRID_SCORE_COL] = pd.to_numeric(out["fee_rate"], errors="coerce")
        return out

    monkeypatch.setattr(optimizer_module, "score_block_transactions", _score)

    rng = np.random.default_rng(5)
    n = 800
    fee_rate = rng.random(n)
    size = rng.integers(80, 800, size=n).astype(float)
    pool = pd.DataFrame(
        {
            "txid": [f"p{i}" for i in range(n)],
            "fee_rate": fee_rate,
            "size": size,
            "rank_score": np.full(n, 0.4),
            "predicted_waittime": np.full(n, 10.0),
            "fee_per_weight": np.full(n, 0.2),
            "weight": np.full(n, 400.0),
        }
    )
    kept = pool.head(15).copy()
    limit = 40_000
    refilled, added_count, _ = refill_block(
        kept,
        pool,
        ranker=None,
        features=["fee_rate"],
        block_size_limit=limit,
        size_col="size",
        reuse_existing_scores=True,
    )

    kept_ids = set(kept["txid"].astype(str))
    remaining = pool.loc[~pool["txid"].astype(str).isin(kept_ids)].copy()
    remaining[HYBRID_SCORE_COL] = remaining["fee_rate"]
    remaining["candidate_size"] = remaining["size"]
    remaining["score_norm"] = remaining[HYBRID_SCORE_COL].clip(0.0, 1.0)
    fee_min = float(remaining["fee_rate"].min())
    fee_max = float(remaining["fee_rate"].max())
    remaining["fee_norm"] = (remaining["fee_rate"] - fee_min) / (fee_max - fee_min)
    remaining["latency_good"] = 0.5
    remaining["candidate_utility"] = 0.50 * remaining["score_norm"] + 0.30 * remaining["fee_norm"] + 0.20 * remaining["latency_good"]
    remaining["utility_per_byte"] = remaining["candidate_utility"] / remaining["candidate_size"]
    remaining = remaining.sort_values(
        by=["utility_per_byte", HYBRID_SCORE_COL, "fee_norm"],
        ascending=False,
    )
    current_size = float(kept["size"].sum())
    byte_budget = max(0.0, float(limit) - current_size)
    added = []
    added_bytes = 0.0
    for _, row in remaining.iterrows():
        tx_size = float(row["size"])
        if tx_size <= 0:
            continue
        if added_bytes + tx_size > byte_budget:
            continue
        if current_size + tx_size > limit:
            continue
        added.append(str(row["txid"]))
        added_bytes += tx_size
        current_size += tx_size
        if added_bytes >= byte_budget - 1e-9:
            break

    assert refilled["txid"].astype(str).tolist() == list(kept["txid"].astype(str)) + added
    assert added_count == len(added)
    assert float(refilled["size"].sum()) <= limit + 1e-6


def test_randomized_greedy_does_not_copy_strict_fee_order_when_the_block_is_full():
    frame = pd.DataFrame({
        "txid": [f"t{i}" for i in range(12)],
        "fee_rate": [100 - i for i in range(12)],
        "size": [100.0] * 12,
    })
    strict = build_miner_block(frame, block_size_limit=500, size_col="size")
    random_block = build_miner_block(frame, block_size_limit=500, size_col="size", randomize=True, seed=3)
    assert list(strict["txid"]) == ["t0", "t1", "t2", "t3", "t4"]
    assert len(random_block) == 5
    assert list(random_block["txid"]) != list(strict["txid"])


def test_weaker_miner_collects_less_fee_than_the_ancestor_pack():
    from dependency_graph import build_dependency_graph
    from dependency_selector import select_dependency_fee_rate

    rows = []
    for index, fee in enumerate([100, 90, 80, 70, 60, 50, 40, 30, 20, 10]):
        rows.append({
            "txid": f"t{index}",
            "fee": fee,
            "fee_rate": fee / 100,
            "size": 100,
            "vsize": 100,
            "vsize_vb": 100,
            "vsize_reliable": True,
            "weight": 400,
            "found_at": "2026-01-01T00:00:00+00:00",
            "input_refs": [{"kind": "coinbase"}],
        })
    frame = pd.DataFrame(rows)
    graph = build_dependency_graph(frame)
    miner = build_miner_block(
        frame, fee_col="fee_rate", size_col="vsize_vb", block_size_limit=300,
        randomize=True, seed=1, shortlist=8, weaker=True,
    )
    closed = ancestor_closed_subset(frame, list(miner["txid"]), graph)
    miner_fee = float(frame.set_index("txid").loc[closed, "fee"].sum()) if closed else 0.0
    ai = select_dependency_fee_rate(frame, {"column": "vsize_vb", "unit": "vB", "limit": 300}, graph=graph)
    assert ai["validation"]["status"] == "pass"
    assert ai["total_fee_satoshis"] == 270
    assert ai["total_size"] == 300
    assert miner_fee < ai["total_fee_satoshis"]
    assert ai["optimal"] is False
