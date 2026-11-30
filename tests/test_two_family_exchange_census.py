"""Two-family census checks. The production selector is not under test here."""

from __future__ import annotations

import pandas as pd

from dck_pathwidth import select_pathwidth_exact
from experiments.two_family_exchange_census.census import enumerate_two_family_exchanges
from fee_local_search import select_fee_improving_local_search
from strategy_comparison import valid_revenue
from synthetic_mempool import generate_synthetic_mempool


def _tx(txid, fee, vsize, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": None if not vsize else fee / vsize,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid, vout):
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": False}


def _coinbase():
    return [{"kind": "coinbase"}]


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _branch():
    frame, _truth = generate_synthetic_mempool(
        8, 51013, capacity_vb=12, fee_low=3, fee_high=40, vsize_low=2, vsize_high=6,
        max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.0,
    )
    return frame


def test_the_branch_counterexample_reaches_the_exact_fee_and_local_search_does_not():
    frame = _branch()
    cap = _capacity(12)
    census = enumerate_two_family_exchanges(frame, cap)
    current = select_fee_improving_local_search(frame, cap)
    exact = select_pathwidth_exact(frame, cap, time_limit_seconds=3.0)
    assert current["search"]["pair_removal"] is False
    assert current["total_fee_satoshis"] == 62
    assert census["baseline_fee_satoshis"] == 62
    assert census["complete"] is True
    assert census["best_fee_satoshis"] == 69
    assert census["best_validation_status"] == "pass"
    assert census["improving"] >= 1
    assert exact["optimal"] is True and exact["total_fee_satoshis"] == 69
    assert set(census["best_txids"]) == set(exact["txids"])
    assert census["best_txids"].index("synthetic-51013-000001") < census["best_txids"].index("synthetic-51013-000003")


def test_two_children_bring_their_parent_once_and_repeat_runs_match():
    frame = pd.DataFrame([
        _tx("keep", 40, 2, _coinbase()),
        _tx("drop-a", 18, 3, [_parent("keep", 0)]),
        _tx("drop-b", 18, 3, [_parent("keep", 1)]),
        _tx("root", 2, 4, _coinbase()),
        _tx("left", 20, 1, [_parent("root", 0)]),
        _tx("right", 20, 1, [_parent("root", 1)]),
    ])
    cap = _capacity(8)
    first = enumerate_two_family_exchanges(frame, cap)
    second = enumerate_two_family_exchanges(frame, cap)
    assert first["baseline_fee_satoshis"] == 76
    assert first["best_fee_satoshis"] == second["best_fee_satoshis"] == 82
    assert first["generated"] == second["generated"]
    assert first["generated"] >= 1
    assert first["distinct_blocks"] <= first["generated"]
    assert set(first["best_txids"]) == {"keep", "root", "left", "right"}
    assert first["best_txids"].index("root") < first["best_txids"].index("left")
    assert first["best_txids"].index("root") < first["best_txids"].index("right")
    assert valid_revenue({"status": "pass", "total_fee_reliable": True, "total_fee_satoshis": first["best_fee_satoshis"]}) == 82


def test_conflicting_siblings_and_over_capacity_sets_are_not_credited():
    frame = pd.DataFrame([
        _tx("keep", 40, 2, _coinbase()),
        _tx("drop-a", 1, 3, [_parent("keep", 0)]),
        _tx("drop-b", 1, 3, [_parent("keep", 1)]),
        _tx("root", 1, 2, _coinbase()),
        _tx("spend-a", 50, 2, [_parent("root", 0)]),
        _tx("spend-b", 50, 2, [_parent("root", 0)]),
        _tx("wide-root", 1, 2, _coinbase()),
        _tx("wide-a", 30, 6, [_parent("wide-root", 0)]),
        _tx("wide-b", 30, 6, [_parent("wide-root", 1)]),
    ])
    census = enumerate_two_family_exchanges(frame, _capacity(8))
    assert "spend-a" not in census["best_txids"] or "spend-b" not in census["best_txids"]
    assert not ({"wide-a", "wide-b"} <= set(census["best_txids"]))
    assert census["invalid"] >= 1
    assert census["best_validation_status"] in {"pass", "empty"}
    assert census["best_fee_satoshis"] >= census["baseline_fee_satoshis"]


def test_duplicate_blocks_are_counted_once_and_a_budget_prefix_stays_incomplete():
    frame = _branch()
    full = enumerate_two_family_exchanges(frame, _capacity(12))
    assert full["distinct_blocks"] <= full["generated"]
    assert full["distinct_improving_blocks"] <= full["improving"]
    prefix = enumerate_two_family_exchanges(frame, _capacity(12), max_validations=1)
    assert prefix["complete"] is False
    assert prefix["stop_reason"] == "validation_budget"
    assert prefix["validations"] == 1
    assert prefix["best_validation_status"] in {"pass", "empty"}
