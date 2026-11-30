"""Pair removal is an opt-in neighborhood. The default search stays single-root."""

from __future__ import annotations

import pandas as pd

from dck_pathwidth import select_pathwidth_exact
from fee_local_search import MAX_EVALUATED, select_fee_improving_local_search
from strategy_comparison import valid_revenue
from synthetic_mempool import best_fee_by_enumeration, generate_synthetic_mempool


def _tx(txid, fee, vsize, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": None if fee is None or not vsize else fee / vsize,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": None if vsize is None else vsize * 4,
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


def _known(seed, capacity, **spec):
    frame, _truth = generate_synthetic_mempool(
        8, seed, capacity_vb=capacity, fee_low=3, fee_high=40, vsize_low=2, vsize_high=6, **spec,
    )
    return frame


def _independent():
    return _known(51011, 12, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)


def _branch():
    return _known(51013, 12, max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.0)


def test_pair_removal_is_off_by_default_and_leaves_the_independent_gap():
    frame = _independent()
    result = select_fee_improving_local_search(frame, _capacity(12))
    assert result["search"]["pair_removal"] is False
    assert result["baseline"]["total_fee_satoshis"] == 61
    assert result["total_fee_satoshis"] == 61
    assert result["search"]["accepted_by_move"]["pair_capacity_swap"] == 0
    assert result["search"]["candidates_evaluated"] <= MAX_EVALUATED
    assert result["validation"]["status"] == "pass"


def test_pair_removal_reaches_the_independent_exact_fee():
    frame = _independent()
    cap = _capacity(12)
    result = select_fee_improving_local_search(frame, cap, pair_removal=True)
    exact = select_pathwidth_exact(frame, cap, time_limit_seconds=3.0)
    oracle = best_fee_by_enumeration(frame, 12)
    assert result["baseline"]["total_fee_satoshis"] == 61
    assert result["total_fee_satoshis"] == 67
    assert result["search"]["accepted_by_move"]["pair_capacity_swap"] >= 1
    assert result["validation"]["status"] == "pass"
    assert result["validation"]["within_capacity"] is True
    assert result["validation"]["conflict_free"] is True
    assert exact["optimal"] is True and exact["exactness"] == "exact"
    assert exact["total_fee_satoshis"] == 67
    assert oracle["optimal_fee_satoshis"] == 67
    assert set(result["txids"]) == set(exact["txids"])
    assert result["search"]["candidates_evaluated"] <= MAX_EVALUATED
    assert result["search"]["evaluated_by_move"]["pair_capacity_swap"] >= 1


def test_pair_removal_does_not_close_the_branch_family_gap():
    frame = _branch()
    cap = _capacity(12)
    result = select_fee_improving_local_search(frame, cap, pair_removal=True)
    exact = select_pathwidth_exact(frame, cap, time_limit_seconds=3.0)
    assert result["baseline"]["total_fee_satoshis"] == 62
    assert result["total_fee_satoshis"] == 62
    assert exact["optimal"] is True
    assert exact["total_fee_satoshis"] == 69
    assert result["total_fee_satoshis"] != exact["total_fee_satoshis"]
    assert result["validation"]["status"] == "pass"


def test_pair_removal_keeps_a_dependency_package_and_counts_the_parent_once():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, _coinbase()),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, _coinbase()),
    ])
    result = select_fee_improving_local_search(frame, _capacity(100), pair_removal=True)
    assert result["total_fee_satoshis"] == 110
    assert result["txids"].index("parent") < result["txids"].index("child")
    assert "other" not in result["txids"]
    assert result["validation"]["status"] == "pass"


def test_pair_removal_rejects_both_spenders_and_an_over_capacity_transaction():
    frame = pd.DataFrame([
        _tx("parent", 1, 10, _coinbase()),
        _tx("high", 80, 10, [_parent("parent", 0)]),
        _tx("low", 50, 10, [_parent("parent", 0)]),
        _tx("huge", 10_000, 500, _coinbase()),
    ])
    result = select_fee_improving_local_search(frame, _capacity(30), pair_removal=True)
    assert "high" in result["txids"]
    assert "low" not in result["txids"]
    assert "huge" not in result["txids"]
    assert result["validation"]["conflicts"] == []
    assert result["validation"]["within_capacity"] is True
    assert result["total_size"] <= 30


def test_a_repeated_outpoint_and_a_missing_parent_stay_out_of_the_block():
    frame = pd.DataFrame([
        _tx("parent", 20, 10, _coinbase()),
        _tx("repeat", 100, 10, [_parent("parent", 0), _parent("parent", 0)]),
        _tx("orphan", 100, 10, [_parent("missing", 0)]),
        _tx("solo", 15, 10, _coinbase()),
    ])
    result = select_fee_improving_local_search(frame, _capacity(40), pair_removal=True)
    assert "repeat" not in result["txids"]
    assert "orphan" not in result["txids"]
    assert result["total_fee_satoshis"] == valid_revenue(result["validation"])
    assert result["validation"]["status"] == "pass"


def test_duplicate_ids_do_not_raise_and_a_credited_fee_still_validates():
    frame = pd.DataFrame([
        _tx("dup", 10, 10, _coinbase()),
        _tx("dup", 50, 10, _coinbase()),
        _tx("other", 12, 10, _coinbase()),
    ])
    result = select_fee_improving_local_search(frame, _capacity(10), pair_removal=True)
    if result["total_fee_satoshis"] is not None:
        assert result["validation"]["status"] in {"pass", "empty"}
        assert result["total_fee_satoshis"] == valid_revenue(result["validation"])


def test_equal_fee_and_a_zero_budget_keep_the_incumbent():
    tie = pd.DataFrame([
        _tx("m", 10, 10, _coinbase()),
        _tx("z", 10, 10, _coinbase()),
    ])
    kept = select_fee_improving_local_search(tie, _capacity(10), pair_removal=True)
    assert kept["txids"] == ["z"]
    assert kept["search"]["accepted_improvements"] == 0
    frame = pd.DataFrame([
        _tx("parent", 10, 50, _coinbase()),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, _coinbase()),
    ])
    capped = select_fee_improving_local_search(frame, _capacity(100), pair_removal=True, max_evaluated=0)
    timed = select_fee_improving_local_search(frame, _capacity(100), pair_removal=True, runtime_budget_seconds=0)
    assert capped["search"]["stop_reason"] == "candidate_budget_exhausted"
    assert timed["search"]["stop_reason"] == "time_limit"
    assert capped["total_fee_satoshis"] == timed["total_fee_satoshis"] == 70
    assert capped["search"]["candidates_evaluated"] == 0


def test_the_evaluation_cap_bounds_pair_proposals_and_repeat_calls_match():
    frame = _independent()
    capped = select_fee_improving_local_search(frame, _capacity(12), pair_removal=True, max_evaluated=2)
    assert capped["search"]["candidates_evaluated"] <= 2
    assert capped["total_fee_satoshis"] >= capped["baseline"]["total_fee_satoshis"]
    assert capped["validation"]["status"] == "pass"
    first = select_fee_improving_local_search(frame, _capacity(12), pair_removal=True)
    second = select_fee_improving_local_search(frame, _capacity(12), pair_removal=True)
    assert first["block_hash"] == second["block_hash"]
    assert first["total_fee_satoshis"] == 67
