"""Adaptive package exploration: fees, conflicts, budgets, and determinism."""

from __future__ import annotations

import pandas as pd

from adaptive_ai_selector import (
    select_adaptive_ai,
    select_fee_rate_window,
    select_unrestricted_fee_scan,
)
from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from scripts.adaptive_ai_evaluation import OUTPUT, PROTECTED, percentage_change, refuse_protected, reliable_fee


def _tx(txid, fee, vsize, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / vsize,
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


def _capacity(limit=1_000_000):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _frame(rows):
    return pd.DataFrame(rows)


def _package_fee_sum(result) -> float:
    return sum(
        float(item["package_fee_satoshis"])
        for item in result["decisions"]
        if item.get("outcome") == "selected" and "package_fee_satoshis" in item
    )


def test_shared_parent_is_counted_once_in_incremental_packages():
    frame = _frame([
        _tx("p", 10, 10, [{"kind": "coinbase"}]),
        _tx("a", 50, 10, [_parent("p", 0)]),
        _tx("b", 40, 10, [_parent("p", 1)]),
    ])
    result = select_fee_rate_window(frame, _capacity())
    assert result["status"] == "success"
    assert result["optimal"] is False
    assert _package_fee_sum(result) == result["total_fee_satoshis"]
    assert result["total_fee_satoshis"] == 100
    assert result["txids"].index("p") < result["txids"].index("a")


def test_fee_window_and_full_scan_match_the_ancestor_greedy():
    frame = _frame([
        _tx("p", 5, 20, [{"kind": "coinbase"}]),
        _tx("c", 90, 10, [_parent("p", 0)]),
        _tx("q", 30, 10, [{"kind": "coinbase"}]),
        _tx("r", 12, 25, [{"kind": "coinbase"}]),
    ])
    graph = build_dependency_graph(frame)
    capacity = _capacity(40)
    greedy = select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=False)
    window = select_fee_rate_window(frame, capacity, graph=graph)
    scan = select_unrestricted_fee_scan(frame, capacity, graph=graph)
    assert window["txids"] == greedy["txids"]
    assert scan["txids"] == greedy["txids"]
    assert window["total_fee_satoshis"] == greedy["total_fee_satoshis"]


def test_same_outpoint_is_rejected_and_capacity_stops_an_oversized_package():
    frame = _frame([
        _tx("p", 10, 10, [{"kind": "coinbase"}]),
        _tx("a", 100, 10, [_parent("p", 0)]),
        _tx("b", 80, 10, [_parent("p", 0)]),
        _tx("huge", 10_000, 500, [{"kind": "coinbase"}]),
    ])
    result = select_fee_rate_window(frame, _capacity(40))
    assert "a" in result["txids"]
    assert "b" not in result["txids"]
    assert "huge" not in result["txids"]
    reasons = {item["txid"]: item["reason"] for item in result["decisions"] if item["outcome"] == "rejected"}
    assert reasons["b"] == "conflict"
    assert reasons["huge"] == "capacity"
    validation = validate_candidate(frame, result["txids"], _capacity(40), build_dependency_graph(frame))
    assert validation["status"] == "pass"
    assert validation["conflicts"] == []
    assert validation["order_violations"] == []


def test_candidate_budget_returns_the_validated_prefix_and_records_the_stop():
    frame = _frame([
        _tx("a", 30, 10, [{"kind": "coinbase"}]),
        _tx("b", 20, 10, [{"kind": "coinbase"}]),
        _tx("c", 10, 10, [{"kind": "coinbase"}]),
    ])
    stopped = select_fee_rate_window(frame, _capacity(), max_candidates=1)
    full = select_fee_rate_window(frame, _capacity())
    assert stopped["runtime"]["selection_detail"]["stop_reason"] == "candidate_budget"
    assert stopped["optimal"] is False
    assert stopped["status"] == "success"
    assert len(stopped["txids"]) < len(full["txids"])
    assert stopped["total_fee_satoshis"] < full["total_fee_satoshis"]
    assert set(stopped["txids"]).issubset(set(full["txids"]))


def test_a_nonpositive_runtime_budget_commits_nothing():
    frame = _frame([_tx("a", 30, 10, [{"kind": "coinbase"}])])
    result = select_fee_rate_window(frame, _capacity(), runtime_budget_seconds=0)
    assert result["runtime"]["selection_detail"]["stop_reason"] == "time_limit"
    assert result["txids"] == []
    assert result["total_fee_satoshis"] == 0 or result["validation"]["status"] == "empty"
    assert result["optimal"] is False


def test_equal_fee_rate_prefers_the_lexicographically_larger_txid():
    frame = _frame([
        _tx("m", 10, 10, [{"kind": "coinbase"}]),
        _tx("z", 10, 10, [{"kind": "coinbase"}]),
    ])
    first = select_fee_rate_window(frame, _capacity(10))
    second = select_fee_rate_window(frame, _capacity(10))
    assert first["txids"] == second["txids"] == ["z"]


def test_ml_order_can_commit_a_lower_fee_rate_inside_the_safeguard():
    # b has the higher fee rate. a is inside 95 percent of that rate and has
    # the higher hybrid score, so the ML window commits a when capacity holds one.
    frame = _frame([
        _tx("a", 96, 10, [{"kind": "coinbase"}]),
        _tx("b", 100, 10, [{"kind": "coinbase"}]),
    ])
    scores = {"a": 1.0, "b": 0.0}
    chosen = select_adaptive_ai(frame, _capacity(10), scores, window=4, safeguard_ratio=0.95)
    guarded = select_adaptive_ai(frame, _capacity(10), scores, window=4, safeguard_ratio=1.0)
    assert chosen["txids"] == ["a"]
    assert guarded["txids"] == ["b"]
    assert chosen["runtime"]["selection_detail"]["ml_preferred_commits"] == 1
    assert chosen["optimal"] is False


def test_two_calls_produce_the_same_block_hash():
    frame = _frame([
        _tx("p", 5, 10, [{"kind": "coinbase"}]),
        _tx("c", 40, 10, [_parent("p", 0)]),
        _tx("q", 15, 10, [{"kind": "coinbase"}]),
    ])
    scores = {"p": 0.2, "c": 0.9, "q": 0.4}
    first = select_adaptive_ai(frame, _capacity(25), scores)
    second = select_adaptive_ai(frame, _capacity(25), scores)
    assert first["txids"] == second["txids"]
    assert first["block_hash"] == second["block_hash"]


def test_the_evaluation_does_not_write_older_experiment_directories():
    assert OUTPUT.name == "adaptive_ai_evaluation"
    refuse_protected(OUTPUT)
    for protected in PROTECTED:
        try:
            refuse_protected(protected)
        except RuntimeError:
            continue
        raise AssertionError(protected)


def test_failed_validation_is_not_revenue_and_a_zero_base_has_no_percent():
    assert reliable_fee({"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 10}) is None
    assert reliable_fee({"status": "pass", "total_fee_reliable": False, "total_fee_satoshis": 10}) is None
    assert reliable_fee({"status": "pass", "total_fee_reliable": True, "total_fee_satoshis": 10}) == 10
    assert percentage_change(5, 0) is None
    assert percentage_change(None, 4) is None
