"""Repair-value accounting stays independent of invalid fees and old outputs."""

from __future__ import annotations

import pandas as pd

from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_ml
from hybrid_optimizer import select_hybrid_repair
from scripts.hybrid_repair_value_experiment import (
    OUTPUT,
    PROTECTED,
    ordered_id_sha256,
    percentage_change,
    refuse_protected,
    summarize,
    valid_fee,
)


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
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _capacity():
    return {"column": "vsize_vb", "unit": "vB", "limit": 100}


def test_valid_fee_rejects_a_failed_prototype_check():
    assert valid_fee({"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 50}) is None
    assert valid_fee({"status": "pass", "total_fee_reliable": True, "total_fee_satoshis": 50}) == 50.0
    assert valid_fee({"status": "pass", "total_fee_reliable": False, "total_fee_satoshis": 50}) is None
    assert percentage_change(10, 0) is None
    assert percentage_change(None, 10) is None
    assert percentage_change(11, 10) == 10


def test_summary_counts_missing_cells_and_does_not_divide_by_zero():
    summary = summarize([
        {"status": "skipped", "skip_reason": "generation limit"},
        {"status": "failed", "error": "timeout"},
        {"status": "completed", "plan": "independent", "n": 20, "seed": 1, "candidates": {
            "ai_seed": {"validation_status": "fail", "total_fee_satoshis": None},
            "hybrid_repair": {"validation_status": "fail", "total_fee_satoshis": None},
            "ancestor_fee_rate": {"validation_status": "pass", "total_fee_satoshis": 5},
        }, "hybrid": {"repair_seconds": 1.0, "accepted_repairs": 0}},
    ])
    assert summary["skipped"] == 1
    assert summary["failed"] == 1
    assert summary["completed"] == 1
    assert summary["fee_compared_with_ai"] == 0
    assert summary["improve_percent_of_compared"] is None
    assert summary["absolute_gain_satoshis"] is None
    assert summary["milliseconds_per_accepted_repair"] is None
    assert summary["percentage_gain"] is None


def test_the_experiment_directory_does_not_replace_older_results():
    assert OUTPUT.name == "hybrid_repair_value_experiment"
    refuse_protected(OUTPUT)
    for protected in PROTECTED:
        try:
            refuse_protected(protected)
        except RuntimeError:
            continue
        raise AssertionError(protected)


def test_the_ai_seed_is_the_candidate_hybrid_receives_and_still_validates():
    frame = pd.DataFrame([
        _tx("parent", 10, 40, [{"kind": "coinbase"}]),
        _tx("child", 30, 40, [{"kind": "parent", "txid": "parent", "vout": 0}]),
        _tx("other", 25, 40, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity()
    graph = build_dependency_graph(frame)
    scores = {"parent": 1.0, "child": 3.0, "other": 2.0}
    ai = select_dependency_ml(frame, capacity, scores, model={"active_version": "test"}, graph=graph, trace_memory=False)
    before = validate_candidate(frame, ai["txids"], capacity, graph)
    assert before["status"] == "pass"
    assert before["consensus_validation"] is False
    hybrid = select_hybrid_repair(
        frame, capacity, scores, model={"active_version": "test"}, graph=graph,
        seed_txids=list(ai["txids"]), engine="cached", adaptive=False, trace_memory=False,
        limits={"max_iterations": 3, "max_candidates": 6, "time_limit_seconds": 5.0},
    )
    after = validate_candidate(frame, hybrid["txids"], capacity, graph)
    assert hybrid["seed_source"] == "provided_ai_selection"
    assert hybrid["optimal"] is False
    assert after["status"] == "pass"
    assert hybrid["repair"]["initial_fee_satoshis"] == before["total_fee_satoshis"]
    assert ordered_id_sha256(ai["txids"])
    gain = valid_fee(after) - valid_fee(before)
    assert gain == after["total_fee_satoshis"] - before["total_fee_satoshis"]


def test_a_zero_repair_budget_records_time_limit_without_dropping_the_seed():
    frame = pd.DataFrame([
        _tx("parent", 10, 40, [{"kind": "coinbase"}]),
        _tx("child", 50, 40, [{"kind": "parent", "txid": "parent", "vout": 0}]),
    ])
    capacity = _capacity()
    graph = build_dependency_graph(frame)
    result = select_hybrid_repair(
        frame, capacity, {"parent": 1.0, "child": 1.0}, model={"active_version": "test"}, graph=graph,
        seed_txids=["parent", "child"], engine="cached", adaptive=False, trace_memory=False,
        limits={"max_iterations": 4, "max_candidates": 4, "time_limit_seconds": 0.0},
    )
    checked = validate_candidate(frame, result["txids"], capacity, graph)
    assert result["repair"]["stopped_reason"] == "time_limit"
    assert result["seed_source"] == "provided_ai_selection"
    assert checked["status"] == "pass"
    assert valid_fee(checked) == 60.0
    assert result["optimal"] is False
