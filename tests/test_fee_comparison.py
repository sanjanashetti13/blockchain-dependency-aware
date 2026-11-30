"""Validated-fee comparison on one candidate set."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dependency_graph import build_dependency_graph
from dependency_selector import (
    best_validated_fee,
    select_dependency_fee_rate,
    select_individual_fee_rate_closed,
)
from fee_local_search import select_fee_improving_local_search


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


def _parent(txid, vout):
    return {"kind": "parent", "txid": txid, "vout": vout}


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _package_gap_frame():
    return pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])


def test_individual_closure_beats_ancestor_rate_when_the_child_package_is_better():
    frame = _package_gap_frame()
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    strict = select_individual_fee_rate_closed(frame, capacity, graph=graph)
    assert ancestor["validation"]["status"] == "pass"
    assert strict["validation"]["status"] == "pass"
    assert ancestor["total_fee_satoshis"] == 70
    assert strict["total_fee_satoshis"] == 110
    assert strict["txids"].index("parent") < strict["txids"].index("child")
    assert len(strict["txids"]) == len(set(strict["txids"]))
    chosen = best_validated_fee([ancestor, strict])
    assert chosen["total_fee_satoshis"] == 110
    assert chosen["optimal"] is False


def test_conflict_keeps_only_one_spend_and_capacity_is_enforced():
    frame = pd.DataFrame([
        _tx("low", 40, 50, [{"kind": "parent", "txid": "external", "vout": 0, "confirmed": True}]),
        _tx("high", 90, 50, [{"kind": "parent", "txid": "external", "vout": 0, "confirmed": True}]),
        _tx("wide", 5, 80, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    strict = select_individual_fee_rate_closed(frame, capacity, graph=graph)
    assert strict["validation"]["status"] == "pass"
    assert strict["validation"]["conflict_free"] is True
    assert not {"low", "high"} <= set(strict["txids"])
    assert "high" in strict["txids"]
    assert "wide" not in strict["txids"]
    assert strict["total_size"] <= 100


def test_gap_removal_drops_a_large_low_rate_transaction_instead_of_dust():
    """Four 1-sat dust outputs are the lowest fees, but only dropping the 60-sat transaction frees room."""
    frame = pd.DataFrame([
        _tx("dust-1", 1, 2, [{"kind": "coinbase"}]),
        _tx("dust-2", 1, 2, [{"kind": "coinbase"}]),
        _tx("dust-3", 1, 2, [{"kind": "coinbase"}]),
        _tx("dust-4", 1, 2, [{"kind": "coinbase"}]),
        _tx("other", 60, 46, [{"kind": "coinbase"}]),
        _tx("parent", 5, 40, [{"kind": "coinbase"}]),
        _tx("child", 80, 40, [{"kind": "parent", "txid": "parent", "vout": 0}]),
    ])
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    searched = select_fee_improving_local_search(
        frame, capacity, graph=graph, baseline_result=ancestor, max_evaluated=16, runtime_budget_seconds=2.0,
    )
    assert ancestor["validation"]["status"] == "pass"
    assert ancestor["total_fee_satoshis"] < 89
    assert searched["validation"]["status"] == "pass"
    assert searched["total_fee_satoshis"] >= 89
    assert searched["total_fee_satoshis"] > ancestor["total_fee_satoshis"]
    assert "child" in searched["txids"]
    assert searched["txids"].index("parent") < searched["txids"].index("child")
    assert searched["optimal"] is False


def test_beam_refill_replaces_one_package_with_two_higher_fee_packages():
    frame = pd.DataFrame([
        _tx("whale", 90, 70, [{"kind": "coinbase"}]),
        _tx("left", 60, 50, [{"kind": "coinbase"}]),
        _tx("right", 60, 50, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    missed = select_fee_improving_local_search(
        frame, capacity, graph=graph, baseline_result=ancestor, beam_width=0, max_evaluated=8, runtime_budget_seconds=2.0,
    )
    found = select_fee_improving_local_search(
        frame, capacity, graph=graph, baseline_result=ancestor, beam_width=4, max_evaluated=8, runtime_budget_seconds=2.0,
    )
    assert ancestor["total_fee_satoshis"] == 90
    assert missed["total_fee_satoshis"] == 90
    assert missed["search"]["zero_candidate_reason"]
    assert found["validation"]["status"] == "pass"
    assert found["total_fee_satoshis"] == 120
    assert set(found["txids"]) == {"left", "right"}
    assert found["search"]["accepted_improvements"] >= 1
    assert found["optimal"] is False
    assert missed["search"]["candidates_generated"] == 0
    assert missed["search"]["candidates_evaluated"] == 0
    assert missed["search"]["proposals_attempted"] > 0
    assert missed["search"]["proposals_rejected_before_evaluation"] == missed["search"]["proposals_attempted"]
    assert missed["search"]["skip_reason_total"] == (
        missed["search"]["skipped_capacity"]
        + missed["search"]["skipped_fee_not_higher"]
        + missed["search"]["skipped_dependency"]
        + missed["search"]["skipped_conflict"]
    )
    assert missed["search"]["skip_reason_total"] >= 1


def test_size_matched_swap_is_evaluated_despite_oversized_high_rate_traps():
    """Replace a small selected package with a larger leftover that ancestor could not fit.

    Thirty 200 vB traps outrank the improving 20 vB package on fee rate. They cannot
    fit in a 100 vB block. The search must still generate, evaluate, and accept the swap.
    """
    rows = [
        _tx("big", 800, 80, [{"kind": "coinbase"}]),
        _tx("dust", 45, 15, [{"kind": "coinbase"}]),
        _tx("fit", 50, 20, [{"kind": "coinbase"}]),
    ]
    rows.extend(_tx(f"trap-{index:02d}", 4000, 200, [{"kind": "coinbase"}]) for index in range(30))
    frame = pd.DataFrame(rows)
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    searched = select_fee_improving_local_search(
        frame,
        capacity,
        graph=graph,
        baseline_result=ancestor,
        max_candidates_per_round=8,
        max_evaluated=24,
        runtime_budget_seconds=2.0,
        beam_width=4,
        pair_removal=True,
    )
    assert ancestor["validation"]["status"] == "pass"
    assert ancestor["total_fee_satoshis"] == 845
    assert set(ancestor["txids"]) == {"big", "dust"}
    assert searched["validation"]["status"] == "pass"
    assert searched["total_fee_satoshis"] == 850
    assert set(searched["txids"]) == {"big", "fit"}
    assert searched["search"]["candidates_generated"] >= 1
    assert searched["search"]["candidates_evaluated"] >= 1
    assert searched["search"]["accepted_improvements"] >= 1
    assert searched["search"]["skip_reason_total"] == (
        searched["search"]["skipped_capacity"]
        + searched["search"]["skipped_fee_not_higher"]
        + searched["search"]["skipped_dependency"]
        + searched["search"]["skipped_conflict"]
    )
    assert searched["optimal"] is False


def test_beam_refill_still_finds_a_one_for_many_when_traps_dominate_fee_rate():
    rows = [
        _tx("whale", 90, 70, [{"kind": "coinbase"}]),
        _tx("left", 60, 50, [{"kind": "coinbase"}]),
        _tx("right", 60, 50, [{"kind": "coinbase"}]),
    ]
    rows.extend(_tx(f"trap-{index:02d}", 400, 200, [{"kind": "coinbase"}]) for index in range(30))
    frame = pd.DataFrame(rows)
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    searched = select_fee_improving_local_search(
        frame,
        capacity,
        graph=graph,
        baseline_result=ancestor,
        max_candidates_per_round=8,
        max_evaluated=16,
        runtime_budget_seconds=2.0,
        beam_width=4,
    )
    assert ancestor["total_fee_satoshis"] == 90
    assert searched["validation"]["status"] == "pass"
    assert searched["total_fee_satoshis"] == 120
    assert set(searched["txids"]) == {"left", "right"}
    assert searched["search"]["accepted_improvements"] >= 1


def test_residual_capacity_add_from_a_tight_incumbent():
    frame = pd.DataFrame([
        _tx("big", 800, 80, [{"kind": "coinbase"}]),
        _tx("fit", 50, 20, [{"kind": "coinbase"}]),
    ])
    graph = build_dependency_graph(frame)
    tight = select_dependency_fee_rate(frame, _capacity(80), graph=graph)
    searched = select_fee_improving_local_search(
        frame,
        _capacity(100),
        graph=graph,
        baseline_result=tight,
        incumbent=tight,
        max_evaluated=8,
        runtime_budget_seconds=2.0,
        beam_width=2,
    )
    assert tight["total_fee_satoshis"] == 800
    assert searched["total_fee_satoshis"] == 850
    assert set(searched["txids"]) == {"big", "fit"}
    assert searched["search"]["accepted_improvements"] >= 1
    assert searched["validation"]["status"] == "pass"


def test_zero_candidate_reason_is_reported_when_nothing_beats_the_block():
    frame = pd.DataFrame([
        _tx("only", 10, 10, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, _capacity(100), beam_width=2, runtime_budget_seconds=1.0)
    assert result["total_fee_satoshis"] == 10
    assert result["search"]["candidates_evaluated"] == 0
    assert result["search"]["accepted_improvements"] == 0
    assert result["search"]["stop_reason"] == "no_feasible_candidates"
    assert "none was sent to the prototype validator" in result["search"]["zero_candidate_reason"]
    assert result["search"]["proposals_attempted"] == 0


def test_stop_reason_is_not_no_improving_when_nothing_was_evaluated():
    frame = pd.DataFrame([
        _tx("a", 10, 10, [{"kind": "coinbase"}]),
        _tx("b", 9, 10, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, _capacity(10), max_evaluated=0, runtime_budget_seconds=1.0)
    assert result["search"]["candidates_evaluated"] == 0
    assert result["search"]["stop_reason"] == "candidate_budget_exhausted"
    assert result["search"]["stop_reason"] != "no_improving_candidate"


def test_xgboost_ranker_does_not_replace_the_fee_acceptance_rule():
    rows = [
        _tx("big", 800, 80, [{"kind": "coinbase"}]),
        _tx("dust", 45, 15, [{"kind": "coinbase"}]),
        _tx("fit", 50, 20, [{"kind": "coinbase"}]),
    ]
    rows.extend(_tx(f"trap-{index:02d}", 4000, 200, [{"kind": "coinbase"}]) for index in range(30))
    frame = pd.DataFrame(rows)
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    budget = dict(
        baseline_result=ancestor,
        max_candidates_per_round=8,
        max_evaluated=24,
        runtime_budget_seconds=2.0,
        beam_width=4,
        pair_removal=True,
    )
    deterministic = select_fee_improving_local_search(frame, capacity, graph=graph, move_ranker=None, **budget)
    assert deterministic["total_fee_satoshis"] == 850
    path = Path("experiments/ml_local_search/artifacts/xgb_fee_delta.joblib")
    try:
        from experiments.ml_local_search.xgb_rank import load_ranker

        ranker = load_ranker(path)
        load_error = None
    except Exception as exc:
        ranker = None
        load_error = f"{type(exc).__name__}: {exc}"
    if ranker is None:
        assert load_error
        return
    guided = select_fee_improving_local_search(
        frame, capacity, graph=graph, move_ranker=ranker, order_full_batch=True, **budget,
    )
    assert guided["validation"]["status"] == "pass"
    assert guided["total_fee_satoshis"] == deterministic["total_fee_satoshis"]
    assert set(guided["txids"]) == set(deterministic["txids"])
    assert guided["search"]["accepted_improvements"] >= 1


def test_search_keeps_a_better_supplied_incumbent():
    frame = _package_gap_frame()
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    strict = select_individual_fee_rate_closed(frame, capacity, graph=graph)
    searched = select_fee_improving_local_search(
        frame, capacity, graph=graph, baseline_result=ancestor, incumbent=strict,
        max_evaluated=0, runtime_budget_seconds=0,
    )
    assert ancestor["total_fee_satoshis"] == 70
    assert strict["total_fee_satoshis"] == 110
    assert searched["total_fee_satoshis"] == 110
    assert set(searched["txids"]) == set(strict["txids"])
    assert searched["baseline"]["total_fee_satoshis"] == 70


def test_local_search_does_not_replace_a_block_with_an_equal_fee():
    frame = pd.DataFrame([
        _tx("a", 30, 40, [{"kind": "coinbase"}]),
        _tx("b", 30, 40, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(40)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    searched = select_fee_improving_local_search(
        frame, capacity, graph=graph, proposal="fee_rate", runtime_budget_seconds=1.0, max_evaluated=8,
    )
    assert ancestor["validation"]["status"] == "pass"
    assert searched["total_fee_satoshis"] == ancestor["total_fee_satoshis"]
    assert searched.get("xgboost_status", "not_used") != "used"


def test_improved_choice_keeps_the_higher_validated_fee():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [{"kind": "parent", "txid": "parent", "vout": 0}]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph)
    strict = select_individual_fee_rate_closed(frame, capacity, graph=graph)
    chosen = best_validated_fee([ancestor, strict])
    assert ancestor["total_fee_satoshis"] == 70
    assert strict["total_fee_satoshis"] == 110
    assert chosen["total_fee_satoshis"] == 110
    assert chosen["validation"]["status"] == "pass"
    small = {"total_fee_satoshis": 80, "total_fee_reliable": True, "txids": ["a"], "validation": {"status": "pass"}}
    large = {"total_fee_satoshis": 80, "total_fee_reliable": True, "txids": ["a", "b"], "validation": {"status": "pass"}}
    assert best_validated_fee([small, large])["txids"] == ["a", "b"]
    valid = {"total_fee_satoshis": 80, "total_fee_reliable": True, "txids": ["a"], "validation": {"status": "pass"}, "optimal": False}
    invalid = {"total_fee_satoshis": 500, "total_fee_reliable": False, "txids": ["b", "c"], "validation": {"status": "fail"}, "optimal": False}
    assert best_validated_fee([invalid, valid])["total_fee_satoshis"] == 80
