"""Dependency-aware package knapsack builder tests (non-ML)."""

from __future__ import annotations

import pandas as pd

from dependency_aware_knapsack import select_dependency_aware_knapsack
from dependency_graph import build_dependency_graph
from dependency_selector import select_individual_fee_rate_closed


def _tx(txid, fee, vsize, refs, fee_rate=None):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": (None if fee is None else fee / vsize) if fee_rate is None else fee_rate,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid, vout, confirmed=False):
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": confirmed}


def _capacity(limit=1_000_000):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def test_child_requires_parent_in_selected_block():
    frame = pd.DataFrame([
        _tx("parent", 10, 40, [{"kind": "coinbase"}]),
        _tx("child", 100, 40, [_parent("parent", 0)]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(100))
    assert selected["status"] == "success"
    assert "parent" in selected["txids"]
    assert "child" in selected["txids"]
    assert selected["txids"].index("parent") < selected["txids"].index("child")
    assert selected["validation"]["status"] == "pass"
    assert selected["total_fee_satoshis"] == 110
    assert selected["model"] is None


def test_package_that_exceeds_capacity_is_rejected():
    frame = pd.DataFrame([
        _tx("parent", 10, 60, [{"kind": "coinbase"}]),
        _tx("child", 100, 60, [_parent("parent", 0)]),
        _tx("solo", 20, 40, [{"kind": "coinbase"}]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(100))
    assert "child" not in selected["txids"]
    assert set(selected["txids"]) == {"solo"} or "solo" in selected["txids"]
    assert selected["total_size"] <= 100
    assert selected["knapsack"]["packages_rejected_capacity"] >= 1


def test_high_fee_package_beats_individual_fee_rate_choice():
    """Strict picks a high individual-rate child that forces a bulky parent.

    Knapsack package density prefers two independent medium-rate transactions.
    """
    frame = pd.DataFrame([
        _tx("parent", 1, 51, [{"kind": "coinbase"}]),
        _tx("child", 100, 10, [_parent("parent", 0)]),
        _tx("x", 90, 50, [{"kind": "coinbase"}]),
        _tx("y", 90, 50, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    strict = select_individual_fee_rate_closed(frame, capacity, graph=graph)
    knapsack = select_dependency_aware_knapsack(frame, capacity, graph=graph)
    assert set(strict["txids"]) == {"parent", "child"}
    assert strict["total_fee_satoshis"] == 101
    assert set(knapsack["txids"]) == {"x", "y"}
    assert knapsack["total_fee_satoshis"] == 180
    assert set(knapsack["txids"]) != set(strict["txids"])
    assert knapsack["validation"]["status"] == "pass"


def test_conflicting_transactions_are_not_both_selected():
    frame = pd.DataFrame([
        _tx("rich", 500, 100, [_parent("outside", 0, confirmed=True)]),
        _tx("poor", 100, 100, [_parent("outside", 0, confirmed=True)]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(200))
    assert selected["txids"] == ["rich"]
    assert selected["validation"]["conflict_free"] is True
    assert selected["total_fee_satoshis"] == 500


def test_missing_parent_stays_unresolved():
    frame = pd.DataFrame([
        _tx("known", 25, 50, [{"kind": "coinbase"}]),
        _tx("orphan", 999, 10, [_parent("missing", 0)]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(100))
    assert selected["txids"] == ["known"]
    reasons = {item["txid"]: item["reason"] for item in selected["decisions"]}
    assert reasons["orphan"] in {"partial_dependencies", "unavailable_inputs", "ancestor_not_selectable"}
    assert selected["total_fee_satoshis"] == 25


def test_duplicate_transactions_are_prevented():
    frame = pd.DataFrame([
        _tx("parent", 20, 40, [{"kind": "coinbase"}]),
        _tx("left", 30, 40, [_parent("parent", 0)]),
        _tx("right", 25, 40, [_parent("parent", 1)]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(120))
    assert len(selected["txids"]) == len(set(selected["txids"]))
    assert selected["validation"]["duplicate_count"] == 0
    assert "parent" in selected["txids"]


def test_exact_path_allows_shared_ancestor_siblings():
    """Two children sharing a parent must both be selectable under capacity."""
    frame = pd.DataFrame([
        _tx("parent", 100, 50, [{"kind": "coinbase"}]),
        _tx("left", 100, 50, [_parent("parent", 0)]),
        _tx("right", 80, 50, [_parent("parent", 1)]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(150))
    assert set(selected["txids"]) == {"parent", "left", "right"}
    assert selected["total_fee_satoshis"] == 280
    assert selected["knapsack"]["exactness"] == "exact_on_full_candidate_set"
    assert selected["optimal"] is True
    assert selected["validation"]["status"] == "pass"


def test_fee_and_virtual_size_accounting():
    frame = pd.DataFrame([
        _tx("a", 40, 20, [{"kind": "coinbase"}]),
        _tx("b", 60, 30, [{"kind": "coinbase"}]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(100))
    assert selected["total_fee_satoshis"] == 100
    assert selected["total_size"] == 50
    assert selected["validation"]["total_fee_satoshis"] == 100
    assert selected["validation"]["total_size"] == 50


def test_empty_eligible_set():
    frame = pd.DataFrame([
        _tx("orphan", 100, 10, [_parent("missing", 0)]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(100))
    assert selected["status"] == "failed" or selected["txids"] == []
    if selected["status"] == "success":
        assert selected["txids"] == []
        assert selected["validation"]["status"] in {"pass", "empty"}


def test_knapsack_does_not_use_ml_fields():
    frame = pd.DataFrame([
        _tx("solo", 50, 25, [{"kind": "coinbase"}]),
    ])
    selected = select_dependency_aware_knapsack(frame, _capacity(100))
    assert selected["model"] is None
    assert "search" not in selected
    assert selected["knapsack"]["algorithm"] == "dependency_aware_knapsack"
    assert selected["knapsack"]["packages_selected"] >= 1
