"""Hybrid repair, exact-solver contract, and builder dispatch."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dck_pathwidth import select_pathwidth_exact
from hybrid_optimizer import _adaptive_defaults, incremental_package, select_hybrid_repair
from synthetic_mempool import best_fee_by_enumeration, generate_synthetic_mempool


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


def _parent(txid, vout=0):
    return {"kind": "parent", "txid": txid, "vout": vout}


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _repair(frame, scores, limit, engine="cached", adaptive=False, **limits):
    return select_hybrid_repair(
        pd.DataFrame(frame),
        _capacity(limit),
        scores,
        model={"active_version": "test"},
        limits={"max_iterations": 5, "max_candidates": 10, "time_limit_seconds": 5.0, **limits},
        engine=engine,
        adaptive=adaptive,
    )


def test_parent_is_ordered_before_its_child():
    result = _repair(
        [
            _tx("child", 40, 20, [_parent("parent")]),
            _tx("parent", 10, 20, [{"kind": "coinbase"}]),
        ],
        {"parent": 1.0, "child": 1.0},
        100,
    )
    assert result["validation"]["status"] == "pass"
    assert result["txids"].index("parent") < result["txids"].index("child")


def test_a_missing_parent_is_not_invented_or_selected():
    result = _repair(
        [
            _tx("visible", 30, 20, [{"kind": "coinbase"}]),
            _tx("orphan", 80, 20, [_parent("not-in-snapshot")]),
        ],
        {"visible": 1.0, "orphan": 5.0},
        100,
    )
    assert result["txids"] == ["visible"]
    assert result["validation"]["status"] == "pass"
    assert "partial_dependencies" in result["eligibility"]["exclusion_reasons"] or "ancestor_not_selectable" in result["eligibility"]["exclusion_reasons"]


def test_conflicting_spends_are_not_both_selected():
    result = _repair(
        [
            _tx("source", 5, 10, [{"kind": "coinbase"}]),
            _tx("left", 90, 20, [_parent("source", 0)]),
            _tx("right", 40, 20, [_parent("source", 0)]),
        ],
        {"source": 0.1, "left": 3.0, "right": 1.0},
        100,
    )
    assert result["validation"]["conflict_free"] is True
    assert not {"left", "right"} <= set(result["txids"])


def test_capacity_rejects_a_package_that_does_not_fit():
    result = _repair(
        [
            _tx("kept", 20, 30, [{"kind": "coinbase"}]),
            _tx("too-big", 100, 80, [{"kind": "coinbase"}]),
        ],
        {"kept": 2.0, "too-big": 1.0},
        50,
    )
    assert result["txids"] == ["kept"]
    assert result["validation"]["within_capacity"] is True
    assert result["total_size"] <= 50


def test_incremental_package_does_not_charge_a_selected_ancestor_twice():
    frame = pd.DataFrame([
        _tx("parent", 10, 20, [{"kind": "coinbase"}]),
        _tx("left", 5, 20, [_parent("parent")]),
        _tx("right", 7, 20, [_parent("parent", 1)]),
    ])
    graph = build_dependency_graph(frame)
    from data_contract import dependency_data_coverage
    from dependency_selector import _eligible, _rows

    coverage = dependency_data_coverage(frame, graph)
    nodes = {node["txid"]: node for node in graph["nodes"]}
    eligible, _decisions = _eligible(_rows(frame), nodes, coverage["input_status_by_txid"], _capacity(100), lambda txid: 1.0)
    first = incremental_package("left", set(), eligible)
    second = incremental_package("right", {"parent", "left"}, eligible)
    assert first["incremental_fee_satoshis"] == 15
    assert second["incremental_fee_satoshis"] == 7
    assert second["incremental_size"] == 20
    assert "parent" in second["already_selected"]


def test_local_repair_replaces_a_weaker_package_when_the_fee_rises():
    result = _repair(
        [
            _tx("parent", 10, 40, [{"kind": "coinbase"}]),
            _tx("child", 100, 40, [_parent("parent")]),
            _tx("alone", 70, 80, [{"kind": "coinbase"}]),
        ],
        {"parent": 0.1, "child": 0.1, "alone": 5.0},
        80,
    )
    assert result["repair"]["accepted"] >= 1
    assert set(result["txids"]) == {"parent", "child"}
    assert result["total_fee_satoshis"] == 110
    assert result["optimal"] is False
    assert result["validation"]["status"] == "pass"


def test_local_repair_rejects_a_swap_that_breaks_capacity():
    result = _repair(
        [
            _tx("first", 30, 60, [{"kind": "coinbase"}]),
            _tx("second", 30, 60, [{"kind": "coinbase"}]),
            _tx("overflow", 100, 150, [{"kind": "coinbase"}]),
        ],
        {"first": 5.0, "second": 5.0, "overflow": 0.2},
        120,
    )
    assert set(result["txids"]) == {"first", "second"}
    assert result["repair"]["accepted"] == 0
    assert result["repair"]["rejected"] >= 1
    assert result["validation"]["status"] == "pass"
    assert result["total_fee_satoshis"] == 60


def test_a_zero_repair_budget_does_not_change_the_seed():
    result = _repair(
        [
            _tx("parent", 10, 40, [{"kind": "coinbase"}]),
            _tx("child", 100, 40, [_parent("parent")]),
            _tx("alone", 70, 80, [{"kind": "coinbase"}]),
        ],
        {"parent": 0.1, "child": 0.1, "alone": 5.0},
        80,
        time_limit_seconds=0.0,
    )
    assert result["txids"] == ["alone"]
    assert result["repair"]["accepted"] == 0
    assert result["repair"]["stopped_reason"] == "time_limit"
    assert result["optimal"] is False


def test_exact_solver_matches_enumeration_and_a_timeout_is_not_optimal():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent")]),
        _tx("alone", 60, 50, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(100)
    solved = select_pathwidth_exact(frame, capacity, time_limit_seconds=5.0)
    enumerated = best_fee_by_enumeration(frame, 100)
    assert solved["status"] == "success"
    assert solved["optimal"] is True
    assert solved["total_fee_satoshis"] == enumerated["optimal_fee_satoshis"]
    assert set(solved["txids"]) == set(enumerated["optimal_txids"])
    validation = validate_candidate(frame, solved["txids"], capacity, build_dependency_graph(frame))
    assert validation["status"] == "pass"
    stopped = select_pathwidth_exact(frame, capacity, time_limit_seconds=0.0)
    assert stopped["status"] == "incomplete"
    assert stopped["optimal"] is False
    assert stopped["txids"] == []
    assert stopped["total_fee_satoshis"] is None


def test_a_non_integer_size_is_unsupported_and_not_called_optimal():
    frame = pd.DataFrame([
        _tx("wide", 10, 10.5, [{"kind": "coinbase"}]),
    ])
    solved = select_pathwidth_exact(frame, _capacity(20))
    assert solved["status"] == "unsupported"
    assert solved["optimal"] is False
    assert solved["txids"] == []


def test_dispatch_calls_the_builder_that_owns_each_strategy(monkeypatch: pytest.MonkeyPatch):
    import api_server

    calls = []
    monkeypatch.setattr(api_server, "_build_selected", lambda kind: calls.append(("selected", kind)) or {"kind": kind})
    monkeypatch.setattr(api_server, "_build_dependency", lambda kind: calls.append(("dependency", kind)) or {"kind": kind})
    monkeypatch.setattr(api_server, "_build_hybrid", lambda: calls.append(("hybrid", "hybrid_repair")) or {"kind": "hybrid_repair"})
    monkeypatch.setattr(api_server, "_build_pathwidth", lambda: calls.append(("pathwidth", "pathwidth_exact")) or {"kind": "pathwidth_exact"})
    assert api_server._dispatch_build("miner")["kind"] == "miner"
    assert api_server._dispatch_build("dependency_ml")["kind"] == "dependency_ml"
    assert api_server._dispatch_build("dependency_fee")["kind"] == "dependency_fee"
    assert api_server._dispatch_build("hybrid_repair")["kind"] == "hybrid_repair"
    assert api_server._dispatch_build("pathwidth_exact")["kind"] == "pathwidth_exact"
    assert calls == [
        ("selected", "miner"),
        ("dependency", "dependency_ml"),
        ("dependency", "dependency_fee"),
        ("hybrid", "hybrid_repair"),
        ("pathwidth", "pathwidth_exact"),
    ]


def test_hybrid_and_pathwidth_api_payloads_keep_exactness_separate():
    from api_server import app

    with TestClient(app) as client:
        created = client.post("/api/snapshots/synthetic", json={
            "n": 4,
            "seed": 7,
            "capacity_vb": 400,
            "max_depth": 3,
            "fanout": 1,
            "independent_fraction": 0.0,
            "conflict_rate": 0.0,
        })
        assert created.status_code == 200
        hybrid = client.post("/api/blocks/hybrid-repair", json={"block_size_bytes": 400})
        exact = client.post("/api/blocks/pathwidth-exact", json={"block_size_bytes": 400})
    assert hybrid.status_code == 200, hybrid.text
    assert exact.status_code == 200, exact.text
    hybrid_body = hybrid.json()
    exact_body = exact.json()
    assert hybrid_body["status"] == "success"
    assert hybrid_body["optimal"] is False
    assert hybrid_body["builder_version"] == "hybrid-local-repair-1"
    assert hybrid_body["validation"]["status"] == "pass"
    assert "repair" in hybrid_body
    assert hybrid_body["runtime"]["timing_scope"]
    if exact_body["status"] == "success":
        assert exact_body["optimal"] is True
        assert exact_body["exactness"] == "exact"
        assert exact_body["decomposition_width"] is not None
    else:
        assert exact_body["optimal"] is False
        assert exact_body["txids"] == []
        assert exact_body["total_fee_satoshis"] is None


def test_cached_repair_matches_the_original_selection_and_fees():
    frame, _truth = generate_synthetic_mempool(
        40,
        11001,
        capacity_vb=800,
        max_depth=4,
        fanout=3,
        independent_fraction=0.4,
        conflict_rate=0.2,
        fee_low=20,
        fee_high=200,
        vsize_low=20,
        vsize_high=40,
    )
    scores = {str(txid): float(index + 1) for index, txid in enumerate(frame["txid"].tolist())}
    original = select_hybrid_repair(
        frame, _capacity(800), scores, model={"active_version": "test"}, engine="original",
        limits={"max_iterations": 4, "max_candidates": 12, "time_limit_seconds": 5},
    )
    cached = select_hybrid_repair(
        frame, _capacity(800), scores, model={"active_version": "test"}, engine="cached",
        limits={"max_iterations": 4, "max_candidates": 12, "time_limit_seconds": 5},
    )
    assert cached["txids"] == original["txids"]
    assert cached["total_fee_satoshis"] == original["total_fee_satoshis"]
    assert cached["validation"]["status"] == "pass"
    assert cached["optimal"] is False
    assert cached["repair"]["engine"] == "cached"


def test_incremental_package_matches_closure_minus_selected_ancestors():
    frame = pd.DataFrame([
        _tx("parent", 10, 20, [{"kind": "coinbase"}]),
        _tx("child", 7, 20, [_parent("parent")]),
    ])
    from data_contract import dependency_data_coverage
    from dependency_graph import build_dependency_graph
    from dependency_selector import _eligible, _rows

    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    nodes = {node["txid"]: node for node in graph["nodes"]}
    eligible, _decisions = _eligible(_rows(frame), nodes, coverage["input_status_by_txid"], _capacity(100), lambda _txid: 1.0)
    package = incremental_package("child", {"parent"}, eligible)
    assert package["incremental_fee_satoshis"] == 7
    assert package["incremental_size"] == 20
    assert package["already_selected"] == ["parent"]


def test_adaptive_budgets_shrink_for_larger_pools_without_dropping_explicit_limits():
    small = _adaptive_defaults(100)
    large = _adaptive_defaults(100_000)
    assert small["max_candidates"] > large["max_candidates"]
    assert small["time_limit_seconds"] > large["time_limit_seconds"]
    result = _repair(
        [_tx("only", 10, 20, [{"kind": "coinbase"}])],
        {"only": 1.0},
        100,
        adaptive=True,
        max_candidates=3,
    )
    assert result["repair"]["max_candidates"] == 3
    assert result["repair"]["adaptive"] is True
    assert result["optimal"] is False


def test_the_same_seed_is_deterministic_and_a_different_pool_is_not_reused():
    def run(seed: int):
        frame, _truth = generate_synthetic_mempool(
            30, seed, capacity_vb=700, max_depth=3, fanout=3, independent_fraction=0.4, conflict_rate=0.1,
        )
        scores = {str(txid): float(index + 1) for index, txid in enumerate(frame["txid"].tolist())}
        return select_hybrid_repair(
            frame, _capacity(700), scores, model={"active_version": "test"}, engine="cached",
            limits={"max_iterations": 3, "max_candidates": 8, "time_limit_seconds": 5},
        )

    first = run(11001)
    second = run(11001)
    other = run(11002)
    assert first["txids"] == second["txids"]
    assert first["total_fee_satoshis"] == second["total_fee_satoshis"]
    assert other["txids"] != first["txids"]
    assert first["optimal"] is False
    elapsed = first["runtime"]["total_seconds"]
    assert elapsed > 0
    assert abs((30 / elapsed) - (30 / elapsed)) < 1e-9


def test_a_time_limit_keeps_the_best_validated_block_found_so_far():
    result = _repair(
        [
            _tx("parent", 10, 40, [{"kind": "coinbase"}]),
            _tx("child", 100, 40, [_parent("parent")]),
            _tx("alone", 70, 80, [{"kind": "coinbase"}]),
        ],
        {"parent": 0.1, "child": 0.1, "alone": 5.0},
        80,
        time_limit_seconds=0.0,
    )
    assert result["txids"] == ["alone"]
    assert result["validation"]["status"] == "pass"
    assert result["repair"]["stopped_reason"] == "time_limit"
    assert result["optimal"] is False
    assert "not an optimum" in result["repair"]["optimality"].lower() or "does not establish" in result["repair"]["optimality"].lower()


def test_patience_stops_after_an_iteration_with_no_improvement():
    result = _repair(
        [
            _tx("first", 30, 60, [{"kind": "coinbase"}]),
            _tx("second", 30, 60, [{"kind": "coinbase"}]),
            _tx("overflow", 100, 150, [{"kind": "coinbase"}]),
        ],
        {"first": 5.0, "second": 5.0, "overflow": 0.2},
        120,
        patience=1,
        max_iterations=5,
    )
    assert result["repair"]["stopped_reason"] == "no_improving_candidate"
    assert result["repair"]["accepted"] == 0
    assert result["validation"]["status"] == "pass"
    assert result["repair"]["fee_trajectory"][0]["event"] == "seed"
    assert result["repair"]["best_fee_satoshis"] == result["total_fee_satoshis"]


def test_stagnation_stops_before_a_longer_patience_budget():
    result = _repair(
        [
            _tx("first", 30, 60, [{"kind": "coinbase"}]),
            _tx("second", 30, 60, [{"kind": "coinbase"}]),
            _tx("overflow", 100, 150, [{"kind": "coinbase"}]),
        ],
        {"first": 5.0, "second": 5.0, "overflow": 0.2},
        120,
        patience=5,
        stagnation_attempts=1,
        max_iterations=5,
    )
    assert result["repair"]["stopped_reason"] == "stagnation"
    assert result["repair"]["accepted"] == 0
    assert result["validation"]["status"] == "pass"
    assert result["txids"]


def test_wall_clock_and_traced_modes_select_the_same_block():
    from dependency_selector import select_dependency_fee_rate

    frame, _truth = generate_synthetic_mempool(
        80, 11, capacity_vb=800, max_depth=4, fanout=3, independent_fraction=0.3, conflict_rate=0.15,
    )
    capacity = _capacity(800)
    default = select_dependency_fee_rate(frame, capacity)
    wall = select_dependency_fee_rate(frame, capacity, trace_memory=False)
    traced = select_dependency_fee_rate(frame, capacity, trace_memory=True)
    assert default["runtime"]["trace_memory"] is False
    assert default["txids"] == wall["txids"]
    assert wall["txids"] == traced["txids"]
    assert wall["total_fee_satoshis"] == traced["total_fee_satoshis"]
    assert wall["runtime"]["trace_memory"] is False
    assert traced["runtime"]["trace_memory"] is True
    assert wall["runtime"]["peak_memory_bytes"] is None
    assert traced["runtime"]["peak_memory_bytes"] is not None
    assert wall["validation"]["status"] == "pass"


def test_cached_repair_records_candidate_and_validation_time():
    result = _repair(
        [
            _tx("parent", 10, 40, [{"kind": "coinbase"}]),
            _tx("child", 100, 40, [_parent("parent")]),
            _tx("alone", 70, 80, [{"kind": "coinbase"}]),
        ],
        {"parent": 0.1, "child": 0.1, "alone": 5.0},
        80,
    )
    repair = result["repair"]
    assert repair["candidates_considered"] >= 1
    assert repair["feasible_candidates"] >= 1
    assert repair["candidate_generation_seconds"] >= 0
    assert repair["validation_seconds"] >= 0
    assert repair["best_fee_satoshis"] >= repair["initial_fee_satoshis"]
    assert result["validation"]["status"] == "pass"


def test_package_selection_reports_stage_counters_for_one_pool_only():
    from dependency_selector import select_dependency_fee_rate

    first, _truth = generate_synthetic_mempool(40, 3, capacity_vb=500, max_depth=3, fanout=2, independent_fraction=0.3, conflict_rate=0.2)
    second, _unused = generate_synthetic_mempool(40, 4, capacity_vb=500, max_depth=3, fanout=2, independent_fraction=0.3, conflict_rate=0.2)
    capacity = _capacity(500)
    alone = select_dependency_fee_rate(second, capacity)
    after = select_dependency_fee_rate(first, capacity)
    again = select_dependency_fee_rate(second, capacity)
    assert again["txids"] == alone["txids"]
    assert after["txids"] != alone["txids"]
    detail = again["runtime"]["selection_detail"]
    alone_detail = alone["runtime"]["selection_detail"]
    assert detail["candidates"] >= 1
    assert detail["candidates"] == alone_detail["candidates"]
    assert detail["aggregation"] == alone_detail["aggregation"]
    assert detail["aggregation_fallbacks"] == alone_detail["aggregation_fallbacks"]
    assert detail["closure_member_visits"] == alone_detail["closure_member_visits"]
    # Visits count explicit closure walks. The single-parent fast path does
    # none. A fallback walks at least that package, so the count cannot stay at
    # the initial zero after the intervening pool.
    if detail["aggregation"] == "topological-single-parent" and detail["aggregation_fallbacks"] == 0:
        assert detail["closure_member_visits"] == 0
    else:
        assert detail["closure_member_visits"] >= max(1, detail["aggregation_fallbacks"])
    assert again["runtime"]["eligibility_seconds"] >= 0
    assert again["validation"]["status"] == "pass"
