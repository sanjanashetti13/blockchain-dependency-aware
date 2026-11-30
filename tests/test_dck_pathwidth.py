"""Exact MaxDCK checks against exhaustive enumeration. Not consensus validation."""

from __future__ import annotations

import pandas as pd

from candidate_validation import validate_candidate
from dck_pathwidth import select_pathwidth_exact, solve_max_dck
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from path_decomposition import minimum_path_decomposition, undirected_edge, validate_path_decomposition
from synthetic_mempool import best_fee_by_enumeration, generate_synthetic_mempool


def _tx(txid, fee, vsize, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": None if fee is None else fee / vsize,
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


def _expect(frame, limit):
    oracle = best_fee_by_enumeration(frame, limit)
    solved = select_pathwidth_exact(frame, _capacity(limit))
    assert solved["status"] == "success", solved.get("reason")
    assert solved["optimal"] is True
    assert solved["exactness"] == "exact"
    assert solved["total_fee_satoshis"] == oracle["optimal_fee_satoshis"]
    assert set(solved["txids"]) == set(oracle["optimal_txids"])
    assert solved["validation"]["status"] in {"pass", "empty"}
    assert solved["validation"]["consensus_validation"] is False
    runtime = solved["runtime"]
    assert "decomposition_seconds" in runtime
    assert "dp_seconds" in runtime
    assert runtime["peak_traced_bytes"] is not None


def test_independent_transactions_match_the_exhaustive_optimum():
    frame = pd.DataFrame([
        _tx("a", 5, 2, _coinbase()),
        _tx("b", 9, 3, _coinbase()),
        _tx("c", 7, 3, _coinbase()),
    ])
    _expect(frame, 5)


def test_a_dependency_chain_requires_ancestors():
    frame = pd.DataFrame([
        _tx("a", 4, 2, _coinbase()),
        _tx("b", 6, 2, [_parent("a", 0)]),
        _tx("c", 20, 2, [_parent("b", 0)]),
    ])
    _expect(frame, 4)
    solved = select_pathwidth_exact(frame, _capacity(4))
    assert set(solved["txids"]) == {"a", "b"}


def test_shared_ancestor_is_counted_once():
    frame = pd.DataFrame([
        _tx("parent", 3, 2, _coinbase()),
        _tx("left", 8, 2, [_parent("parent", 0)]),
        _tx("right", 9, 2, [_parent("parent", 1)]),
    ])
    _expect(frame, 4)


def test_conflicting_spends_cannot_both_be_selected():
    frame = pd.DataFrame([
        _tx("source", 1, 1, _coinbase()),
        _tx("cheap", 5, 2, [_parent("source", 0)]),
        _tx("dear", 12, 2, [_parent("source", 0)]),
    ])
    _expect(frame, 5)


def test_capacity_excludes_the_heavier_positive_fee_set():
    frame = pd.DataFrame([
        _tx("small", 6, 2, _coinbase()),
        _tx("large", 10, 5, _coinbase()),
    ])
    _expect(frame, 4)


def test_dependency_and_conflict_together_match_enumeration():
    frame = pd.DataFrame([
        _tx("parent", 2, 1, _coinbase()),
        _tx("child", 15, 2, [_parent("parent", 0)]),
        _tx("rival", 9, 2, [_parent("parent", 0)]),
        _tx("other", 8, 2, _coinbase()),
    ])
    _expect(frame, 5)


def test_exact_solver_finds_the_fee_the_greedy_ancestor_rule_misses():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, _coinbase()),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, _coinbase()),
    ])
    greedy = select_dependency_fee_rate(frame, _capacity(100))
    solved = select_pathwidth_exact(frame, _capacity(100))
    oracle = best_fee_by_enumeration(frame, 100)
    assert greedy["total_fee_satoshis"] == 70
    assert greedy["optimal"] is False
    assert solved["optimal"] is True
    assert solved["total_fee_satoshis"] == 110
    assert solved["total_fee_satoshis"] == oracle["optimal_fee_satoshis"]
    assert set(solved["txids"]) == {"parent", "child"}


def test_non_integer_size_is_unsupported_and_not_labeled_exact():
    frame = pd.DataFrame([_tx("a", 5, 1.5, _coinbase())])
    solved = select_pathwidth_exact(frame, _capacity(2))
    assert solved["status"] == "unsupported"
    assert solved["optimal"] is False
    assert solved["txids"] == []


def test_state_limit_stops_before_claiming_an_optimum():
    instance = {
        "items": ["a"],
        "fee": {"a": 5},
        "weight": {"a": 1},
        "dependencies": [],
        "conflicts": [],
        "capacity": 100,
    }
    solved = solve_max_dck(instance, bags=[["a"]], state_limit=1)
    assert solved["status"] == "unsupported"
    assert solved["optimal"] is False
    assert solved["txids"] == []
    assert solved["total_fee_satoshis"] is None


def test_a_decomposition_that_misses_an_edge_is_malformed():
    instance = {
        "items": ["a", "b"],
        "fee": {"a": 3, "b": 4},
        "weight": {"a": 1, "b": 1},
        "dependencies": [("b", "a")],
        "conflicts": [],
        "capacity": 2,
    }
    solved = solve_max_dck(instance, bags=[["a"], ["b"]])
    assert solved["status"] == "malformed"
    assert solved["optimal"] is False


def test_a_longer_path_uses_a_width_one_decomposition_and_matches_enumeration():
    rows = [_tx("t00", 3, 2, _coinbase())]
    for index in range(1, 12):
        rows.append(_tx(f"t{index:02d}", 4 + index, 2, [_parent(f"t{index - 1:02d}", 0)]))
    frame = pd.DataFrame(rows)
    solved = select_pathwidth_exact(frame, _capacity(10))
    oracle = best_fee_by_enumeration(frame, 10)
    assert solved["optimal"] is True
    assert solved["decomposition"]["width"] == 1
    assert solved["decomposition"]["method"] == "disjoint_paths"
    assert solved["total_fee_satoshis"] == oracle["optimal_fee_satoshis"]
    assert set(solved["txids"]) == set(oracle["optimal_txids"])


def test_negative_fee_parent_is_taken_only_when_the_child_pays():
    frame = pd.DataFrame([
        _tx("parent", -5, 1, _coinbase()),
        _tx("child", 20, 1, [_parent("parent", 0)]),
        _tx("alone", 6, 1, _coinbase()),
    ])
    _expect(frame, 2)


def test_a_branch_within_the_search_limit_matches_enumeration():
    frame = pd.DataFrame([
        _tx("hub", 1, 1, _coinbase()),
        _tx("left", 9, 1, [_parent("hub", 0)]),
        _tx("middle", 4, 1, [_parent("hub", 1)]),
        _tx("right", 8, 1, [_parent("hub", 2)]),
    ])
    solved = select_pathwidth_exact(frame, _capacity(3))
    oracle = best_fee_by_enumeration(frame, 3)
    assert solved["optimal"] is True
    assert solved["decomposition"]["method"] == "vertex_separation_search"
    assert solved["decomposition"]["minimum_width_proven"] is True
    assert solved["decomposition"]["width"] == 1
    assert solved["total_fee_satoshis"] == oracle["optimal_fee_satoshis"]
    assert set(solved["txids"]) == {"hub", "left", "right"}


def test_an_empty_instance_is_an_exact_zero_fee():
    solved = solve_max_dck({
        "items": [],
        "fee": {},
        "weight": {},
        "dependencies": [],
        "conflicts": [],
        "capacity": 10,
    })
    assert solved["status"] == "success"
    assert solved["optimal"] is True
    assert solved["exactness"] == "exact"
    assert solved["txids"] == []
    assert solved["total_fee_satoshis"] == 0


def test_equal_fees_match_the_enumeration_optimum():
    frame = pd.DataFrame([
        _tx("a", 5, 1, _coinbase()),
        _tx("b", 5, 1, _coinbase()),
    ])
    solved = select_pathwidth_exact(frame, _capacity(1))
    oracle = best_fee_by_enumeration(frame, 1)
    assert solved["optimal"] is True
    assert solved["total_fee_satoshis"] == 5
    assert solved["total_fee_satoshis"] == oracle["optimal_fee_satoshis"]
    assert len(solved["txids"]) == 1


def test_nothing_fits_returns_the_empty_exact_selection():
    frame = pd.DataFrame([_tx("a", 9, 4, _coinbase())])
    solved = select_pathwidth_exact(frame, _capacity(0))
    assert solved["optimal"] is True
    assert solved["txids"] == []
    assert solved["total_fee_satoshis"] == 0
    assert solved["validation"]["status"] == "empty"


def test_a_zero_time_limit_is_incomplete_and_returns_no_selection():
    frame = pd.DataFrame([
        _tx("a", 4, 2, _coinbase()),
        _tx("b", 6, 2, [_parent("a", 0)]),
        _tx("c", 8, 2, [_parent("b", 0)]),
    ])
    solved = select_pathwidth_exact(frame, _capacity(6), time_limit_seconds=-1.0)
    assert solved["status"] == "incomplete"
    assert solved["optimal"] is False
    assert solved["exactness"] == "incomplete"
    assert solved["txids"] == []
    assert solved["total_fee_satoshis"] is None


def test_a_self_dependency_is_malformed():
    solved = solve_max_dck({
        "items": ["a"],
        "fee": {"a": 1},
        "weight": {"a": 1},
        "dependencies": [("a", "a")],
        "conflicts": [],
        "capacity": 1,
    })
    assert solved["status"] == "malformed"
    assert solved["optimal"] is False
    assert solved["txids"] == []
    assert solved["total_fee_satoshis"] is None


def test_a_branch_above_the_layout_search_limit_is_unsupported():
    rows = [_tx("hub", 1, 1, _coinbase())]
    for index in range(9):
        rows.append(_tx(f"leaf{index}", 3, 1, [_parent("hub", 0)]))
    solved = select_pathwidth_exact(pd.DataFrame(rows), _capacity(4))
    assert solved["status"] == "unsupported"
    assert solved["optimal"] is False
    assert solved["txids"] == []
    assert solved["decomposition"]["width"] is None


def test_a_repeated_outpoint_inside_one_transaction_is_not_exact():
    frame = pd.DataFrame([
        _tx("parent", 1, 1, _coinbase()),
        _tx("child", 10, 1, [_parent("parent", 0), _parent("parent", 0)]),
        _tx("other", 4, 1, _coinbase()),
    ])
    graph = build_dependency_graph(frame)
    assert any(issue.get("type") == "repeated_outpoint" and issue.get("txid") == "child" for issue in graph["issues"])
    rejected = validate_candidate(frame, ["parent", "child"], _capacity(5), graph)
    assert rejected["status"] == "fail"
    assert rejected["conflict_free"] is False
    assert rejected["consensus_validation"] is False
    assert any(item.get("repeated_within_transaction") is True for item in rejected["conflicts"])
    solved = select_pathwidth_exact(frame, _capacity(5), graph)
    assert solved["optimal"] is True
    assert solved["exactness"] == "exact"
    assert solved["total_fee_satoshis"] == 5
    assert set(solved["txids"]) == {"parent", "other"}
    assert "child" not in solved["txids"]
    assert any(item.get("reason") == "repeated_outpoint" and item.get("txid") == "child" for item in solved["decisions"])
    assert solved["validation"]["status"] == "pass"
    assert solved["validation"]["consensus_validation"] is False


def test_three_spenders_of_one_outpoint_keep_only_the_best_package():
    frame = pd.DataFrame([
        _tx("parent", 1, 1, _coinbase()),
        _tx("low", 2, 1, [_parent("parent", 0)]),
        _tx("mid", 4, 1, [_parent("parent", 0)]),
        _tx("high", 5, 1, [_parent("parent", 0)]),
    ])
    _expect(frame, 6)
    solved = select_pathwidth_exact(frame, _capacity(6))
    assert set(solved["txids"]) == {"parent", "high"}
    assert solved["total_fee_satoshis"] == 6


def test_distinct_output_indexes_can_both_be_selected():
    frame = pd.DataFrame([
        _tx("parent", 1, 1, _coinbase()),
        _tx("left", 3, 1, [_parent("parent", 0)]),
        _tx("right", 4, 1, [_parent("parent", 1)]),
    ])
    _expect(frame, 3)
    solved = select_pathwidth_exact(frame, _capacity(3))
    assert set(solved["txids"]) == {"parent", "left", "right"}
    assert solved["total_fee_satoshis"] == 8


def test_capacity_exact_and_one_unit_over_use_the_same_vbyte_unit():
    frame = pd.DataFrame([
        _tx("left", 3, 2, _coinbase()),
        _tx("right", 4, 2, _coinbase()),
    ])
    exact = select_pathwidth_exact(frame, _capacity(4))
    over = select_pathwidth_exact(frame, _capacity(3))
    assert exact["optimal"] is True and exact["exactness"] == "exact"
    assert exact["total_fee_satoshis"] == 7
    assert set(exact["txids"]) == {"left", "right"}
    assert exact["total_size"] == 4
    assert exact["validation"]["within_capacity"] is True
    assert exact["validation"]["capacity_unit"] == "vB"
    assert over["optimal"] is True and over["exactness"] == "exact"
    assert over["total_fee_satoshis"] == 4
    assert over["txids"] == ["right"]
    assert over["total_size"] == 2
    assert over["validation"]["capacity_unit"] == "vB"


def test_duplicate_snapshot_ids_are_not_reported_as_exact():
    frame = pd.DataFrame([
        _tx("same", 1, 1, _coinbase()),
        _tx("same", 9, 1, _coinbase()),
    ])
    graph = build_dependency_graph(frame)
    assert any(issue.get("type") == "duplicate_txid" and issue.get("txid") == "same" for issue in graph["issues"])
    solved = select_pathwidth_exact(frame, _capacity(1), graph)
    assert solved["status"] == "unsupported"
    assert solved["optimal"] is False
    assert solved["exactness"] == "unsupported"
    assert solved["txids"] == []
    assert solved["total_fee_satoshis"] is None
    assert "last row" in str(solved.get("reason"))


def test_chain_conflict_pool_keeps_the_measured_exact_selection():
    """Seed 61007 is the profiled 8-transaction chain-and-conflict pool.

    The layout search may stop an order once a bag is already too wide, but
    the first minimum-width order and the DP selection stay the same.
    """
    frame, _truth = generate_synthetic_mempool(
        8, 61007, capacity_vb=16, max_depth=4, fanout=2, independent_fraction=0.25,
        conflict_rate=0.5, fee_low=3, fee_high=30, vsize_low=2, vsize_high=4,
    )
    graph = build_dependency_graph(frame)
    solved = select_pathwidth_exact(frame, _capacity(16), graph)
    assert solved["status"] == "success"
    assert solved["optimal"] is True
    assert solved["exactness"] == "exact"
    assert solved["total_fee_satoshis"] == 127
    assert solved["txids"] == [
        "synthetic-61007-000000",
        "synthetic-61007-000001",
        "synthetic-61007-000002",
        "synthetic-61007-000005",
        "synthetic-61007-000006",
        "synthetic-61007-000007",
    ]
    assert solved["runtime"]["state_count"] == 918
    assert solved["decomposition"]["width"] == 2
    assert solved["decomposition"]["method"] == "vertex_separation_search"
    assert solved["validation"]["status"] == "pass"
    names = [node["txid"] for node in graph["nodes"]]
    edges = []
    for edge in graph.get("edges") or []:
        edges.append(undirected_edge(edge["parent_txid"], edge["child_txid"]))
    for group in graph.get("conflicts") or []:
        members = group.get("txids") or []
        for left_index, left in enumerate(members):
            for right in members[left_index + 1:]:
                edges.append(undirected_edge(left, right))
    found = minimum_path_decomposition(names, list(set(edges)))
    assert found is not None
    assert found["width"] == 2
    assert validate_path_decomposition(names, list(set(edges)), found["bags"]) is None

