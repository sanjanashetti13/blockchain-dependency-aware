"""Single-pass graph links and ancestor totals stay equivalent."""

from __future__ import annotations

import pandas as pd

from dependency_graph import build_dependency_graph
from dependency_selector import _eligible, select_dependency_fee_rate
from snapshot_contract import dependency_report
from strategy_comparison import valid_revenue


def _tx(txid, fee, size, refs):
    row = {
        "txid": txid,
        "fee_rate": None if fee is None or not size else fee / size,
        "size": size,
        "vsize": size,
        "vsize_vb": None if size is None else float(size),
        "vsize_reliable": size is not None,
        "weight": None if size is None else size * 4,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }
    if fee is not None:
        row["fee"] = fee
    return row


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _parent(txid, vout=0, confirmed=False):
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": confirmed}


def _coinbase():
    return {"kind": "coinbase"}


def _detail(result):
    return result["runtime"]["selection_detail"]


def test_long_chain_uses_single_parent_totals_without_a_fallback():
    rows = [_tx("n0", 1, 1, [_coinbase()])]
    for index in range(1, 8):
        rows.append(_tx(f"n{index}", index + 1, 1, [_parent(f"n{index - 1}")]))
    frame = pd.DataFrame(rows)
    graph = build_dependency_graph(frame)
    nodes = {node["txid"]: node for node in graph["nodes"]}
    assert nodes["n7"]["ancestor_txids"] == [f"n{index}" for index in range(7)]
    selected = select_dependency_fee_rate(frame, _capacity(8))
    assert selected["txids"] == [f"n{index}" for index in range(8)]
    assert valid_revenue(selected["validation"]) == 36
    assert selected["validation"]["total_size"] == 8
    detail = _detail(selected)
    assert detail["aggregation"] == "topological-single-parent"
    assert detail["aggregation_fallbacks"] == 0
    assert detail["closure_member_visits"] == 0
    assert _eligible.last_stats["outpoint_fallbacks"] == 0


def test_two_children_share_one_ancestor_without_double_counting():
    frame = pd.DataFrame([
        _tx("root", 5, 10, [_coinbase()]),
        _tx("low", 8, 10, [_parent("root")]),
        _tx("high", 30, 10, [_parent("root", 1)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert selected["txids"] == ["root", "high"]
    assert valid_revenue(selected["validation"]) == 35
    assert selected["validation"]["total_size"] == 20
    assert _detail(selected)["aggregation_fallbacks"] == 0


def test_diamond_counts_the_shared_ancestor_once():
    frame = pd.DataFrame([
        _tx("top", 10, 10, [_coinbase()]),
        _tx("left", 10, 10, [_parent("top", 0)]),
        _tx("right", 10, 10, [_parent("top", 1)]),
        _tx("join", 11, 10, [_parent("left", 0), _parent("right", 0)]),
    ])
    graph = build_dependency_graph(frame)
    nodes = {node["txid"]: node for node in graph["nodes"]}
    assert nodes["join"]["ancestor_txids"] == ["left", "right", "top"]
    assert nodes["top"]["child_txids"] == ["left", "right"]
    selected = select_dependency_fee_rate(frame, _capacity(40))
    assert selected["txids"] == ["top", "left", "right", "join"]
    assert valid_revenue(selected["validation"]) == 41
    assert selected["validation"]["total_size"] == 40
    assert selected["validation"]["status"] == "pass"
    detail = _detail(selected)
    assert detail["aggregation_fallbacks"] == 1
    assert detail["closure_member_visits"] == 4


def test_disconnected_components_conflicts_and_bad_rows_keep_their_results():
    frame = pd.DataFrame([
        _tx("rich", 50, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("poor", 40, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("left", 6, 10, [_coinbase()]),
        _tx("right", 7, 10, [_coinbase()]),
        _tx("dup", 1, 10, [_coinbase()]),
        _tx("dup", 9, 10, [_parent("missing", 0)]),
        _tx("bad", 80, 10, ["not-an-input"]),
        _tx("zero", 0, 10, [_coinbase()]),
        _tx("absent", None, 10, [_coinbase()]),
        _tx("wide", 100, 10, [_coinbase()]),
    ])
    graph = build_dependency_graph(frame)
    assert graph["edges"] == []
    assert graph["conflicts"] == [{"prev_txid": "outside", "vout": 1, "txids": ["poor", "rich"]}]
    assert any(issue["type"] == "duplicate_txid" and issue["txid"] == "dup" for issue in graph["issues"])
    assert any(issue["type"] == "malformed_input" for issue in graph["issues"])
    report, per_txid = dependency_report(frame)
    assert report["parents_unresolved"] >= 1
    assert per_txid["dup"]["parents"][0]["role"] == "unresolved"
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert selected["txids"] == ["rich", "wide"]
    assert valid_revenue(selected["validation"]) == 150
    assert selected["validation"]["status"] == "pass"
    reasons = {item["txid"]: item["reason"] for item in selected["decisions"]}
    assert reasons["poor"] == "conflict"
    assert reasons["left"] == "capacity"
    assert reasons["right"] == "capacity"
    assert reasons["dup"] == "partial_dependencies"
    assert reasons["bad"] == "partial_dependencies"
    assert reasons["zero"] == "unreliable_fee"
    assert reasons["absent"] == "unreliable_fee"


def test_equal_package_rates_still_prefer_the_larger_transaction_id():
    frame = pd.DataFrame([
        _tx("m", 20, 10, [_coinbase()]),
        _tx("z", 20, 10, [_coinbase()]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(10))
    assert selected["txids"] == ["z"]
    assert valid_revenue(selected["validation"]) == 20


def test_discarded_duplicate_row_still_counts_and_the_last_row_builds_the_edge():
    frame = pd.DataFrame([
        _tx("parent", 1, 10, [_coinbase()]),
        _tx("child", 2, 10, [_parent("absent", 0)]),
        _tx("child", 8, 10, [_parent("parent", 0)]),
    ])
    graph = build_dependency_graph(frame)
    report, _per_txid = dependency_report(frame)
    assert [(edge["parent_txid"], edge["child_txid"]) for edge in graph["edges"]] == [("parent", "child")]
    assert report["parents_unresolved"] == 1
    assert report["parents_in_snapshot"] == 1
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert selected["txids"] == ["parent", "child"]
    assert valid_revenue(selected["validation"]) == 9
