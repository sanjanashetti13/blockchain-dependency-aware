"""Disjoint parent packages add exactly. Overlaps keep the closure sum."""

from __future__ import annotations

import pandas as pd

from dependency_selector import (
    _aggregate_ancestor_totals,
    _eligible,
    _explicit_closure_sums,
    _rows,
    select_dependency_fee_rate,
)
from dependency_graph import build_dependency_graph
from data_contract import dependency_data_coverage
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


def _package_maps(frame, limit):
    built = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, built)
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built["nodes"]}
    eligible, _decisions = _eligible(
        rows,
        nodes,
        coverage["input_status_by_txid"],
        _capacity(limit),
        None,
        outpoints=built.get("outpoints_by_txid"),
    )
    parents_of = {}
    children_of = {}
    for txid, item in eligible.items():
        parents = [parent for parent in item["direct_parents"] if parent in eligible and parent != txid]
        parents_of[txid] = parents
        for parent in parents:
            children_of.setdefault(parent, []).append(txid)
    return eligible, parents_of, children_of


def _assert_matches_explicit_closure(frame, limit):
    eligible, parents_of, children_of = _package_maps(frame, limit)
    reference_fee, reference_size, reference_count = {}, {}, {}
    _explicit_closure_sums(eligible, reference_fee, reference_size, reference_count, {}, {})
    fee, size, count = {}, {}, {}
    detail = {"disjoint_parent_packages": 0}
    _aggregate_ancestor_totals(eligible, parents_of, children_of, fee, size, count, detail)
    assert fee == reference_fee
    assert size == reference_size
    assert count == reference_count


def test_disjoint_parents_add_without_a_closure_walk():
    frame = pd.DataFrame([
        _tx("a", 10, 10, [_coinbase()]),
        _tx("b", 10, 10, [_coinbase()]),
        _tx("child", 10, 10, [_parent("a", 0), _parent("b", 0)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(30))
    assert selected["txids"] == ["a", "b", "child"]
    assert valid_revenue(selected["validation"]) == 30
    assert selected["validation"]["total_size"] == 30
    assert selected["validation"]["within_capacity"] is True
    detail = _detail(selected)
    assert detail["aggregation_fallbacks"] == 0
    assert detail["closure_member_visits"] == 0
    assert detail["disjoint_parent_packages"] == 1


def test_diamond_still_uses_the_explicit_closure_sum():
    frame = pd.DataFrame([
        _tx("top", 10, 10, [_coinbase()]),
        _tx("left", 10, 10, [_parent("top", 0)]),
        _tx("right", 10, 10, [_parent("top", 1)]),
        _tx("join", 11, 10, [_parent("left", 0), _parent("right", 0)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(40))
    assert selected["txids"] == ["top", "left", "right", "join"]
    assert valid_revenue(selected["validation"]) == 41
    assert selected["validation"]["total_size"] == 40
    detail = _detail(selected)
    assert detail["aggregation_fallbacks"] == 1
    assert detail["closure_member_visits"] == 4
    assert detail["disjoint_parent_packages"] == 0


def test_layered_graph_mixes_disjoint_parents_and_a_shared_ancestor():
    frame = pd.DataFrame([
        _tx("a", 4, 5, [_coinbase()]),
        _tx("b", 4, 5, [_coinbase()]),
        _tx("mid", 4, 5, [_parent("a", 0), _parent("b", 0)]),
        _tx("tip", 4, 5, [_parent("mid", 0)]),
        _tx("top", 4, 5, [_coinbase()]),
        _tx("left", 4, 5, [_parent("top", 0)]),
        _tx("right", 4, 5, [_parent("top", 1)]),
        _tx("join", 4, 5, [_parent("left", 0), _parent("right", 0)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(40))
    assert valid_revenue(selected["validation"]) == 32
    assert selected["validation"]["total_size"] == 40
    assert set(selected["txids"]) == {"a", "b", "mid", "tip", "top", "left", "right", "join"}
    detail = _detail(selected)
    assert detail["disjoint_parent_packages"] == 1
    assert detail["aggregation_fallbacks"] == 1
    assert detail["closure_member_visits"] == 4


def test_long_chain_and_high_fanout_stay_on_the_single_parent_total():
    rows = [_tx("root", 1, 1, [_coinbase()])]
    for index in range(1, 30):
        rows.append(_tx(f"c{index:02d}", 1, 1, [_parent("root", index)]))
    rows.append(_tx("n0", 2, 1, [_coinbase()]))
    for index in range(1, 12):
        rows.append(_tx(f"n{index}", 2, 1, [_parent(f"n{index - 1}", 0)]))
    selected = select_dependency_fee_rate(pd.DataFrame(rows), _capacity(42))
    assert valid_revenue(selected["validation"]) == 30 + 2 * 12
    assert selected["validation"]["total_size"] == 42
    detail = _detail(selected)
    assert detail["aggregation_fallbacks"] == 0
    assert detail["closure_member_visits"] == 0
    assert detail["disjoint_parent_packages"] == 0


def test_repeated_identical_ancestor_sets_are_each_counted_once():
    frame = pd.DataFrame([
        _tx("a", 5, 10, [_coinbase()]),
        _tx("b", 5, 10, [_coinbase()]),
        _tx("left", 7, 10, [_parent("a", 0), _parent("b", 0)]),
        _tx("right", 7, 10, [_parent("a", 1), _parent("b", 1)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(40))
    assert set(selected["txids"]) == {"a", "b", "left", "right"}
    assert valid_revenue(selected["validation"]) == 24
    assert selected["validation"]["total_size"] == 40
    detail = _detail(selected)
    assert detail["disjoint_parent_packages"] == 2
    assert detail["aggregation_fallbacks"] == 0
    assert detail["closure_member_visits"] == 0


def test_equal_package_scores_keep_the_larger_transaction_id():
    frame = pd.DataFrame([
        _tx("a", 10, 10, [_coinbase()]),
        _tx("b", 10, 10, [_coinbase()]),
        _tx("m", 10, 10, [_parent("a", 0), _parent("b", 0)]),
        _tx("z", 10, 10, [_parent("a", 1), _parent("b", 1)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(30))
    assert selected["txids"] == ["a", "b", "z"]
    assert valid_revenue(selected["validation"]) == 30
    assert selected["validation"]["total_size"] == 30


def test_conflicts_duplicates_and_unreliable_fees_are_unchanged():
    frame = pd.DataFrame([
        _tx("rich", 50, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("poor", 40, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("parent", 5, 10, [_coinbase()]),
        _tx("repeat", 80, 10, [_parent("parent", 0), _parent("parent", 0)]),
        _tx("dup", 1, 10, [_coinbase()]),
        _tx("dup", 9, 10, [_parent("missing", 0)]),
        _tx("bad", 80, 10, ["not-an-input"]),
        _tx("zero", 0, 10, [_coinbase()]),
        _tx("absent", None, 10, [_coinbase()]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert selected["txids"] == ["parent", "rich"]
    assert valid_revenue(selected["validation"]) == 55
    assert selected["validation"]["status"] == "pass"
    reasons = {item["txid"]: item["reason"] for item in selected["decisions"]}
    assert reasons["poor"] == "conflict"
    assert reasons["repeat"] == "conflict"
    assert reasons["dup"] == "partial_dependencies"
    assert reasons["bad"] == "partial_dependencies"
    assert reasons["zero"] == "unreliable_fee"
    assert reasons["absent"] == "unreliable_fee"


def test_every_package_total_matches_the_explicit_closure_sum():
    frames = [
        pd.DataFrame([
            _tx("a", 10, 10, [_coinbase()]),
            _tx("b", 10, 10, [_coinbase()]),
            _tx("child", 10, 10, [_parent("a", 0), _parent("b", 0)]),
        ]),
        pd.DataFrame([
            _tx("top", 10, 10, [_coinbase()]),
            _tx("left", 10, 10, [_parent("top", 0)]),
            _tx("right", 10, 10, [_parent("top", 1)]),
            _tx("join", 11, 10, [_parent("left", 0), _parent("right", 0)]),
        ]),
        pd.DataFrame([
            _tx("a", 4, 5, [_coinbase()]),
            _tx("b", 4, 5, [_coinbase()]),
            _tx("mid", 4, 5, [_parent("a", 0), _parent("b", 0)]),
            _tx("tip", 4, 5, [_parent("mid", 0)]),
            _tx("top", 4, 5, [_coinbase()]),
            _tx("left", 4, 5, [_parent("top", 0)]),
            _tx("right", 4, 5, [_parent("top", 1)]),
            _tx("join", 4, 5, [_parent("left", 0), _parent("right", 0)]),
        ]),
        pd.DataFrame([
            _tx("a", 5, 10, [_coinbase()]),
            _tx("b", 5, 10, [_coinbase()]),
            _tx("left", 7, 10, [_parent("a", 0), _parent("b", 0)]),
            _tx("right", 7, 10, [_parent("a", 1), _parent("b", 1)]),
        ]),
    ]
    chain = [_tx("root", 1, 1, [_coinbase()])]
    for index in range(1, 30):
        chain.append(_tx(f"c{index:02d}", 1, 1, [_parent("root", index)]))
    chain.append(_tx("n0", 2, 1, [_coinbase()]))
    for index in range(1, 12):
        chain.append(_tx(f"n{index}", 2, 1, [_parent(f"n{index - 1}", 0)]))
    frames.append(pd.DataFrame(chain))
    for frame in frames:
        _assert_matches_explicit_closure(frame, 1000)


def test_fractional_fee_keeps_the_explicit_closure_sum():
    frame = pd.DataFrame([
        _tx("a", 1.5, 10, [_coinbase()]),
        _tx("b", 1.5, 10, [_parent("a", 0)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert selected["txids"] == ["a", "b"]
    assert valid_revenue(selected["validation"]) == 3
    assert _detail(selected)["aggregation"] == "explicit-closure"


def test_package_one_vbyte_over_capacity_keeps_the_fitting_ancestor():
    frame = pd.DataFrame([
        _tx("a", 5, 10, [_coinbase()]),
        _tx("b", 9, 10, [_parent("a", 0)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(19))
    assert selected["txids"] == ["a"]
    assert valid_revenue(selected["validation"]) == 5
    assert selected["validation"]["total_size"] == 10
    assert selected["validation"]["status"] == "pass"
    assert selected["validation"]["within_capacity"] is True
    reasons = {item["txid"]: item["reason"] for item in selected["decisions"]}
    assert reasons["b"] == "capacity"
