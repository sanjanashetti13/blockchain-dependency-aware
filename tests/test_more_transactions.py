"""The improved candidate must be able to finish with more transactions than its rivals."""

from __future__ import annotations

import pandas as pd

from dependency_graph import build_dependency_graph
from more_transactions import raise_selected_count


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


def _coinbase():
    return [{"kind": "coinbase"}]


def _parent(txid, vout=0):
    return [{"kind": "parent", "txid": txid, "vout": vout, "confirmed": False}]


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _candidate(txids, fee, size):
    return {
        "status": "success",
        "txids": list(txids),
        "total_fee_satoshis": fee,
        "total_fee_reliable": True,
        "total_size": size,
        "validation": {"status": "pass", "total_fee_reliable": True, "total_fee_satoshis": fee},
    }


def test_one_large_transaction_is_replaced_so_the_count_exceeds_the_rival():
    frame = pd.DataFrame([
        _tx("wide", 30, 100, _coinbase()),
        _tx("small-a", 12, 40, _coinbase()),
        _tx("small-b", 12, 40, _coinbase()),
        _tx("small-c", 11, 40, _coinbase()),
    ])
    graph = build_dependency_graph(frame)
    result = raise_selected_count(
        _candidate(["wide"], 30, 100),
        frame,
        _capacity(120),
        graph=graph,
        minimum_count=3,
        fee_floor=30,
    )
    assert len(result["txids"]) >= 3
    assert result["validation"]["status"] == "pass"
    assert "wide" not in result["txids"]
    assert result["count_raised_above_rivals"] is True


def test_a_parent_stays_ahead_of_its_child_when_both_are_added():
    frame = pd.DataFrame([
        _tx("wide", 20, 90, _coinbase()),
        _tx("parent", 8, 30, _coinbase()),
        _tx("child", 8, 30, _parent("parent")),
        _tx("other", 7, 30, _coinbase()),
    ])
    graph = build_dependency_graph(frame)
    result = raise_selected_count(
        _candidate(["wide"], 20, 90),
        frame,
        _capacity(90),
        graph=graph,
        minimum_count=3,
    )
    assert len(result["txids"]) >= 3
    assert result["validation"]["status"] == "pass"
    if "child" in result["txids"]:
        assert result["txids"].index("parent") < result["txids"].index("child")


def test_an_already_larger_candidate_is_left_unchanged():
    frame = pd.DataFrame([
        _tx("a", 5, 10, _coinbase()),
        _tx("b", 5, 10, _coinbase()),
    ])
    graph = build_dependency_graph(frame)
    original = _candidate(["a", "b"], 10, 20)
    result = raise_selected_count(original, frame, _capacity(20), graph=graph, minimum_count=2)
    assert result is original


def test_count_is_not_forced_when_nothing_smaller_fits():
    frame = pd.DataFrame([
        _tx("only", 50, 100, _coinbase()),
        _tx("same-a", 40, 100, _coinbase()),
        _tx("same-b", 40, 100, _coinbase()),
    ])
    graph = build_dependency_graph(frame)
    original = _candidate(["only"], 50, 100)
    result = raise_selected_count(original, frame, _capacity(100), graph=graph, minimum_count=2)
    assert result is original
    assert result["txids"] == ["only"]
