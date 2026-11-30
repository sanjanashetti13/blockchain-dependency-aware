"""Equivalence checks for the graph and ancestor-package speedups."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from strategy_comparison import valid_revenue

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "experiment_outputs" / "ancestor_graph_selection" / "reference_selections.json"


def _tx(txid, fee, size, refs, reliable=True):
    row = {
        "txid": txid,
        "fee_rate": None if fee is None or not size else fee / size,
        "size": size,
        "vsize": size,
        "vsize_vb": None if size is None else float(size),
        "vsize_reliable": reliable and size is not None,
        "weight": None if size is None else size * 4,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }
    if fee is not None:
        row["fee"] = fee
    return row


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _parent(txid, vout, confirmed=False):
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": confirmed}


def _coinbase():
    return {"kind": "coinbase"}


def _reasons(result):
    return {item["txid"]: item["reason"] for item in result["decisions"]}


def test_chain_and_shared_ancestor_package_includes_every_parent():
    frame = pd.DataFrame([
        _tx("grand", 1, 10, [_coinbase()]),
        _tx("parent", 2, 10, [_parent("grand", 0)]),
        _tx("left", 30, 10, [_parent("parent", 0)]),
        _tx("right", 4, 10, [_parent("parent", 1)]),
    ])
    graph = build_dependency_graph(frame)
    nodes = {node["txid"]: node for node in graph["nodes"]}
    assert nodes["left"]["ancestor_txids"] == ["grand", "parent"]
    assert nodes["right"]["ancestor_txids"] == ["grand", "parent"]
    assert nodes["parent"]["child_txids"] == ["left", "right"]
    selected = select_dependency_fee_rate(frame, _capacity(30))
    assert selected["txids"] == ["grand", "parent", "left"]
    assert selected["validation"]["status"] == "pass"
    assert selected["validation"]["total_size"] == 30
    assert valid_revenue(selected["validation"]) == 33


def test_conflict_and_repeated_outpoint_reasons_stay_conflict():
    frame = pd.DataFrame([
        _tx("rich", 50, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("poor", 40, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("parent", 5, 10, [_coinbase()]),
        _tx("repeat", 80, 10, [_parent("parent", 0), _parent("parent", 0)]),
    ])
    graph = build_dependency_graph(frame)
    assert graph["conflicts"] == [{"prev_txid": "outside", "vout": 1, "txids": ["poor", "rich"]}]
    assert any(issue["type"] == "repeated_outpoint" for issue in graph["issues"])
    selected = select_dependency_fee_rate(frame, _capacity(40))
    assert selected["txids"] == ["parent", "rich"]
    assert valid_revenue(selected["validation"]) == 55
    reasons = _reasons(selected)
    assert reasons["poor"] == "conflict"
    assert reasons["repeat"] == "conflict"


def test_duplicate_txid_keeps_the_last_row_and_unresolved_parent_stays_out():
    frame = pd.DataFrame([
        _tx("dup", 1, 10, [_coinbase()]),
        _tx("dup", 25, 10, [_coinbase()]),
        _tx("open", 100, 10, [_parent("missing", 0)]),
        _tx("solo", 3, 10, [_coinbase()]),
    ])
    graph = build_dependency_graph(frame)
    assert any(issue["type"] == "duplicate_txid" and issue["txid"] == "dup" for issue in graph["issues"])
    assert graph["coverage"]["dependency_edges"] == 0
    assert graph["coverage"]["unresolved_references"] == 1
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert selected["txids"] == ["dup", "solo"]
    assert valid_revenue(selected["validation"]) == 28
    assert _reasons(selected)["open"] == "partial_dependencies"


def test_exact_capacity_fills_and_over_capacity_is_rejected_for_capacity():
    frame = pd.DataFrame([
        _tx("fit", 9, 10, [_coinbase()]),
        _tx("also", 8, 10, [_coinbase()]),
        _tx("wide", 100, 11, [_coinbase()]),
    ])
    exact = select_dependency_fee_rate(frame, _capacity(10))
    assert exact["txids"] == ["fit"]
    assert exact["validation"]["total_size"] == 10
    assert exact["validation"]["within_capacity"] is True
    assert valid_revenue(exact["validation"]) == 9
    reasons = _reasons(exact)
    assert reasons["also"] == "capacity"
    assert reasons["wide"] == "capacity"


def test_equal_fees_zero_fee_and_missing_fee():
    frame = pd.DataFrame([
        _tx("m", 20, 10, [_coinbase()]),
        _tx("z", 20, 10, [_coinbase()]),
        _tx("zero", 0, 10, [_coinbase()]),
        _tx("missing", None, 10, [_coinbase()]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(10))
    assert selected["txids"] == ["z"]
    assert valid_revenue(selected["validation"]) == 20
    reasons = _reasons(selected)
    assert reasons["m"] == "capacity"
    assert reasons["zero"] == "unreliable_fee"
    assert reasons["missing"] == "unreliable_fee"


def test_empty_disconnected_and_malformed_graphs():
    empty = build_dependency_graph(pd.DataFrame(columns=["txid", "input_refs"]))
    assert empty["nodes"] == []
    assert empty["edges"] == []
    disconnected = pd.DataFrame([
        _tx("a", 4, 5, [_coinbase()]),
        _tx("b", 6, 5, [_coinbase()]),
    ])
    graph = build_dependency_graph(disconnected)
    assert graph["edges"] == []
    assert graph["conflicts"] == []
    selected = select_dependency_fee_rate(disconnected, _capacity(10))
    assert selected["txids"] == ["a", "b"]
    assert valid_revenue(selected["validation"]) == 10
    malformed = pd.DataFrame([
        _tx("bad", 50, 5, ["not-an-input"]),
        _tx("good", 7, 5, [_coinbase()]),
    ])
    bad_graph = build_dependency_graph(malformed)
    assert any(issue["type"] == "malformed_input" for issue in bad_graph["issues"])
    kept = select_dependency_fee_rate(malformed, _capacity(10))
    assert kept["txids"] == ["good"]
    assert _reasons(kept)["bad"] == "partial_dependencies"
    assert valid_revenue(kept["validation"]) == 7


def test_held_out_selections_match_the_saved_reference():
    from experiments.ml_local_search.run import training_instances

    reference = {row["instance_id"]: row for row in json.loads(REFERENCE.read_text(encoding="utf-8"))}
    for item in training_instances():
        if item["split"] != "test":
            continue
        expected = reference[item["instance_id"]]
        result = select_dependency_fee_rate(
            item["frame"],
            {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]},
            trace_memory=False,
        )
        digest = hashlib.sha256("\n".join(result["txids"]).encode()).hexdigest()
        assert digest == expected["txid_sha256"]
        assert valid_revenue(result["validation"]) == expected["fee"]
        assert result["validation"]["status"] == expected["status"]
        assert result["validation"]["total_size"] == expected["size"]
        assert len(result["txids"]) == expected["count"]
