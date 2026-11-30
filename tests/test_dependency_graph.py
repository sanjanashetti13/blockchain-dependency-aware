"""Dependency graph built only from frozen input_refs."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from block_builder import build_ai_block, build_miner_block
from config import MODEL_FEATURES
from dependency_graph import build_dependency_graph
from optimizer import optimize_miner_with_ranker


def _tx(txid: str, refs) -> dict:
    return {
        "txid": txid,
        "fee": 100.0,
        "fee_rate": 2.0,
        "size": 100.0,
        "weight": 400.0,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid: str, vout: int, confirmed: bool = False) -> dict:
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": confirmed}


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _node(graph: dict, txid: str) -> dict:
    return next(node for node in graph["nodes"] if node["txid"] == txid)


class _Ranker:
    def predict(self, frame):
        return np.arange(len(frame), dtype=float)


def test_parent_child_chain_and_ancestors():
    frame = _frame([
        _tx("child", [_parent("parent", 0)]),
        _tx("grand", [{"kind": "coinbase"}]),
        _tx("parent", [_parent("grand", 0)]),
    ])
    graph = build_dependency_graph(frame)
    assert [(edge["parent_txid"], edge["child_txid"]) for edge in graph["edges"]] == [
        ("grand", "parent"),
        ("parent", "child"),
    ]
    assert _node(graph, "child")["ancestor_txids"] == ["grand", "parent"]
    assert _node(graph, "parent")["direct_parent_txids"] == ["grand"]
    assert _node(graph, "grand")["input_status"] == "coinbase"
    assert _node(graph, "grand")["ancestor_txids"] == []
    assert graph["coverage"]["dependency_edges"] == 2
    assert graph["coverage"]["conflict_groups"] == 0
    assert graph["issues"] == []


def test_a_child_can_have_two_parents():
    frame = _frame([
        _tx("left", [{"kind": "coinbase"}]),
        _tx("right", [{"kind": "coinbase"}]),
        _tx("child", [_parent("left", 0), _parent("right", 1)]),
    ])
    graph = build_dependency_graph(frame)
    assert _node(graph, "child")["direct_parent_txids"] == ["left", "right"]
    assert _node(graph, "child")["ancestor_txids"] == ["left", "right"]
    assert graph["coverage"]["dependency_edges"] == 2
    assert graph["conflicts"] == []


def test_a_missing_parent_stays_unresolved():
    frame = _frame([_tx("child", [_parent("absent", 0, confirmed=False)])])
    graph = build_dependency_graph(frame)
    assert graph["edges"] == []
    assert _node(graph, "child")["input_status"] == "unresolved"
    assert _node(graph, "child")["parents"] == [{"txid": "absent", "role": "unresolved"}]
    assert graph["coverage"]["unresolved_references"] == 1
    assert graph["classification"]["parents_confirmed_by_source"] == 0
    assert all(issue["type"] != "cycle" for issue in graph["issues"])


def test_missing_input_data_is_unavailable_not_parentless():
    frame = _frame([
        _tx("known", [{"kind": "coinbase"}]),
        {"txid": "plain", "fee_rate": 1.0, "size": 50},
    ])
    graph = build_dependency_graph(frame)
    assert _node(graph, "plain")["input_status"] == "unavailable"
    assert _node(graph, "plain")["parents"] == []
    assert _node(graph, "plain")["direct_parent_txids"] == []
    assert graph["coverage"]["transactions_with_incomplete_or_unavailable_inputs"] >= 1
    assert "plain" not in {edge["child_txid"] for edge in graph["edges"]}


def test_coinbase_inputs_are_explicit():
    graph = build_dependency_graph(_frame([_tx("coin", [{"kind": "coinbase"}])]))
    assert _node(graph, "coin")["input_status"] == "coinbase"
    assert _node(graph, "coin")["parents"] == [{"role": "coinbase"}]
    assert graph["edges"] == []
    assert graph["coverage"]["unresolved_references"] == 0
    assert graph["classification"]["parents_confirmed_by_source"] == 0


def test_same_outpoint_is_a_conflict_and_different_outputs_are_not():
    same = build_dependency_graph(_frame([
        _tx("first", [_parent("outside", 0)]),
        _tx("second", [_parent("outside", 0)]),
    ]))
    assert same["conflicts"] == [{"prev_txid": "outside", "vout": 0, "txids": ["first", "second"]}]
    assert same["edges"] == []

    different = build_dependency_graph(_frame([
        _tx("parent", [{"kind": "coinbase"}]),
        _tx("spend0", [_parent("parent", 0)]),
        _tx("spend1", [_parent("parent", 1)]),
    ]))
    assert different["conflicts"] == []
    assert len(different["edges"]) == 2


def test_malformed_references_and_cycles_are_reported():
    malformed = build_dependency_graph(_frame([
        _tx("bad", ["not-an-object", {"kind": "parent"}, {"kind": "parent", "txid": "p", "vout": "no"}]),
    ]))
    details = [issue["detail"] for issue in malformed["issues"] if issue["type"] == "malformed_input"]
    assert any("not an object" in detail.lower() for detail in details)
    assert any("no transaction id" in detail.lower() for detail in details)
    assert any("not an integer" in detail.lower() for detail in details)
    assert malformed["edges"] == []
    assert malformed["conflicts"] == []

    cycle = build_dependency_graph(_frame([
        _tx("a", [_parent("b", 0)]),
        _tx("b", [_parent("a", 1)]),
    ]))
    reported = [issue for issue in cycle["issues"] if issue["type"] == "cycle"]
    assert len(reported) == 1
    assert reported[0]["txids"] == ["a", "b"]
    assert _node(cycle, "a")["direct_parent_txids"] == ["b"]
    assert _node(cycle, "b")["direct_parent_txids"] == ["a"]


def test_graph_generation_is_stable_and_does_not_change_the_frame():
    rows = [
        _tx("child", [_parent("parent", 0)]),
        _tx("parent", [{"kind": "coinbase"}]),
    ]
    frame = _frame(rows)
    before = copy.deepcopy(frame.to_dict(orient="records"))
    first = build_dependency_graph(frame)
    second = build_dependency_graph(frame)
    shuffled = build_dependency_graph(frame.iloc[::-1].reset_index(drop=True))
    assert first == second == shuffled
    assert frame.to_dict(orient="records") == before
    assert "frozen snapshot" in first["scope"].lower()


def test_builders_still_select_from_the_same_frozen_set():
    frame = _frame([
        _tx("a", [{"kind": "coinbase"}]),
        _tx("b", [_parent("a", 0)]),
        _tx("c", [_parent("a", 1)]),
        {"txid": "d", "fee": 50.0, "fee_rate": 1.0, "size": 80.0, "weight": 320.0, "found_at": "2026-01-01T00:00:00+00:00"},
    ])
    frame.loc[frame["txid"] == "b", "fee_rate"] = 5.0
    frame.loc[frame["txid"] == "c", "fee_rate"] = 4.0
    before = copy.deepcopy(frame.to_dict(orient="records"))
    graph = build_dependency_graph(frame)
    assert frame.to_dict(orient="records") == before
    assert _node(graph, "b")["direct_parent_txids"] == ["a"]
    assert _node(graph, "d")["input_status"] == "unavailable"

    limit = 1_000_000
    miner = build_miner_block(frame, size_col="size", block_size_limit=limit)
    again = build_miner_block(frame, size_col="size", block_size_limit=limit)
    assert list(miner["txid"]) == list(again["txid"])
    assert set(miner["txid"]) <= set(frame["txid"])

    ai = build_ai_block(frame, _Ranker(), MODEL_FEATURES, size_col="size", block_size_limit=limit)
    ai_again = build_ai_block(frame, _Ranker(), MODEL_FEATURES, size_col="size", block_size_limit=limit)
    assert list(ai["txid"]) == list(ai_again["txid"])
    assert set(ai.attrs["scored_pool"]["txid"]) == set(frame["txid"])

    featured = ai.attrs["scored_pool"].copy()
    miner = miner.copy()
    miner["rank_score"] = 0.4
    miner["fee_per_weight"] = 0.01
    miner["predicted_waittime"] = 5.0
    if "rank_score" not in featured.columns:
        featured["rank_score"] = 0.4
    featured["predicted_waittime"] = 5.0
    optimized = optimize_miner_with_ranker(
        miner,
        featured,
        _Ranker(),
        MODEL_FEATURES,
        block_size_limit=limit,
        size_col="size",
        removal_rate=0.1,
        reuse_existing_scores=True,
    )
    assert set(optimized["txid"]) <= set(frame["txid"])
    assert not optimized.empty


def test_snapshot_graph_endpoint_is_separate_from_block_results():
    from api_server import app
    import api_server
    from live_hub import get_hub
    from live_mempool import normalize_live_transactions

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    state = get_hub().state
    with state._lock:
        state._transactions.clear()
    state.upsert_batch(normalize_live_transactions([
        _tx("parent", [{"kind": "coinbase"}]),
        _tx("child", [_parent("parent", 0)]),
    ]))
    with TestClient(app) as client:
        frozen = client.post("/api/freeze")
        assert frozen.status_code == 200
        body = frozen.json()
        assert "edges" not in body
        assert "conflicts" not in body
        snapshot_id = body["snapshot_id"]
        graph = client.get(f"/api/snapshots/{snapshot_id}/graph")
        missing = client.get("/api/snapshots/missing-snapshot/graph")
    assert graph.status_code == 200
    payload = graph.json()
    assert payload["snapshot_id"] == snapshot_id
    assert payload["edges"] == [{"parent_txid": "parent", "child_txid": "child", "vout": 0}]
    assert payload["conflicts"] == []
    stored = api_server._snapshots[snapshot_id]["frame"]
    assert list(stored["txid"])
    assert "input_refs" in stored.columns
    assert missing.status_code == 404
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    with state._lock:
        state._transactions.clear()
