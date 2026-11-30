"""Ground truth for the synthetic mempool and a small exact-fee check."""

from __future__ import annotations

import pandas as pd

from data_contract import dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from synthetic_mempool import (
    best_fee_by_enumeration,
    generate_synthetic_mempool,
    graph_disagreements,
)


def test_same_seed_reproduces_edges_and_conflicts():
    first, truth_a = generate_synthetic_mempool(30, 7, max_depth=4, fanout=2, independent_fraction=0.3, conflict_rate=0.4)
    second, truth_b = generate_synthetic_mempool(30, 7, max_depth=4, fanout=2, independent_fraction=0.3, conflict_rate=0.4)
    assert first["txid"].tolist() == second["txid"].tolist()
    assert truth_a["edges"] == truth_b["edges"]
    assert truth_a["conflicts"] == truth_b["conflicts"]
    assert all(str(txid).startswith("synthetic-") for txid in truth_a["txids"])


def test_graph_matches_generator_ground_truth():
    frame, truth = generate_synthetic_mempool(
        40,
        11,
        max_depth=3,
        fanout=3,
        independent_fraction=0.4,
        conflict_rate=0.25,
    )
    graph = build_dependency_graph(frame)
    assert graph_disagreements(graph, truth) == []
    coverage = dependency_data_coverage(frame, graph)
    assert coverage["transactions_with_complete_inputs"] == 40
    assert coverage["transactions_with_partial_inputs"] == 0
    assert coverage["unresolved_references"] == 0
    assert graph["issues"] == [] or all(issue["type"] != "cycle" for issue in graph["issues"])


def test_child_spends_a_real_parent_output_and_conflicts_share_it():
    frame, truth = generate_synthetic_mempool(25, 3, max_depth=2, fanout=2, independent_fraction=0.2, conflict_rate=0.5)
    by_id = {row["txid"]: row for row in frame.to_dict(orient="records")}
    for edge in truth["edges"]:
        parent = by_id[edge["parent_txid"]]
        assert edge["vout"] < 2
        assert edge["child_txid"] != edge["parent_txid"]
    assert truth["conflicts"]
    for group in truth["conflicts"]:
        assert len(group["txids"]) >= 2
        for txid in group["txids"]:
            refs = by_id[txid]["input_refs"]
            assert {"kind": "parent", "txid": group["prev_txid"], "vout": group["vout"], "confirmed": False} in refs


def test_fee_rate_heuristic_does_not_exceed_exact_enumeration():
    frame = pd.DataFrame([
        {
            "txid": "synthetic-1-000000",
            "fee": 10,
            "fee_rate": 0.2,
            "size": 50,
            "vsize_vb": 50.0,
            "vsize_reliable": True,
            "weight": 200,
            "input_refs": [{"kind": "coinbase"}],
            "data_source": "synthetic",
        },
        {
            "txid": "synthetic-1-000001",
            "fee": 100,
            "fee_rate": 2.0,
            "size": 50,
            "vsize_vb": 50.0,
            "vsize_reliable": True,
            "weight": 200,
            "input_refs": [{"kind": "parent", "txid": "synthetic-1-000000", "vout": 0, "confirmed": False}],
            "data_source": "synthetic",
        },
        {
            "txid": "synthetic-1-000002",
            "fee": 60,
            "fee_rate": 1.2,
            "size": 50,
            "vsize_vb": 50.0,
            "vsize_reliable": True,
            "weight": 200,
            "input_refs": [{"kind": "coinbase"}],
            "data_source": "synthetic",
        },
    ])
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 100}
    selected = select_dependency_fee_rate(frame, capacity, graph=build_dependency_graph(frame))
    exact = best_fee_by_enumeration(frame, 100)
    assert exact["optimal_fee_satoshis"] == 110
    assert selected["validation"]["status"] == "pass"
    assert selected["total_fee_satoshis"] <= exact["optimal_fee_satoshis"]
    assert selected["optimal"] is False


def test_synthetic_endpoint_is_labeled_and_rejects_an_unbounded_request():
    from fastapi.testclient import TestClient

    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._frozen = None
    api_server._blocks.clear()
    with TestClient(api_server.app) as client:
        rejected = client.post("/api/snapshots/synthetic", json={"n": 5000})
        assert rejected.status_code == 422
        created = client.post(
            "/api/snapshots/synthetic",
            json={"n": 12, "seed": 5, "capacity_vb": 5000, "conflict_rate": 0.2, "max_depth": 3, "fanout": 2},
        )
        assert created.status_code == 200
        body = created.json()
        assert body["data_source"] == "synthetic"
        assert "not Bitcoin" in body["synthetic_note"]
        assert body["synthetic"]["seed"] == 5
        assert body["synthetic"]["transaction_count"] == 12
        blocked = client.post("/api/snapshots/synthetic", json={"n": 4, "seed": 2})
        assert blocked.status_code == 409
        graph = client.get(f"/api/snapshots/{body['snapshot_id']}/graph")
        assert graph.status_code == 200
        assert graph.json()["data_source"] == "synthetic"
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._frozen = None
    api_server._blocks.clear()
