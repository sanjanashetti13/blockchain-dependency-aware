"""The controlled benchmark is synthetic, deterministic, and kept apart from historical results."""

from fastapi.testclient import TestClient
import pandas as pd

from block_builder import build_miner_block
from candidate_validation import validate_candidate
from comparison_cycle import resolve_capacity
from controlled_benchmark import CAPACITY_VB, SEED, generate_controlled_benchmark
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from synthetic_mempool import graph_disagreements


def test_the_benchmark_is_deterministic_and_internally_consistent():
    first, first_truth = generate_controlled_benchmark()
    second, second_truth = generate_controlled_benchmark(SEED)
    assert first_truth["fingerprint"] == second_truth["fingerprint"]
    assert first_truth["real_bitcoin_snapshot"] is False
    assert "not a Bitcoin network snapshot" in first_truth["note"]
    assert first["txid"].tolist() == second["txid"].tolist()
    assert first["fee"].tolist() == second["fee"].tolist()
    assert len(set(first["txid"])) == len(first)
    for row in first.to_dict(orient="records"):
        assert row["fee"] > 0
        assert abs(row["fee_rate"] - (row["fee"] / row["vsize_vb"])) < 1e-9
        assert row["weight"] == row["vsize"] * 4
    graph = build_dependency_graph(first)
    assert graph_disagreements(graph, first_truth) == []
    by_id = {node["txid"]: node for node in graph["nodes"]}
    patterns = first_truth["patterns"]
    child = by_id[patterns["high_fee_child"]]
    assert patterns["low_fee_parent"] in child["ancestor_txids"]
    chain = patterns["chain"]
    assert set(by_id[chain[2]]["ancestor_txids"]) == set(chain[:2])
    fees = dict(zip(first["txid"], first["fee"]))
    sizes = dict(zip(first["txid"], first["vsize_vb"]))
    assert fees[patterns["low_fee_parent"]] / sizes[patterns["low_fee_parent"]] < fees[patterns["high_fee_child"]] / sizes[patterns["high_fee_child"]]
    assert len(first_truth["conflicts"]) == 1
    assert set(first_truth["conflicts"][0]["txids"]) == set(patterns["conflict_txids"])


def test_dependency_handling_changes_the_candidate_and_the_ai_block_is_not_assumed_to_win():
    frame, _truth = generate_controlled_benchmark()
    resolved, capacity = resolve_capacity(frame, CAPACITY_VB)
    graph = build_dependency_graph(resolved)
    miner = build_miner_block(resolved, size_col=capacity["column"], block_size_limit=capacity["limit"])
    miner_ids = [str(value) for value in miner["txid"].tolist()]
    miner_check = validate_candidate(resolved, miner_ids, capacity, graph)
    ancestor = select_dependency_fee_rate(resolved, capacity, graph=graph, trace_memory=False)
    assert miner_check["status"] == "fail"
    assert len(miner_check["conflicts"]) >= 1
    assert miner_check["total_fee_satoshis"] != ancestor["total_fee_satoshis"]
    assert ancestor["status"] == "success"
    assert ancestor["validation"]["status"] == "pass"
    assert ancestor["validation"]["conflicts"] == []
    assert set(miner_ids) != set(ancestor["txids"])
    conflict_ids = set(_truth["patterns"]["conflict_txids"])
    assert conflict_ids <= set(miner_ids)
    assert not conflict_ids <= set(ancestor["txids"])

    from block_builder import build_dependency_aware_ai_block
    from model_registry import describe_models, load_active_models

    _regressor, ranker, calibrator, features = load_active_models()
    ai = build_dependency_aware_ai_block(
        resolved,
        ranker,
        features,
        capacity,
        calibrator=calibrator,
        model=describe_models(),
        graph=graph,
        trace_memory=False,
    )
    assert ai["status"] == "success"
    assert ai["validation"]["status"] == "pass"
    assert ai.get("total_fee_satoshis") is not None


def test_switching_datasets_does_not_mix_cached_results():
    from api_server import _snapshots, app
    import api_server

    historical_id = "historical-kept"
    frame = pd.DataFrame([{
        "txid": "hist",
        "fee": 5.0,
        "fee_rate": 0.5,
        "size": 10.0,
        "vsize_vb": 10.0,
        "vsize_reliable": True,
        "input_refs": [{"kind": "coinbase"}],
    }])
    previous_snapshots = dict(_snapshots)
    previous_active = api_server._active_snapshot_id
    _snapshots.clear()
    _snapshots[historical_id] = {
        "snapshot_id": historical_id,
        "captured_at": "2020-01-01T00:00:00+00:00",
        "frame": frame,
        "capacity": {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000, "note": ""},
        "data_source": "historical_dataset",
        "dataset_summary": {
            "dataset_id": "historical-bitcoin-log-2021",
            "display_name": "Historical Bitcoin Transaction Log (2021)",
            "fingerprint": "historical-fingerprint",
            "dataset_name": "Bitcoin Memory Pool Transaction Dataset",
        },
        "builds": {
            "miner": {
                "payload": {
                    "status": "success",
                    "snapshot_id": historical_id,
                    "dataset_id": "historical-bitcoin-log-2021",
                    "dataset_fingerprint": "historical-fingerprint",
                    "total_fee_satoshis": 5,
                    "valid_fee_satoshis": 5,
                },
                "df": frame.iloc[0:0],
            }
        },
    }
    api_server._active_snapshot_id = historical_id
    try:
        with TestClient(app) as client:
            catalog = client.get("/api/datasets")
            assert catalog.status_code == 200
            names = [item["display_name"] for item in catalog.json()["datasets"]]
            assert names == [
                "Historical Bitcoin Transaction Log (2021)",
                "Sipa mempool cluster dump (2026-02-15)",
            ]
            assert catalog.json()["datasets"][1]["source_url"] == "https://bitcoin.sipa.be/mempool_dumps/recent/20260215_60s.dat.xz"

            def fake_dump(_path):
                return ([{
                    "txid": "sipa-child",
                    "fee": 20,
                    "fee_rate": 0.2,
                    "size": 100,
                    "vsize_vb": 100.0,
                    "vsize_reliable": True,
                    "weight": 400,
                    "found_at": "2026-02-15T00:00:07+00:00",
                    "input_refs": [{"kind": "coinbase"}],
                }], {
                    "snapshot_time_utc": "2026-02-15T00:00:07.406343+00:00",
                    "parsed_transactions": 15420,
                    "rows_for_selection": 1,
                    "parent_edges_in_dump": 13781,
                    "conflicts_in_dump": None,
                    "clusters": 1641,
                    "sha256": "6df4554ce0c221e7df1c42c7f0855fa1451085596cb551f00019f857dd8748fd",
                    "txid_note": "Row identifiers are assigned by this parser.",
                    "conflict_note": "The DepGraph dump has no conflict or outpoint list.",
                    "size_note": "Dump sizes are weight units.",
                    "dropped": {},
                })

            monkeypatch = __import__("api_server")
            original = monkeypatch.load_first_snapshot
            monkeypatch.load_first_snapshot = fake_dump
            try:
                created = client.post("/api/snapshots/sipa")
            finally:
                monkeypatch.load_first_snapshot = original
            assert created.status_code == 200
            body = created.json()
            assert body["data_source"] == "sipa_mempool_dump"
            assert body["dataset"]["display_name"] == "Sipa mempool cluster dump (2026-02-15)"
            assert body["dataset"]["conflicts_in_dump"] is None
            assert body["dataset"]["parsed_transactions"] == 15420
            assert body["dataset"]["edge_count"] == 13781
            assert body["dataset"]["fingerprint"] != "historical-fingerprint"
            assert "miner" not in body["builds"]
            assert historical_id in _snapshots
            assert _snapshots[historical_id]["builds"]["miner"]["payload"]["valid_fee_satoshis"] == 5

            record = _snapshots[body["snapshot_id"]]
            record["builds"]["miner"] = {
                "payload": {
                    "status": "success",
                    "snapshot_id": body["snapshot_id"],
                    "dataset_id": body["dataset"]["dataset_id"],
                    "dataset_fingerprint": "wrong-fingerprint",
                    "valid_fee_satoshis": 999999,
                },
                "df": frame.iloc[0:0],
            }
            hidden = client.get(f"/api/snapshots/{body['snapshot_id']}")
            assert hidden.status_code == 200
            assert "miner" not in hidden.json()["builds"]

            restored = client.post(f"/api/snapshots/{historical_id}/activate")
            assert restored.status_code == 200
            restored_body = restored.json()
            assert restored_body["data_source"] == "historical_dataset"
            assert restored_body["dataset"]["display_name"] == "Historical Bitcoin Transaction Log (2021)"
            assert restored_body["builds"]["miner"]["valid_fee_satoshis"] == 5
            assert "999999" not in str(restored_body["builds"])
    finally:
        _snapshots.clear()
        _snapshots.update(previous_snapshots)
        api_server._active_snapshot_id = previous_active
