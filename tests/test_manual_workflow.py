"""Manual freeze, then one builder per click. No background scoring."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from live_hub import get_hub


@pytest.fixture(scope="module")
def client():
    from api_server import app

    with TestClient(app) as test_client:
        yield test_client


def _clear_pool() -> None:
    state = get_hub().state
    with state._lock:
        state._transactions.clear()


def _reset_snapshots() -> None:
    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._frozen = None
    api_server._frozen_at = None
    api_server._blocks.clear()
    _clear_pool()


def _seed(n: int = 4) -> None:
    _clear_pool()
    rows = []
    for i in range(n):
        rows.append(
            {
                "txid": f"manual{i}",
                "fee": 150.0 + i,
                "fee_rate": 15.0 - i,
                "size": 250.0,
                "weight": 1000.0,
                "found_at": f"2026-01-01T00:00:0{i}+00:00",
                "vsize_vb": 250.0,
                "vsize_reliable": True,
                "fee_rate_basis": "sat_per_vb",
                "input_refs": [{"kind": "coinbase"}],
            }
        )
    get_hub().state.upsert_batch(pd.DataFrame(rows))


@pytest.fixture(autouse=True)
def _clean():
    _reset_snapshots()
    yield
    _reset_snapshots()


def _forbid_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    import api_server

    def _boom(*_args, **_kwargs):
        raise AssertionError("inference or feature preparation ran before a builder was requested")

    monkeypatch.setattr(api_server, "apply_live_inference", _boom)
    monkeypatch.setattr(api_server, "apply_live_inference_incremental", _boom)
    monkeypatch.setattr(api_server, "generate_live_features", _boom)
    monkeypatch.setattr(api_server, "snapshot_features", _boom)
    monkeypatch.setattr(api_server, "_score_pool", _boom)


def test_freeze_does_not_run_a_builder_or_inference(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import api_server

    _forbid_inference(monkeypatch)
    calls: list[str] = []
    monkeypatch.setattr(api_server, "build_miner_block", lambda *a, **k: calls.append("miner"))
    monkeypatch.setattr(api_server, "build_ai_block", lambda *a, **k: calls.append("ai"))
    monkeypatch.setattr(api_server, "optimize_miner_with_ranker", lambda *a, **k: calls.append("opt"))
    _seed()
    frozen = client.post("/api/freeze")
    assert frozen.status_code == 200
    body = frozen.json()
    assert body["count"] == 4
    assert body["snapshot_id"]
    assert body["frozen_at"]
    assert body["active"] is True
    assert calls == []


def test_frozen_rows_stay_put_when_the_live_pool_changes(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import api_server

    seen: list[tuple] = []

    def _miner(df, fee_col="fee_rate", size_col="size", block_size_limit=1_000_000):
        seen.append((tuple(df["txid"].astype(str)), int(block_size_limit), size_col))
        return df.head(1).copy()

    monkeypatch.setattr(api_server, "build_miner_block", _miner)
    _seed()
    frozen = client.post("/api/freeze")
    assert frozen.status_code == 200
    original = tuple(row["txid"] for row in frozen.json()["transactions"])
    assert len(original) == 4
    get_hub().state.upsert_batch(
        pd.DataFrame(
            [
                {
                    "txid": "arrived-later",
                    "fee": 10.0,
                    "fee_rate": 1.0,
                    "size": 100.0,
                    "weight": 400.0,
                    "found_at": "2026-02-01T00:00:00+00:00",
                    "vsize_vb": 100.0,
                    "vsize_reliable": True,
                    "fee_rate_basis": "sat_per_vb",
                }
            ]
        )
    )
    still = client.get("/api/frozen")
    assert still.status_code == 200
    assert tuple(row["txid"] for row in still.json()["transactions"]) == original
    assert still.json()["count"] == 4
    assert get_hub().pool_count() > 4
    built = client.post("/api/blocks/miner", json={"block_size_bytes": 1000})
    assert built.status_code == 200
    assert set(seen[0][0]) == set(original)
    assert "arrived-later" not in seen[0][0]


def test_each_button_uses_the_same_snapshot_and_does_not_run_the_others(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    import api_server

    seen: list[tuple] = []

    def _miner(df, fee_col="fee_rate", size_col="size", block_size_limit=1_000_000):
        seen.append(("miner", tuple(df["txid"].astype(str)), int(block_size_limit), size_col))
        return df.head(1).copy()

    def _ai(df, ranker, features, size_col="size", block_size_limit=1_000_000, **_kwargs):
        seen.append(("ai", tuple(df["txid"].astype(str)), int(block_size_limit), size_col))
        return df.tail(1).copy()

    def _opt(frame, capacity, miner_txids, graph=None):
        seen.append(("opt", tuple(frame["txid"].astype(str)), int(capacity["limit"]), capacity["column"]))
        return {
            "status": "success",
            "txids": list(miner_txids[:1]),
            "decisions": [],
            "validation": {"status": "pass"},
            "total_fee_satoshis": 150.0,
            "total_fee_reliable": True,
            "total_size": 250.0,
            "runtime": {"total_seconds": 0.01},
            "model": {"ranking_method": "not_used"},
            "builder_version": "test",
            "policy": "miner_seed_then_ancestor_fee_rate",
            "optimal": False,
        }

    monkeypatch.setattr(api_server, "build_miner_block", _miner)
    monkeypatch.setattr(api_server, "build_ai_block", _ai)
    monkeypatch.setattr(api_server, "select_optimized_from_miner", _opt)
    _seed()
    assert client.post("/api/freeze").status_code == 200
    assert client.post("/api/blocks/miner", json={}).status_code == 200
    assert [row[0] for row in seen] == ["miner"]
    assert client.post("/api/blocks/legacy-ai", json={}).status_code == 200
    assert [row[0] for row in seen] == ["miner", "ai"]
    assert client.post("/api/blocks/optimize", json={}).status_code == 200
    assert [row[0] for row in seen] == ["miner", "ai", "opt"]
    txid_sets = {row[1] for row in seen}
    limits = {row[2] for row in seen}
    columns = {row[3] for row in seen}
    assert len(txid_sets) == 1
    assert len(limits) == 1
    assert len(columns) == 1
    again = client.post("/api/blocks/legacy-ai", json={})
    assert again.status_code == 200
    assert again.json()["cached"] is True
    assert [row[0] for row in seen] == ["miner", "ai", "opt"]


def test_main_ai_endpoint_uses_the_dependency_aware_builder(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import api_server

    calls: list[str] = []

    def _legacy(*_args, **_kwargs):
        calls.append("legacy")
        raise AssertionError("The primary AI endpoint ran the legacy builder.")

    def _dependency(df, ranker, features, capacity, **_kwargs):
        calls.append("dependency")
        return {
            "status": "failed",
            "error": "No transaction had complete dependency information.",
            "txids": [],
            "decisions": [],
            "coverage": {"limitation": "insufficient complete dependency information"},
            "eligibility": {
                "snapshot_transactions": int(len(df)),
                "eligible_transactions": 0,
                "excluded_transactions": int(len(df)),
                "exclusion_reasons": {},
            },
            "validation": None,
            "policy": "incremental_hybrid_score_per_size",
            "optimal": False,
            "runtime": {"graph_seconds": 0.0, "selection_seconds": 0.0, "total_seconds": 0.01, "score_seconds": 0.0},
            "builder_version": "ancestor-hybrid-score-per-size-2",
            "model": {"predictions_are_validated": False},
        }

    monkeypatch.setattr(api_server, "build_ai_block", _legacy)
    monkeypatch.setattr(api_server, "build_dependency_aware_ai_block", _dependency)
    _seed()
    assert client.post("/api/freeze").status_code == 200
    built = client.post("/api/blocks/ai", json={})
    assert built.status_code == 200
    body = built.json()
    assert calls == ["dependency"]
    assert body["policy"] == "incremental_hybrid_score_per_size"
    assert body["optimal"] is False
    assert body["eligibility"]["snapshot_transactions"] == 4
    listed = client.get("/api/blocks").json()
    assert "dependency_ml" in listed
    assert "ai" not in listed


def test_optimize_does_not_run_ai_or_store_a_miner_result(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import api_server

    calls: list[str] = []

    def _miner(df, fee_col="fee_rate", size_col="size", block_size_limit=1_000_000):
        calls.append("miner-seed")
        return df.head(1).copy()

    def _ai(*_args, **_kwargs):
        calls.append("ai")
        raise AssertionError("AI builder ran")

    monkeypatch.setattr(api_server, "build_miner_block", _miner)
    monkeypatch.setattr(api_server, "build_ai_block", _ai)
    _seed()
    client.post("/api/freeze")
    built = client.post("/api/blocks/optimize", json={})
    assert built.status_code == 200
    assert built.json()["status"] == "success"
    assert built.json()["seed_source"] == "fee_rate_selection_for_this_request"
    assert built.json()["model"]["ranking_method"] == "not_used"
    assert calls == ["miner-seed"]
    listed = client.get("/api/blocks").json()
    assert "optimize" in listed
    assert "miner" not in listed
    assert "ai" not in listed


def test_empty_snapshot_is_not_a_fabricated_block(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import api_server

    def _miner(*_args, **_kwargs):
        raise AssertionError("miner ran on an empty snapshot")

    monkeypatch.setattr(api_server, "build_miner_block", _miner)
    frozen = client.post("/api/freeze")
    assert frozen.status_code == 200
    assert frozen.json()["count"] == 0
    assert frozen.json()["warning"]
    built = client.post("/api/blocks/miner", json={})
    assert built.status_code == 200
    body = built.json()
    assert body["status"] == "failed"
    assert body["tx_count"] is None
    assert body["preview"] == []
    assert body["total_fee_satoshis"] is None


def test_return_to_live_keeps_the_original_snapshot(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import api_server

    monkeypatch.setattr(
        api_server,
        "build_miner_block",
        lambda df, fee_col="fee_rate", size_col="size", block_size_limit=1_000_000: df.head(2).copy(),
    )
    _seed()
    frozen = client.post("/api/freeze").json()
    snapshot_id = frozen["snapshot_id"]
    original = tuple(row["txid"] for row in frozen["transactions"])
    assert client.post("/api/blocks/miner", json={}).status_code == 200
    cleared = client.post("/api/freeze/clear")
    assert cleared.status_code == 200
    assert client.get("/api/frozen").json()["count"] == 0
    _seed(n=2)
    saved = client.get(f"/api/snapshots/{snapshot_id}")
    assert saved.status_code == 200
    body = saved.json()
    assert body["active"] is False
    assert tuple(row["txid"] for row in body["transactions"]) == original
    assert body["builds"]["miner"]["status"] == "success"
    assert body["builds"]["miner"]["snapshot_id"] == snapshot_id
    refused = client.post("/api/blocks/ai", json={})
    assert refused.status_code == 400


def test_optimized_prepares_features_without_changing_the_snapshot(client: TestClient):
    import api_server

    _seed()
    frozen = client.post("/api/freeze")
    assert frozen.status_code == 200
    snapshot_id = frozen.json()["snapshot_id"]
    stored = api_server._snapshots[snapshot_id]["frame"]
    before = stored.copy(deep=True)
    before_columns = list(stored.columns)
    built = client.post("/api/blocks/optimize", json={})
    assert built.status_code == 200, built.text
    body = built.json()
    assert body["status"] == "success", body.get("error")
    assert body["snapshot_id"] == snapshot_id
    assert body["capacity_limit"] == frozen.json()["capacity_limit"]
    after = api_server._snapshots[snapshot_id]["frame"]
    assert list(after.columns) == before_columns
    pd.testing.assert_frame_equal(before, after)
    assert "arrival_rank" not in after.columns


def test_optimized_reports_a_missing_raw_input(client: TestClient):
    rows = []
    for i in range(3):
        rows.append(
            {
                "txid": f"noweight{i}",
                "fee": 100.0 + i,
                "fee_rate": 10.0 - i,
                "size": 200.0,
                "found_at": f"2026-01-01T00:00:0{i}+00:00",
                "vsize_vb": 200.0,
                "vsize_reliable": True,
                "fee_rate_basis": "sat_per_vb",
                "input_refs": [{"kind": "coinbase"}],
            }
        )
    get_hub().state.upsert_batch(pd.DataFrame(rows))
    assert client.post("/api/freeze").status_code == 200
    built = client.post("/api/blocks/optimize", json={})
    assert built.status_code == 200
    body = built.json()
    assert body["status"] == "success"
    assert body["model"]["ranking_method"] == "not_used"
    assert "weight" not in str(body.get("error") or "")


def test_optimized_uses_the_same_capacity_and_does_not_build_the_others(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    import api_server

    calls: list[str] = []
    real_miner = api_server.build_miner_block
    real_ai = api_server.build_ai_block

    def _miner(*args, **kwargs):
        calls.append("miner")
        return real_miner(*args, **kwargs)

    def _ai(*args, **kwargs):
        calls.append("ai")
        return real_ai(*args, **kwargs)

    monkeypatch.setattr(api_server, "build_miner_block", _miner)
    monkeypatch.setattr(api_server, "build_ai_block", _ai)
    _seed()
    frozen = client.post("/api/freeze").json()
    miner = client.post("/api/blocks/miner", json={})
    assert miner.status_code == 200
    assert miner.json()["status"] == "success"
    optimized = client.post("/api/blocks/optimize", json={})
    assert optimized.status_code == 200
    assert optimized.json()["status"] == "success", optimized.json().get("error")
    assert optimized.json()["capacity_limit"] == miner.json()["capacity_limit"] == frozen["capacity_limit"]
    assert optimized.json()["snapshot_id"] == miner.json()["snapshot_id"]
    assert calls.count("ai") == 0
    listed = client.get("/api/blocks").json()
    assert "ai" not in listed
    assert "miner" in listed
    assert "optimize" in listed
