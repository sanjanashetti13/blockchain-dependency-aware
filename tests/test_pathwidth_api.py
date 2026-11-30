"""HTTP checks for the pathwidth builder. These use the test client, not the live server."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from live_hub import get_hub


@pytest.fixture(scope="module")
def client():
    from api_server import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _clean():
    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._frozen = None
    api_server._frozen_at = None
    api_server._blocks.clear()
    state = get_hub().state
    with state._lock:
        state._transactions.clear()
    yield
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._frozen = None
    api_server._frozen_at = None
    api_server._blocks.clear()


def _synthetic(client: TestClient, **body):
    response = client.post("/api/snapshots/synthetic", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _pathwidth(client: TestClient):
    return client.post("/api/blocks/pathwidth-exact", json={"block_size_bytes": 1000})


def test_invalid_request_capacity_is_rejected(client: TestClient):
    response = client.post("/api/blocks/pathwidth-exact", json={"block_size_bytes": 0})
    assert response.status_code == 422


def test_an_empty_snapshot_is_invalid_and_selects_nothing(client: TestClient):
    import pandas as pd

    import api_server
    from snapshot_contract import detach_frame

    frame = pd.DataFrame(columns=["txid", "fee", "vsize_vb"])
    record = {
        "snapshot_id": "empty-snap",
        "captured_at": "2026-01-01T00:00:00+00:00",
        "frame": detach_frame(frame),
        "capacity": {"column": "vsize_vb", "unit": "vB", "limit": 100},
        "builds": {},
    }
    api_server._snapshots["empty-snap"] = record
    api_server._active_snapshot_id = "empty-snap"
    body = _pathwidth(client).json()
    assert body["status"] == "failed"
    assert body["exactness"] == "invalid"
    assert body["optimal"] is False
    assert body["txids"] == []
    assert body["total_fee_satoshis"] is None


def test_pathwidth_without_a_snapshot_is_rejected(client: TestClient):
    response = _pathwidth(client)
    assert response.status_code == 400
    assert "Freeze" in response.json()["detail"]


def test_a_small_independent_snapshot_is_exact(client: TestClient):
    _synthetic(
        client,
        n=4,
        seed=41,
        capacity_vb=300,
        max_depth=0,
        fanout=1,
        independent_fraction=1.0,
        conflict_rate=0.0,
    )
    response = _pathwidth(client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "success"
    assert body["exactness"] == "exact"
    assert body["optimal"] is True
    assert body["total_fee_reliable"] is True
    assert isinstance(body["total_fee_satoshis"], int)
    assert body["validation"]["status"] in {"pass", "empty"}
    assert body["validation"]["consensus_validation"] is False
    assert body["consensus_validation"] is False
    assert body["decomposition"]["width"] == 0
    assert body["tx_count"] == len(body["txids"])
    assert body["runtime"]["dp_seconds"] is not None


def test_a_non_path_above_the_search_limit_is_unsupported(client: TestClient):
    _synthetic(
        client,
        n=12,
        seed=42,
        capacity_vb=800,
        max_depth=2,
        fanout=4,
        independent_fraction=0.1,
        conflict_rate=0.0,
    )
    body = _pathwidth(client).json()
    assert body["status"] == "unsupported"
    assert body["exactness"] == "unsupported"
    assert body["optimal"] is False
    assert body["txids"] == []
    assert body["tx_count"] is None
    assert body["total_fee_satoshis"] is None
    assert body["total_fee_reliable"] is False
    assert body["preview"] == []
    assert body["decomposition"]["width"] is None
    assert "Width was not estimated" in body["error"]


def test_a_large_capacity_is_unsupported_before_the_dynamic_program(client: TestClient):
    _synthetic(
        client,
        n=6,
        seed=43,
        capacity_vb=1_000_000,
        max_depth=0,
        fanout=1,
        independent_fraction=1.0,
        conflict_rate=0.0,
    )
    body = _pathwidth(client).json()
    assert body["status"] == "unsupported"
    assert body["exactness"] == "unsupported"
    assert body["optimal"] is False
    assert body["txids"] == []
    assert body["total_fee_satoshis"] is None
    assert "states" in body["error"]


def test_a_dependency_chain_respects_ancestors_and_a_conflict_excludes_one_spend(client: TestClient):
    chain = _synthetic(
        client,
        n=4,
        seed=44,
        capacity_vb=400,
        max_depth=8,
        fanout=1,
        independent_fraction=0.0,
        conflict_rate=0.0,
    )
    chain_body = _pathwidth(client).json()
    assert chain_body["exactness"] == "exact"
    assert chain_body["validation"]["status"] == "pass"
    client.post("/api/freeze/clear")
    _synthetic(
        client,
        n=5,
        seed=45,
        capacity_vb=500,
        max_depth=2,
        fanout=3,
        independent_fraction=0.2,
        conflict_rate=1.0,
    )
    conflict_body = _pathwidth(client).json()
    assert conflict_body["status"] == "success"
    assert conflict_body["exactness"] == "exact"
    assert conflict_body["validation"]["conflict_free"] is True
    assert conflict_body["txids"]
    assert chain["snapshot_id"] != conflict_body["snapshot_id"]
