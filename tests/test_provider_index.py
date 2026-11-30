"""Provider mempool-index retrieval. These tests do not call the network."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from live_mempool import capture_provider_mempool_index
from snapshot_contract import dependency_report


def _ok(txids):
    return {
        "status_code": 200,
        "response_bytes": 12,
        "payload": txids,
        "error": None,
        "duration_seconds": 0.01,
    }


def test_index_uses_the_next_host_after_http_429_without_waiting_on_it():
    live_mempool_block = __import__("live_mempool")
    live_mempool_block._host_block_until["blockstream.info"] = time.time() + 10_000
    calls = []
    pauses = []

    def fetch(url, timeout):
        calls.append(url)
        if "blockstream.info" in url:
            return {
                "status_code": 429,
                "response_bytes": 40,
                "payload": {"message": "slow down"},
                "error": "HTTP 429: slow down",
                "duration_seconds": 0.2,
            }
        return _ok(["aa" * 32, "bb" * 32])

    report = capture_provider_mempool_index(
        bases=["https://blockstream.info/api", "https://mempool.space/api"],
        fetch=fetch,
        pause=lambda seconds: pauses.append(seconds),
        budget_seconds=10,
    )
    assert report["status"] == "available"
    assert report["captured"] is True
    assert report["count"] == 2
    assert report["http_status"] == 200
    assert report["txids"] == ["aa" * 32, "bb" * 32]
    assert len(calls) == 2
    assert pauses == []
    assert report["attempts"][0]["status_code"] == 429
    assert report["attempts"][0]["outcome"] == "failed"


def test_http_failure_timeout_and_malformed_body_are_not_an_empty_index():
    calls = []

    def fail(url, timeout):
        calls.append(url)
        if "timeout" in url:
            raise TimeoutError("timed out")
        if "weird" in url:
            return {"status_code": 200, "response_bytes": 8, "payload": {"error": "no"}, "error": None, "duration_seconds": 0.1}
        return {"status_code": 503, "response_bytes": 3, "payload": None, "error": "HTTP 503", "duration_seconds": 0.1}

    pauses = []
    report = capture_provider_mempool_index(
        bases=["https://timeout.example/api", "https://weird.example/api", "https://down.example/api"],
        fetch=fail,
        pause=lambda seconds: pauses.append(seconds),
        budget_seconds=30,
    )
    assert report["status"] == "failed"
    assert report["captured"] is False
    assert "txids" not in report
    assert report["count"] is None
    assert any(item["error"] and "TimeoutError" in item["error"] for item in report["attempts"])
    assert any(item.get("error") == "Expected a JSON list of transaction ids." for item in report["attempts"])
    assert pauses == [2.0]
    assert sum(1 for url in calls if "weird" in url) == 1
    assert sum(1 for url in calls if "timeout" in url) == 2


def test_empty_200_list_is_unavailable_and_is_not_retried_as_a_failure():
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return _ok([])

    report = capture_provider_mempool_index(
        bases=["https://mempool.space/api"],
        fetch=fetch,
        pause=lambda seconds: (_ for _ in ()).throw(AssertionError("should not retry an empty list")),
        budget_seconds=10,
    )
    assert report["status"] == "unavailable"
    assert report["count"] == 0
    assert "txids" not in report
    assert len(calls) == 1
    assert "empty" in report["reason"]


def test_connection_failures_are_retried_once_inside_the_budget():
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return {"status_code": None, "response_bytes": None, "payload": None, "error": "ConnectTimeout", "duration_seconds": 0.1}

    report = capture_provider_mempool_index(
        bases=["https://mempool.space/api"],
        fetch=fetch,
        pause=lambda seconds: None,
        budget_seconds=10,
    )
    assert report["status"] == "failed"
    assert len(calls) == 2
    assert "ConnectTimeout" in report["reason"]
    assert "txids" not in report


def test_freeze_records_index_failure_and_does_not_confirm_parents(monkeypatch: pytest.MonkeyPatch):
    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    state = __import__("live_hub").get_hub().state
    with state._lock:
        state._transactions.clear()
    from live_mempool import normalize_live_transactions

    state.upsert_batch(normalize_live_transactions([
        {
            "txid": "child",
            "fee": 100.0,
            "fee_rate": 1.0,
            "size": 100.0,
            "vsize": 100.0,
            "vsize_vb": 100.0,
            "vsize_reliable": True,
            "weight": 400.0,
            "weight_from_api": True,
            "found_at": "2026-01-01T00:00:00+00:00",
            "input_refs": [{"kind": "parent", "txid": "outside", "vout": 1, "confirmed": False}],
        }
    ]))
    monkeypatch.setattr(api_server, "_ingest_disabled", lambda: False)

    def failed_index():
        return {
            "status": "failed",
            "captured": False,
            "reason": "Provider mempool index request failed: HTTP 429",
            "attempts": [{
                "url": "https://blockstream.info/api/mempool/txids",
                "status_code": 429,
                "response_bytes": 30,
                "duration_seconds": 0.4,
                "error": "HTTP 429",
                "outcome": "failed",
            }],
            "duration_seconds": 0.4,
            "count": None,
            "requested_at": "2026-10-11T12:00:00+00:00",
            "completed_at": "2026-10-11T12:00:01+00:00",
            "parents_marked_confirmed": 0,
        }

    monkeypatch.setattr("live_mempool.capture_provider_mempool_index", failed_index)
    with TestClient(api_server.app) as client:
        frozen = client.post("/api/freeze")
        assert frozen.status_code == 200
        body = frozen.json()
        assert body["provider_mempool_index"]["status"] == "failed"
        assert "429" in body["provider_mempool_index"]["reason"]
        assert body["provider_mempool_index"]["captured"] is False
        snapshot_id = body["snapshot_id"]
        graph = client.get(f"/api/snapshots/{snapshot_id}/graph")
        miner = client.post("/api/blocks/miner", json={})
    assert graph.status_code == 200
    coverage = graph.json()["data_coverage"]
    assert coverage["provider_mempool_index"]["status"] == "failed"
    assert coverage["reliable_dependency_selection_possible"] is False
    assert "429" in coverage["limitation"]
    assert "empty mempool" in coverage["limitation"]
    stored = api_server._snapshots[snapshot_id]["frame"]
    assert stored.iloc[0]["input_refs"][0]["confirmed"] is False
    _meta, classified = dependency_report(stored)
    assert classified["child"]["parents"][0]["role"] == "unresolved"
    assert miner.status_code == 200
    assert miner.json()["status"] == "success"
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    with state._lock:
        state._transactions.clear()


def test_freeze_with_an_available_index_still_leaves_unverified_parents_unresolved(monkeypatch: pytest.MonkeyPatch):
    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    state = __import__("live_hub").get_hub().state
    with state._lock:
        state._transactions.clear()
    from live_mempool import normalize_live_transactions

    state.upsert_batch(normalize_live_transactions([
        {
            "txid": "child",
            "fee": 100.0,
            "fee_rate": 1.0,
            "size": 80.0,
            "vsize": 80.0,
            "vsize_vb": 80.0,
            "vsize_reliable": True,
            "weight": 320.0,
            "weight_from_api": True,
            "found_at": "2026-01-01T00:00:00+00:00",
            "input_refs": [{"kind": "parent", "txid": "outside", "vout": 1, "confirmed": False}],
        }
    ]))
    monkeypatch.setattr(api_server, "_ingest_disabled", lambda: False)

    def available_index():
        return {
            "status": "available",
            "captured": True,
            "reason": None,
            "url": "https://mempool.space/api/mempool/txids",
            "http_status": 200,
            "response_bytes": 80,
            "duration_seconds": 1.2,
            "count": 1,
            "requested_at": "2026-10-11T12:00:00+00:00",
            "completed_at": "2026-10-11T12:00:02+00:00",
            "attempts": [],
            "txids": ["child"],
            "parents_marked_confirmed": 0,
        }

    monkeypatch.setattr("live_mempool.capture_provider_mempool_index", available_index)
    with TestClient(api_server.app) as client:
        frozen = client.post("/api/freeze")
        graph = client.get(f"/api/snapshots/{frozen.json()['snapshot_id']}/graph")
    index = frozen.json()["provider_mempool_index"]
    assert index["status"] == "available"
    assert index["count"] == 1
    assert index["parents_marked_confirmed"] == 0
    assert index["external_parents_absent_from_index"] == 1
    assert index["snapshot_copied_at"]
    assert "txids" not in index
    coverage = graph.json()["data_coverage"]
    assert coverage["reliable_dependency_selection_possible"] is False
    assert "not a confirmation" in (coverage["provider_mempool_index"]["note"] or "").lower() or "membership" in coverage["limitation"]
    stored = api_server._snapshots[frozen.json()["snapshot_id"]]["frame"]
    assert stored.iloc[0]["input_refs"][0]["confirmed"] is False
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    with state._lock:
        state._transactions.clear()
