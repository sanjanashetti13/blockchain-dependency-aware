"""API contract tests. Ingest threads are disabled; no public mempool calls."""

from __future__ import annotations

import json
from datetime import datetime, timezone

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


def _seed_pool() -> None:
    _clear_pool()
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for i in range(4):
        rows.append(
            {
                "txid": f"manual{i}",
                "fee": 150.0 + i,
                "fee_rate": 15.0 - i,
                "size": 250.0,
                "weight": 1000.0,
                "found_at": now,
                "vsize_vb": 250.0,
                "vsize_reliable": True,
                "fee_rate_basis": "sat_per_vb",
            }
        )
    get_hub().state.upsert_batch(pd.DataFrame(rows))


def test_startup_does_not_create_a_second_scheduler(monkeypatch: pytest.MonkeyPatch):
    import api_server

    calls = {"hub": 0}

    class _Existing:
        def __init__(self) -> None:
            self.worker_alive = True
            self.stopped = 0

        def stop(self) -> None:
            self.stopped += 1
            self.worker_alive = False

        def ensure_running(self):
            raise AssertionError("the comparison scheduler must not start")

    existing = _Existing()
    monkeypatch.setattr(api_server, "_cycle_service", existing)
    monkeypatch.setattr(api_server, "_ingest_disabled", lambda: False)

    def _forbidden_hub():
        calls["hub"] += 1
        raise AssertionError("startup must not create another mempool hub")

    monkeypatch.setattr(api_server, "get_hub", _forbidden_hub)
    api_server._startup()
    api_server._startup()
    assert existing.stopped == 1
    assert calls["hub"] == 0


def test_startup_stays_stopped_when_ingest_is_disabled(client: TestClient):
    """Ingest is disabled in tests, and production startup also leaves the scheduler stopped."""
    import threading
    status = client.get("/api/live/status")
    assert status.status_code == 200
    body = status.json()
    assert body["control"] == "stopped"
    assert body["worker_alive"] is False
    assert body["interval_seconds"] == 15
    names = {thread.name for thread in threading.enumerate()}
    assert "comparison-cycle" not in names
    assert "mempool-score" not in names


def test_manual_freeze_and_miner_still_work_and_are_serializable(client: TestClient):
    _seed_pool()
    frozen = client.post("/api/freeze")
    assert frozen.status_code == 200
    assert frozen.json()["count"] == 4
    built = client.post("/api/blocks/miner", json={"block_size_bytes": 1000})
    assert built.status_code == 200
    payload = built.json()
    assert payload["tx_count"] >= 1
    assert "fee_rate_sum_label" in payload
    assert "Not total fees" in payload["fee_rate_sum_label"]
    assert payload["total_fee_reliable"] is True
    assert payload["total_fee_satoshis"] > 0
    listed = client.get("/api/blocks")
    assert listed.status_code == 200
    assert "miner" in listed.json()
    json.dumps(payload)
    cleared = client.post("/api/freeze/clear")
    assert cleared.status_code == 200
    _clear_pool()


def test_start_stop_does_not_leave_a_worker_or_clear_a_freeze(client: TestClient):
    client.post("/api/freeze/clear")
    _seed_pool()
    frozen = client.post("/api/freeze")
    assert frozen.status_code == 200
    frozen_count = frozen.json()["count"]

    _clear_pool()
    started = client.post("/api/live/start", json={"interval_seconds": 30})
    assert started.status_code == 200
    assert started.json()["worker_alive"] is True
    stopped = client.post("/api/live/stop")
    assert stopped.status_code == 200
    body = stopped.json()
    assert body["control"] == "stopped"
    assert body["worker_alive"] is False

    still = client.get("/api/frozen")
    assert still.json()["count"] == frozen_count
    client.post("/api/freeze/clear")


def test_pause_without_start_is_rejected(client: TestClient):
    response = client.post("/api/live/pause")
    assert response.status_code == 409


def test_seeded_cycle_uses_one_snapshot_for_all_builders(client: TestClient):
    """Real models and builders, local rows only. No mempool network calls."""
    from api_server import _cycle_service

    assert _cycle_service is not None
    # An earlier stop leaves the flag set so the worker loop cannot restart.
    # This call is an explicit one-shot, not that loop.
    _cycle_service._stop.clear()
    _seed_pool()
    payload = _cycle_service.run_cycle()
    assert payload is not None
    assert payload["coverage"]["complete_network_mempool"] is False
    limits = set()
    cycle_ids = set()
    for key in ("miner", "ai", "optimized"):
        candidate = payload["candidates"][key]
        assert candidate["status"] == "success", candidate.get("error")
        limits.add(candidate["capacity_limit"])
        cycle_ids.add(candidate["cycle_id"])
        assert candidate["capacity_unit"] == payload["capacity"]["unit"]
    assert limits == {payload["capacity"]["limit"]}
    assert cycle_ids == {payload["cycle_id"]}
    json.dumps(client.get("/api/live/latest").json())
    _clear_pool()
    client.post("/api/live/stop")
