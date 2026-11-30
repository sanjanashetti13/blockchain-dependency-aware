"""Dashboard result cache. These tests use a three-row fixture, not the historical pool."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api_server
import result_cache
from dataset_import import import_sql
from test_dataset_import import _sql


def _payload(name: str, snapshot_id: str, txid: str, fee: int) -> dict:
    return {
        "name": name,
        "status": "invalid_selection" if name == "miner" else "success",
        "snapshot_id": snapshot_id,
        "captured_at": "2026-10-13T19:25:25.373052+00:00",
        "tx_count": 1,
        "total_size": 100,
        "fill_pct": 0.01,
        "capacity_limit": 1_000_000,
        "capacity_unit": "vB",
        "duration_seconds": 1.5,
        "total_fee_satoshis": fee,
        "total_fee_reliable": True,
        "txids": [txid],
        "builder_version": result_cache.BUILDER_VERSIONS[name],
        "validation": {"status": "fail" if name == "miner" else "pass", "consensus_validation": False},
        "dataset_run": {
            "dataset_rows_available": 3,
            "rows_examined": 3,
            "transactions_excluded": 0,
            "transactions_selected": 1,
            "full_dataset": True,
        },
        "model": {"active_version": "legacy", "predictions_are_validated": False},
    }


def _publish(database: Path, directory: Path, *, snapshot_id: str = "snapshot-fixed") -> dict:
    inputs = result_cache.current_inputs(database, {"limit": 1_000_000, "unit": "vB"})
    comparison = result_cache.comparison_from_payloads(
        {
            "miner": _payload("miner", snapshot_id, "cached-miner", 111),
            "dependency_ml": _payload("dependency_ml", snapshot_id, "cached-ai", 222),
            "dependency_fee": _payload("dependency_fee", snapshot_id, "cached-fee", 333),
        },
        inputs,
        snapshot_id=snapshot_id,
        captured_at="2026-10-13T19:25:25.373052+00:00",
        dataset_summary={"dataset_name": "Bitcoin Memory Pool Transaction Dataset"},
        provenance="test",
    )
    result_cache.publish_latest(comparison, directory)
    return comparison


def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    cache = tmp_path / "cache"
    results = tmp_path / "results"
    monkeypatch.setenv("BLOCKCHAIN_AI_DATASET_CACHE", str(cache))
    monkeypatch.setenv("BLOCKCHAIN_AI_RESULT_CACHE", str(results))
    source = tmp_path / "fixture.sql"
    _sql(source)
    import_sql(source, cache)
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._blocks.clear()
    api_server._frozen = None
    return cache / "mempool.sqlite", results


def test_refresh_loads_cached_results_without_calling_builders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database, results = _prepare(tmp_path, monkeypatch)
    saved = _publish(database, results)
    calls = []
    monkeypatch.setattr(api_server, "build_miner_block", lambda *args, **kwargs: calls.append("miner"))
    monkeypatch.setattr(api_server, "build_dependency_aware_ai_block", lambda *args, **kwargs: calls.append("ai"))
    monkeypatch.setattr(api_server, "select_dependency_fee_rate", lambda *args, **kwargs: calls.append("fee"))
    with TestClient(api_server.app) as client:
        first = client.post("/api/snapshots/dataset", json={"entire": True})
        assert first.status_code == 200
        body = first.json()
        assert body["snapshot_id"] == "snapshot-fixed"
        assert body["builds"]["miner"]["txids"] == ["cached-miner"]
        assert body["builds"]["miner"]["total_fee_satoshis"] == 111
        assert body["builds"]["dependency_ml"]["txids"] == ["cached-ai"]
        assert body["builds"]["dependency_ml"]["total_fee_satoshis"] == 222
        assert body["builds"]["dependency_fee"]["txids"] == ["cached-fee"]
        assert body["builds"]["dependency_fee"]["total_fee_satoshis"] == 333
        assert body["builds"]["miner"]["result_origin"] == "cached"
        assert body["result_cache"]["state"] == "current"
        assert {item["snapshot_id"] for item in body["builds"].values()} == {"snapshot-fixed"}
        assert {item["capacity_limit"] for item in body["builds"].values()} == {1_000_000}
        api_server._snapshots.clear()
        api_server._active_snapshot_id = None
        api_server._blocks.clear()
        second = client.post("/api/snapshots/dataset", json={"entire": True})
        assert second.status_code == 200
        assert second.json()["builds"]["miner"]["txids"] == ["cached-miner"]
        assert second.json()["builds"]["miner"]["total_fee_satoshis"] == 111
    assert calls == []
    assert json.loads((results / "latest.json").read_text(encoding="utf-8"))["builders"]["miner"]["txids"] == saved["builders"]["miner"]["txids"]


def test_a_new_process_reads_the_same_saved_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database, results = _prepare(tmp_path, monkeypatch)
    _publish(database, results)
    script = (
        "import json, os\n"
        f"os.environ['BLOCKCHAIN_AI_DATASET_CACHE'] = {str(database.parent)!r}\n"
        f"os.environ['BLOCKCHAIN_AI_RESULT_CACHE'] = {str(results)!r}\n"
        "os.environ['BLOCKCHAIN_AI_DISABLE_INGEST'] = '1'\n"
        "os.environ['BLOCKCHAIN_AI_EXPERIMENT_DIR'] = ''\n"
        "from fastapi.testclient import TestClient\n"
        "import api_server\n"
        "with TestClient(api_server.app) as client:\n"
        "    body = client.post('/api/snapshots/dataset', json={'entire': True}).json()\n"
        "print(json.dumps({'txid': body['builds']['miner']['txids'][0], 'fee': body['builds']['miner']['total_fee_satoshis'], 'origin': body['builds']['miner']['result_origin']}))\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload == {"txid": "cached-miner", "fee": 111, "origin": "cached"}


def test_changed_inputs_mark_the_matching_results_stale(tmp_path: Path):
    database = tmp_path / "mempool.sqlite"
    database.write_bytes(b"sqlite-bytes-one")
    inputs = {
        "dataset_fingerprint": {"sha256": "aaa"},
        "loaded_row_count": 3,
        "load_policy": dict(result_cache.LOAD_POLICY),
        "capacity_limit": 1_000_000,
        "capacity_unit": "vB",
        "builder_versions": dict(result_cache.BUILDER_VERSIONS),
        "dependency_policy": "snapshot-input-refs-1",
        "model_version": "legacy",
        "feature_schema_id": "schema",
    }
    saved = {
        "dataset": {"fingerprint": {"sha256": "aaa"}, "loaded_row_count": 3, "load_policy": dict(result_cache.LOAD_POLICY)},
        "capacity": {"limit": 1_000_000, "unit": "vB"},
        "dependency_policy": "snapshot-input-refs-1",
        "builder_versions": dict(result_cache.BUILDER_VERSIONS),
        "model": {"version": "legacy", "feature_schema_id": "schema"},
    }
    assert result_cache.stale_reasons(saved, inputs) == []
    changed_data = dict(inputs)
    changed_data["dataset_fingerprint"] = {"sha256": "bbb"}
    data_reasons = result_cache.stale_reasons(saved, changed_data)
    assert "dataset fingerprint changed" in data_reasons
    assert result_cache.reasons_for_builder(data_reasons, "miner")
    assert result_cache.snapshot_still_matches(data_reasons) is False
    changed_capacity = dict(inputs)
    changed_capacity["capacity_limit"] = 500_000
    capacity_reasons = result_cache.stale_reasons(saved, changed_capacity)
    assert "block capacity changed" in capacity_reasons
    changed_builder = dict(inputs)
    changed_builder["builder_versions"] = dict(result_cache.BUILDER_VERSIONS)
    changed_builder["builder_versions"]["miner"] = "other-miner"
    builder_reasons = result_cache.stale_reasons(saved, changed_builder)
    assert result_cache.reasons_for_builder(builder_reasons, "miner") == ["miner builder version changed"]
    assert result_cache.reasons_for_builder(builder_reasons, "dependency_fee") == []
    changed_model = dict(inputs)
    changed_model["model_version"] = "other-model"
    model_reasons = result_cache.stale_reasons(saved, changed_model)
    assert result_cache.reasons_for_builder(model_reasons, "dependency_ml")
    assert result_cache.reasons_for_builder(model_reasons, "miner") == []
    assert result_cache.snapshot_still_matches(model_reasons) is True
    assert database.is_file()


def test_incomplete_or_mismatched_comparisons_are_not_published(tmp_path: Path):
    with pytest.raises(ValueError):
        result_cache.publish_latest({"complete": False}, tmp_path)
    inputs = {
        "dataset_fingerprint": {"sha256": "aaa"},
        "loaded_row_count": 3,
        "load_policy": dict(result_cache.LOAD_POLICY),
        "capacity_limit": 1_000_000,
        "capacity_unit": "vB",
        "builder_versions": dict(result_cache.BUILDER_VERSIONS),
        "dependency_policy": "snapshot-input-refs-1",
        "model_version": "legacy",
        "feature_schema_id": "schema",
    }
    payloads = {
        "miner": _payload("miner", "one", "cached-miner", 111),
        "dependency_ml": _payload("dependency_ml", "two", "cached-ai", 222),
        "dependency_fee": _payload("dependency_fee", "one", "cached-fee", 333),
    }
    with pytest.raises(ValueError):
        result_cache.comparison_from_payloads(
            payloads,
            inputs,
            snapshot_id="one",
            captured_at="2026-10-13T19:25:25.373052+00:00",
            dataset_summary={},
            provenance="test",
        )
    assert result_cache.load_latest(tmp_path) is None


def test_failed_recompute_preserves_the_saved_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database, results = _prepare(tmp_path, monkeypatch)
    _publish(database, results)
    before = (results / "latest.json").read_bytes()

    def fail_after_miner(kind: str):
        if kind != "miner":
            raise RuntimeError("dependency builder failed")
        record = api_server._active_record()
        record["builds"][kind] = {
            "payload": {"status": "success", "snapshot_id": record["snapshot_id"], "capacity_limit": 1_000_000, "txids": ["replaced"], "total_fee_satoshis": 1},
            "df": record["frame"].iloc[0:0].copy(),
        }

    monkeypatch.setattr(api_server, "_dispatch_build", fail_after_miner)
    with TestClient(api_server.app) as client:
        loaded = client.post("/api/snapshots/dataset", json={"entire": True})
        assert loaded.status_code == 200
        failed = client.post("/api/blocks/recompute", json={})
        assert failed.status_code == 200
        body = failed.json()
        assert body["builds"]["miner"]["txids"] == ["cached-miner"]
        assert body["builds"]["miner"]["total_fee_satoshis"] == 111
        assert body["result_cache"]["failed_attempt"]["builder"] == "dependency_ml"
        assert body["result_cache"]["state"] == "current"
    assert (results / "latest.json").read_bytes() == before
    attempt = json.loads((results / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["failed"] is True


def test_a_second_recompute_is_rejected_while_one_holds_the_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database, results = _prepare(tmp_path, monkeypatch)
    _publish(database, results)
    calls = []
    monkeypatch.setattr(api_server, "_dispatch_build", lambda kind: calls.append(kind))
    with TestClient(api_server.app) as client:
        assert client.post("/api/snapshots/dataset", json={"entire": True}).status_code == 200
        assert api_server._recompute_lock.acquire(blocking=False)
        try:
            rejected = client.post("/api/blocks/recompute", json={})
        finally:
            api_server._recompute_lock.release()
        assert rejected.status_code == 409
    assert calls == []


def test_fixture_dataset_does_not_receive_the_historical_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database, results = _prepare(tmp_path, monkeypatch)
    assert result_cache.ensure_verified_seed(database, results) is None
    assert not (results / "latest.json").is_file()
    assert os.environ["BLOCKCHAIN_AI_RESULT_CACHE"] == str(results)
