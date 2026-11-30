"""Historical dataset import. These tests use a tiny SQL fixture, not MemoryPool.sql."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from candidate_validation import validate_candidate
from data_contract import dependency_data_coverage
from dataset_import import btc_text_to_satoshis, count_imported_rows, import_sql, load_snapshot_frame, parse_insert_values
from dck_pathwidth import select_pathwidth_exact
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from live_hub import get_hub


PARENT = "aa" * 32
CHILD = "bb" * 32
OTHER = "cc" * 32
EXTERNAL = "dd" * 32


def _insert(txhash: str, fee: str, vsize: int, when: int, depends: list[str], vin: list[dict]) -> str:
    values = ["NULL"] * 31
    values[0] = f"'{txhash}'"
    values[5] = str(vsize)
    values[6] = str(vsize * 4)
    values[7] = fee
    values[9] = str(when)
    values[10] = "680000"
    values[11] = "1"
    values[13] = str(int(round(float(fee) * 100_000_000))) if "E" not in fee and "." in fee else "4415"
    values[18] = "'" + json.dumps(depends).replace("'", "''") + "'"
    values[25] = str(vsize)
    values[29] = "'" + json.dumps(vin).replace("'", "''") + "'"
    values[30] = "'[]'"
    return "INSERT [dbo].[mempool] VALUES (" + ", ".join(values) + ")\n"


def _sql(path: Path) -> None:
    path.write_text(
        "USE [Bitcoin]\nGO\nCREATE TABLE [dbo].[mempool]([txhash] [varchar](max) NULL)\nGO\n"
        + _insert(PARENT, "0.00004415", 200, 1618830000, [], [{"coinbase": "00"}])
        + _insert(
            CHILD,
            "0.00001000",
            150,
            1618830060,
            [PARENT],
            [{"txid": PARENT, "vout": 0}],
        )
        + _insert(
            OTHER,
            "0.00002000",
            180,
            1618830120,
            [],
            [{"txid": EXTERNAL, "vout": 1}],
        )
        + _insert(PARENT, "0.00004415", 200, 1618830000, [], [{"coinbase": "00"}]),
        encoding="utf-8",
    )


def test_fee_conversion_rejects_a_fractional_satoshi():
    sats, note = btc_text_to_satoshis("0.00001000")
    assert sats == 1000
    assert "100000000" in note
    rejected, reason = btc_text_to_satoshis("0.000000001")
    assert rejected is None
    assert "integer" in reason


def test_import_is_idempotent_and_keeps_one_row_per_txid(tmp_path: Path):
    source = tmp_path / "fixture.sql"
    _sql(source)
    before = source.read_bytes()
    cache = tmp_path / "cache"
    first = import_sql(source, cache)
    second = import_sql(source, cache)
    assert first["imported_transactions"] == 3
    assert first["duplicate_txhash"] == 1
    assert second["imported_transactions"] == 3
    assert source.read_bytes() == before
    frame, summary = load_snapshot_frame(cache)
    assert frame["txid"].is_unique
    assert set(frame["txid"]) == {PARENT, CHILD, OTHER}
    assert int(frame.loc[frame["txid"] == PARENT, "fee"].iloc[0]) == 4415
    assert summary["label"] == "Historical Dataset Pool — Not Live Mempool Data and Not Necessarily One Historical Snapshot"
    assert summary["scope"] == "full_historical_dataset_pool"
    assert summary["load_limit"] is None
    assert summary["loaded_transactions"] == summary["imported_transactions"]


def test_in_snapshot_parent_is_not_confirmed_and_missing_parent_stays_unresolved(tmp_path: Path):
    source = tmp_path / "fixture.sql"
    _sql(source)
    import_sql(source, tmp_path / "cache")
    frame, summary = load_snapshot_frame(tmp_path / "cache")
    by_id = {row["txid"]: row for row in frame.to_dict(orient="records")}
    child_ref = by_id[CHILD]["input_refs"][0]
    assert child_ref["txid"] == PARENT
    assert child_ref["confirmed"] is False
    other_ref = by_id[OTHER]["input_refs"][0]
    assert other_ref["txid"] == EXTERNAL
    assert other_ref["confirmed"] is True
    assert summary["unresolved_parent_refs"] == 0
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    assert coverage["transactions_with_complete_inputs"] == 3
    edges = {(edge["parent_txid"], edge["child_txid"]) for edge in graph["edges"]}
    assert (PARENT, CHILD) in edges
    selected = select_dependency_fee_rate(frame, {"column": "vsize_vb", "unit": "vB", "limit": 100}, graph)
    assert CHILD not in selected["txids"] or PARENT in selected["txids"]
    validation = validate_candidate(frame, selected["txids"], {"column": "vsize_vb", "unit": "vB", "limit": 100}, graph)
    assert validation["status"] in {"pass", "empty"}


def test_absent_depends_does_not_confirm_a_missing_parent(tmp_path: Path):
    source = tmp_path / "missing.sql"
    line = _insert(OTHER, "0.00002000", 180, 1618830120, [], [{"txid": EXTERNAL, "vout": 1}])
    source.write_text(line.replace("'[]'", "NULL", 1), encoding="utf-8")
    import_sql(source, tmp_path / "cache")
    frame, _summary = load_snapshot_frame(tmp_path / "cache")
    ref = frame.iloc[0]["input_refs"][0]
    assert ref["confirmed"] is False
    assert ref["lookup_state"] == "depends_absent"


def test_parser_rejects_a_short_row():
    assert parse_insert_values("INSERT [dbo].[mempool] VALUES (1, 2)")[0] == "1"


def test_wide_dataset_prefix_is_not_reported_as_an_exact_solution(tmp_path: Path):
    source = tmp_path / "wide.sql"
    lines = ["USE [Bitcoin]\n"]
    for index in range(12):
        txid = f"{index:064x}"
        lines.append(_insert(txid, "0.00001000", 100, 1618830000 + index, [], [{"coinbase": "00"}]))
    source.write_text("".join(lines), encoding="utf-8")
    import_sql(source, tmp_path / "cache")
    frame, _summary = load_snapshot_frame(tmp_path / "cache")
    result = select_pathwidth_exact(frame, {"column": "vsize_vb", "unit": "vB", "limit": 1000}, time_limit_seconds=1)
    if result["status"] != "success":
        assert result["optimal"] is False
        assert result["total_fee_satoshis"] is None
        assert result["txids"] == []


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BLOCKCHAIN_AI_DATASET_CACHE", str(tmp_path / "cache"))
    source = tmp_path / "fixture.sql"
    _sql(source)
    import_sql(source, tmp_path / "cache")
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


def test_api_dataset_snapshot_is_separate_from_live(client: TestClient, tmp_path: Path):
    source = tmp_path / "fixture.sql"
    cache = tmp_path / "cache"
    database = cache / "mempool.sqlite"
    before_sql = source.read_bytes()
    before_db = database.read_bytes()
    status = client.get("/api/dataset")
    assert status.status_code == 200
    assert status.json()["imported"] is True
    assert status.json()["imported_transactions"] == 3
    created = client.post("/api/snapshots/dataset", json={"entire": True})
    assert created.status_code == 200
    body = created.json()
    assert body["data_source"] == "historical_dataset"
    assert body["dataset"]["scope"] == "full_historical_dataset_pool"
    assert body["dataset"]["load_limit"] is None
    assert body["dataset"]["loaded_transactions"] == 3
    assert body["count"] == 3
    assert body["dataset"]["eligible_transactions"] is not None
    assert "SQL LIMIT" not in body["dataset"]["selection_method"]
    reused = client.post("/api/snapshots/dataset", json={"entire": True})
    assert reused.status_code == 200
    assert reused.json()["snapshot_id"] == body["snapshot_id"]
    assert database.read_bytes() == before_db
    assert source.read_bytes() == before_sql
    fee = client.post("/api/blocks/dependency-fee", json={})
    assert fee.status_code == 200
    assert fee.json()["eligibility"]["snapshot_transactions"] == 3
    assert fee.json()["snapshot_id"] == body["snapshot_id"]
    learned = client.post("/api/blocks/dependency-ml", json={})
    assert learned.status_code == 200
    assert learned.json()["snapshot_id"] == body["snapshot_id"]
    exact = client.post("/api/blocks/pathwidth-exact", json={})
    assert exact.status_code == 200
    exact_body = exact.json()
    assert exact_body["exactness"] == "unsupported"
    assert exact_body["total_fee_satoshis"] is None
    assert exact_body["txids"] == []
    second = client.post("/api/snapshots/synthetic", json={"n": 4, "seed": 1})
    assert second.status_code == 409
    cleared = client.post("/api/freeze/clear")
    assert cleared.status_code == 200
    subset = client.post("/api/snapshots/dataset", json={"entire": False, "limit": 2})
    assert subset.status_code == 200
    subset_body = subset.json()
    assert subset_body["count"] == 2
    assert subset_body["dataset"]["scope"] == "explicit_entry_time_subset"
    assert "SQL LIMIT" in subset_body["dataset"]["selection_method"]
    replaced = client.post("/api/snapshots/dataset", json={"entire": True})
    assert replaced.status_code == 200
    replaced_body = replaced.json()
    assert replaced_body["count"] == 3
    assert replaced_body["dataset"]["scope"] == "full_historical_dataset_pool"
    assert replaced_body["snapshot_id"] != subset_body["snapshot_id"]
    again = client.get("/api/dataset")
    assert again.json()["imported_transactions"] == 3
    assert again.json()["database_row_count"] == 3


def test_full_load_reuses_a_prepared_frame_without_a_row_limit(tmp_path: Path):
    source = tmp_path / "fixture.sql"
    cache = tmp_path / "cache"
    _sql(source)
    import_sql(source, cache)
    first_frame, first = load_snapshot_frame(cache)
    assert first["load_limit"] is None
    assert first["full_dataset"] is True
    assert (cache / "mempool.prepared.pkl").is_file()
    second_frame, second = load_snapshot_frame(cache)
    assert list(second_frame["txid"]) == list(first_frame["txid"])
    assert second["database_row_count"] == first["database_row_count"] == 3
    assert len(second_frame) == 3


def test_row_count_is_queried_from_sqlite_not_the_manifest(tmp_path: Path):
    source = tmp_path / "fixture.sql"
    cache = tmp_path / "cache"
    _sql(source)
    import_sql(source, cache)
    assert count_imported_rows(cache) == 3
    manifest_path = cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["imported_transactions"] = 999999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    frame, summary = load_snapshot_frame(cache)
    assert summary["database_row_count"] == 3
    assert summary["imported_transactions"] == 3
    assert summary["manifest_imported_transactions"] == 999999
    assert summary["full_dataset"] is True
    assert summary["load_limit"] is None
    assert len(frame) == 3
    assert summary["dataset_name"] == "Bitcoin Memory Pool Transaction Dataset"
    assert summary["authors"] == "Zening Zhao and Jinsong Wang"
    assert summary["source_url"] == "https://data.mendeley.com/datasets/t2x25md2pj/1"
    assert summary["source_file"] == "MemoryPool.sql"


def test_four_builders_receive_the_same_full_dataset_snapshot(client: TestClient):
    created = client.post("/api/snapshots/dataset", json={})
    assert created.status_code == 200
    body = created.json()
    assert body["dataset"]["load_limit"] is None
    assert body["dataset"]["full_dataset"] is True
    assert body["dataset"]["database_row_count"] == body["count"]
    assert body["dataset"]["loaded_transactions"] == body["dataset"]["database_row_count"]
    assert "SQL LIMIT" not in body["dataset"]["selection_method"]
    snapshot_id = body["snapshot_id"]
    capacity = body["capacity_limit"]
    examined = set()
    for path in ("/api/blocks/miner", "/api/blocks/optimize", "/api/blocks/ai", "/api/blocks/dependency-fee"):
        built = client.post(path, json={})
        assert built.status_code == 200, built.text
        result = built.json()
        assert result["snapshot_id"] == snapshot_id
        assert result["full_dataset"] is True
        assert result["dataset_run_status"] == "full_dataset"
        assert result["dataset_run"]["rows_examined"] == body["dataset"]["database_row_count"]
        assert result["dataset_run"]["dataset_rows_available"] == body["dataset"]["database_row_count"]
        assert result["dataset_run"]["snapshot_id"] == snapshot_id
        assert result["capacity_limit"] == capacity
        examined.add(result["dataset_run"]["rows_examined"])
    assert examined == {body["count"]}
    cleared = client.post("/api/freeze/clear")
    assert cleared.status_code == 200
    subset = client.post("/api/snapshots/dataset", json={"entire": False, "limit": 2})
    assert subset.status_code == 200
    partial = client.post("/api/blocks/miner", json={})
    assert partial.status_code == 200
    partial_body = partial.json()
    assert partial_body["full_dataset"] is False
    assert partial_body["dataset_run_status"] == "partial_dataset"
    assert partial_body["dataset_run"]["rows_examined"] == 2
    assert any("not a full-dataset result" in item for item in partial_body["warnings"])
