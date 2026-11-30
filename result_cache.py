"""Durable cache for the three dashboard block results.

The SQLite dataset stays the row store. This module records the dataset
fingerprint, snapshot identity, and the selected transaction lists. It does
not run a builder.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from block_builder import MINER_BUILDER_VERSION
from config import ACTIVE_MODEL_VERSION, MODEL_FEATURES, PROJECT_ROOT
from data_contract import GRAPH_VERSION
from dataset_import import cache_paths, count_imported_rows
from dependency_selector import FEE_VERSION, ML_VERSION

ACTIVE_BUILDERS = ("miner", "dependency_ml", "dependency_fee")
BUILDER_VERSIONS = {
    "miner": MINER_BUILDER_VERSION,
    "dependency_ml": ML_VERSION,
    "dependency_fee": FEE_VERSION,
}
LOAD_POLICY = {
    "entire": True,
    "load_limit": None,
    "scope": "full_historical_dataset_pool",
}
# Research-run files already checked against this dataset. They are read only
# when the live SQLite count and fee sums agree with those files.
VERIFIED_RUNS = {
    "miner": "2b18b9b597da49aba0a135cdb59c4f0a",
    "dependency_ml": "e22e7b99d50549e68139c453fc30f819",
    "dependency_fee": "4dede06afb7347a39d5551377ebd75bd",
}
VERIFIED_TXID_FILES = {
    "miner": "miner_txids.txt",
    "dependency_ml": "dependency_ml_txids.txt",
    "dependency_fee": "dependency_fee_txids.txt",
}


def cache_directory() -> Path:
    raw = os.environ.get("BLOCKCHAIN_AI_RESULT_CACHE")
    if raw:
        return Path(raw)
    return PROJECT_ROOT / "data" / "dashboard_result_cache"


def latest_path(directory: Optional[Path] = None) -> Path:
    return (directory or cache_directory()) / "latest.json"


def attempt_path(directory: Optional[Path] = None) -> Path:
    return (directory or cache_directory()) / "attempt.json"


def feature_schema_id(features: Optional[list[str]] = None) -> str:
    names = list(MODEL_FEATURES if features is None else features)
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def current_inputs(database_path: Path, capacity: dict[str, Any], *, model_version: Optional[str] = None) -> dict[str, Any]:
    return {
        "dataset_fingerprint": fingerprint_sqlite(database_path),
        "loaded_row_count": count_imported_rows(database_path.parent),
        "load_policy": dict(LOAD_POLICY),
        "capacity_limit": int(capacity["limit"]),
        "capacity_unit": str(capacity["unit"]),
        "builder_versions": dict(BUILDER_VERSIONS),
        "dependency_policy": GRAPH_VERSION,
        "model_version": ACTIVE_MODEL_VERSION if model_version is None else model_version,
        "feature_schema_id": feature_schema_id(),
        "predictions_are_validated": False,
    }


def fingerprint_sqlite(database_path: Path) -> dict[str, Any]:
    """SHA-256 of the SQLite file, reused while size and mtime are unchanged."""
    stat = database_path.stat()
    sidecar = database_path.with_name(database_path.name + ".sha256.json")
    if sidecar.is_file():
        try:
            saved = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = None
        if (
            isinstance(saved, dict)
            and saved.get("bytes") == stat.st_size
            and saved.get("mtime_ns") == stat.st_mtime_ns
            and saved.get("sha256")
        ):
            return {
                "algorithm": "sha256",
                "sha256": str(saved["sha256"]),
                "bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
    digest = hashlib.sha256()
    with database_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    payload = {
        "algorithm": "sha256",
        "sha256": digest.hexdigest(),
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    _atomic_write(sidecar, payload)
    return payload


DATASET_REASONS = (
    "dataset fingerprint changed",
    "dataset loading policy changed",
    "loaded row count changed",
    "block capacity changed",
    "capacity unit changed",
    "dependency policy changed",
)


def snapshot_still_matches(reasons: list[str]) -> bool:
    """The saved snapshot id still names this dataset, capacity, and dependency policy."""
    return not any(reason in DATASET_REASONS for reason in reasons)


def reasons_for_builder(reasons: list[str], name: str) -> list[str]:
    """Keep the reasons that make one builder's saved result unusable."""
    kept = []
    for reason in reasons:
        if reason.endswith(" builder version changed") and not reason.startswith(f"{name} "):
            continue
        if reason.startswith("AI model") and name != "dependency_ml":
            continue
        kept.append(reason)
    return kept


def stale_reasons(saved: dict[str, Any], inputs: dict[str, Any]) -> list[str]:
    reasons = []
    saved_fp = (saved.get("dataset") or {}).get("fingerprint") or {}
    if saved_fp.get("sha256") != (inputs.get("dataset_fingerprint") or {}).get("sha256"):
        reasons.append("dataset fingerprint changed")
    policy = (saved.get("dataset") or {}).get("load_policy") or {}
    if policy != inputs.get("load_policy"):
        reasons.append("dataset loading policy changed")
    if int((saved.get("dataset") or {}).get("loaded_row_count") or -1) != int(inputs.get("loaded_row_count") or -2):
        reasons.append("loaded row count changed")
    saved_capacity = saved.get("capacity") or {}
    if int(saved_capacity.get("limit") or -1) != int(inputs.get("capacity_limit") or -2):
        reasons.append("block capacity changed")
    if str(saved_capacity.get("unit") or "") != str(inputs.get("capacity_unit") or ""):
        reasons.append("capacity unit changed")
    if (saved.get("dependency_policy") or "") != (inputs.get("dependency_policy") or ""):
        reasons.append("dependency policy changed")
    saved_versions = saved.get("builder_versions") or {}
    for name, version in (inputs.get("builder_versions") or {}).items():
        if saved_versions.get(name) != version:
            reasons.append(f"{name} builder version changed")
    model = saved.get("model") or {}
    if model.get("version") != inputs.get("model_version") or model.get("feature_schema_id") != inputs.get("feature_schema_id"):
        reasons.append("AI model version or feature schema changed")
    return reasons


def load_latest(directory: Optional[Path] = None) -> Optional[dict[str, Any]]:
    path = latest_path(directory)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("complete") is not True:
        return None
    builders = payload.get("builders") or {}
    if any(name not in builders for name in ACTIVE_BUILDERS):
        return None
    snapshot_ids = {builders[name].get("snapshot_id") for name in ACTIVE_BUILDERS}
    capacities = {builders[name].get("capacity_limit") for name in ACTIVE_BUILDERS}
    if len(snapshot_ids) != 1 or len(capacities) != 1 or None in snapshot_ids:
        return None
    return payload


def load_attempt(directory: Optional[Path] = None) -> Optional[dict[str, Any]]:
    path = attempt_path(directory)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def publish_latest(comparison: dict[str, Any], directory: Optional[Path] = None) -> None:
    if comparison.get("complete") is not True:
        raise ValueError("Only a complete three-builder comparison can be published.")
    _atomic_write(latest_path(directory), comparison)


def publish_attempt(attempt: dict[str, Any], directory: Optional[Path] = None) -> None:
    _atomic_write(attempt_path(directory), attempt)


def comparison_from_payloads(
    payloads: dict[str, dict[str, Any]],
    inputs: dict[str, Any],
    *,
    snapshot_id: str,
    captured_at: str,
    dataset_summary: dict[str, Any],
    provenance: str,
) -> dict[str, Any]:
    builders = {}
    for name in ACTIVE_BUILDERS:
        payload = payloads[name]
        if payload.get("snapshot_id") != snapshot_id:
            raise ValueError("The three results do not share a snapshot id.")
        if int(payload.get("capacity_limit") or -1) != int(inputs["capacity_limit"]):
            raise ValueError("The three results do not share a capacity.")
        builders[name] = _compact_result(name, payload, inputs)
    return {
        "kind": "dashboard_comparison",
        "complete": True,
        "created_at": _now(),
        "provenance": provenance,
        "dataset": {
            "dataset_name": dataset_summary.get("dataset_name"),
            "authors": dataset_summary.get("authors"),
            "source_url": dataset_summary.get("source_url"),
            "source_file": dataset_summary.get("source_file"),
            "fingerprint": inputs["dataset_fingerprint"],
            "loaded_row_count": int(inputs["loaded_row_count"]),
            "load_policy": inputs["load_policy"],
            "snapshot_id": snapshot_id,
            "captured_at": captured_at,
        },
        "capacity": {
            "limit": int(inputs["capacity_limit"]),
            "unit": inputs["capacity_unit"],
            "column": "vsize_vb",
        },
        "dependency_policy": inputs["dependency_policy"],
        "builder_versions": dict(inputs["builder_versions"]),
        "model": {
            "version": inputs["model_version"],
            "feature_schema_id": inputs["feature_schema_id"],
            "predictions_are_validated": False,
        },
        "builders": builders,
    }


def payload_from_cached(name: str, comparison: dict[str, Any], *, stale: bool) -> dict[str, Any]:
    saved = dict((comparison.get("builders") or {})[name])
    txids = list(saved.get("txids") or [])
    payload = {
        "name": saved.get("name"),
        "status": saved.get("status"),
        "error": saved.get("error"),
        "snapshot_id": saved.get("snapshot_id"),
        "captured_at": saved.get("captured_at"),
        "tx_count": saved.get("tx_count"),
        "total_size": saved.get("total_size"),
        "fill_pct": saved.get("fill_pct"),
        "capacity_limit": saved.get("capacity_limit"),
        "capacity_unit": saved.get("capacity_unit"),
        "duration_seconds": saved.get("duration_seconds"),
        "total_fee_satoshis": saved.get("total_fee_satoshis"),
        "total_fee_reliable": saved.get("total_fee_reliable"),
        "txids": txids,
        "preview": [],
        "cached": True,
        "result_origin": "cached",
        "result_saved_at": comparison.get("created_at"),
        "result_stale": stale,
        "builder_version": saved.get("builder_version"),
        "warnings": list(saved.get("warnings") or []),
        "validation": saved.get("validation"),
        "dataset_run": saved.get("dataset_run"),
        "full_dataset": (saved.get("dataset_run") or {}).get("full_dataset"),
        "dataset_run_status": saved.get("dataset_run_status"),
        "optimal": False,
        "model": saved.get("model"),
        "runtime": saved.get("runtime"),
        "graph_version": saved.get("graph_version"),
    }
    return payload


def ensure_verified_seed(database_path: Path, directory: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Publish the audited full-dataset run when this SQLite file still matches it.

    Returns the published comparison, or None when the check fails. It does not
    call a block builder.
    """
    existing = load_latest(directory)
    if existing is not None:
        return existing
    runs = _verified_summaries()
    if runs is None:
        return None
    try:
        row_count = count_imported_rows(database_path.parent)
    except Exception:
        return None
    expected_count = runs["miner"].get("snapshot_transactions")
    if expected_count is None or int(row_count) != int(expected_count):
        return None
    snapshot_ids = {runs[name].get("snapshot_id") for name in ACTIVE_BUILDERS}
    capacities = {int(runs[name].get("capacity_limit") or -1) for name in ACTIVE_BUILDERS}
    if len(snapshot_ids) != 1 or len(capacities) != 1:
        return None
    txids = {}
    for name, filename in VERIFIED_TXID_FILES.items():
        path = PROJECT_ROOT / "experiment_outputs" / "full_dataset_dashboard_audit" / filename
        if not path.is_file():
            return None
        txids[name] = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(txids[name]) != int(runs[name].get("tx_count") or -1):
            return None
    if not _fees_match_database(database_path, txids, runs):
        return None
    fingerprint = fingerprint_sqlite(database_path)
    captured_at = runs["miner"].get("captured_at")
    snapshot_id = runs["miner"]["snapshot_id"]
    capacity_limit = int(runs["miner"]["capacity_limit"])
    capacity_unit = str(runs["miner"].get("capacity_unit") or "vB")
    inputs = {
        "dataset_fingerprint": fingerprint,
        "loaded_row_count": int(row_count),
        "load_policy": dict(LOAD_POLICY),
        "capacity_limit": capacity_limit,
        "capacity_unit": capacity_unit,
        "builder_versions": dict(BUILDER_VERSIONS),
        "dependency_policy": GRAPH_VERSION,
        "model_version": str(runs["dependency_ml"].get("model_version") or ACTIVE_MODEL_VERSION),
        "feature_schema_id": feature_schema_id(),
        "predictions_are_validated": False,
    }
    payloads = {}
    for name in ACTIVE_BUILDERS:
        summary = runs[name]
        validation = _validation_summary(name)
        payloads[name] = _payload_from_verified(name, summary, txids[name], validation, snapshot_id, captured_at, int(row_count))
    comparison = comparison_from_payloads(
        payloads,
        inputs,
        snapshot_id=str(snapshot_id),
        captured_at=str(captured_at),
        dataset_summary={
            "dataset_name": "Bitcoin Memory Pool Transaction Dataset",
            "authors": "Zening Zhao and Jinsong Wang",
            "source_url": "https://data.mendeley.com/datasets/t2x25md2pj/1",
            "source_file": "MemoryPool.sql",
        },
        provenance="seeded_from_verified_research_runs",
    )
    publish_latest(comparison, directory)
    return comparison


def _payload_from_verified(
    name: str,
    summary: dict[str, Any],
    txids: list[str],
    validation: dict[str, Any],
    snapshot_id: str,
    captured_at: str,
    row_count: int,
) -> dict[str, Any]:
    excluded = 0 if name == "miner" else int(summary.get("partial_inputs") or 0)
    reasons = {} if name == "miner" else {"partial_dependencies": excluded}
    note = "Miner selection examines every loaded row and does not drop unresolved dependencies." if name == "miner" else None
    status = summary.get("status")
    return {
        "name": {"miner": "Miner", "dependency_ml": "AI Block (Dependency-Aware)", "dependency_fee": "Dependency fee-rate"}[name],
        "status": status,
        "error": None,
        "snapshot_id": snapshot_id,
        "captured_at": captured_at,
        "tx_count": len(txids),
        "total_size": summary.get("total_size"),
        "fill_pct": summary.get("fill_pct"),
        "capacity_limit": summary.get("capacity_limit"),
        "capacity_unit": summary.get("capacity_unit"),
        "duration_seconds": summary.get("duration_seconds"),
        "total_fee_satoshis": summary.get("total_fee_satoshis"),
        "total_fee_reliable": True,
        "txids": txids,
        "warnings": list(validation.get("warnings") or []),
        "validation": validation,
        "builder_version": BUILDER_VERSIONS[name],
        "dataset_run": {
            "dataset_rows_available": row_count,
            "rows_examined": row_count,
            "transactions_excluded": excluded,
            "exclusion_reasons": reasons,
            "exclusion_note": note,
            "transactions_selected": len(txids),
            "full_dataset": True,
            "dataset_scope": "full_historical_dataset_pool",
            "snapshot_id": snapshot_id,
            "capacity_limit": summary.get("capacity_limit"),
            "capacity_unit": summary.get("capacity_unit"),
        },
        "dataset_run_status": "full_dataset",
        "model": {
            "active_version": summary.get("model_version"),
            "model_role": summary.get("model_role"),
            "predictions_are_validated": False,
            "ranking_method": "unvalidated_legacy_hybrid_score" if name == "dependency_ml" else "not_used",
        },
        "runtime": {
            "graph_seconds": summary.get("graph_seconds"),
            "selection_seconds": summary.get("selection_seconds"),
            "score_seconds": summary.get("score_seconds"),
            "peak_memory_bytes": summary.get("peak_memory_bytes"),
        },
        "graph_version": summary.get("graph_version") or GRAPH_VERSION,
        "result_origin": "cached",
    }


def _validation_summary(name: str) -> dict[str, Any]:
    path = PROJECT_ROOT / "experiment_outputs" / "full_dataset_dashboard_audit" / "results.json"
    if not path.is_file():
        return {"status": None, "consensus_validation": False}
    body = json.loads(path.read_text(encoding="utf-8"))
    fresh = (body.get("fresh_validation") or {}).get(name) or {}
    summary = {
        "status": fresh.get("status"),
        "consensus_validation": False,
        "duplicate_count": fresh.get("duplicate_count"),
        "order_violation_count": fresh.get("order_violation_count"),
        "missing_in_snapshot_parent_count": fresh.get("missing_in_snapshot_parent_count"),
        "parent_after_child_count": fresh.get("parent_after_child_count"),
        "conflict_count": fresh.get("conflict_count"),
        "unique_txs_in_conflicts": fresh.get("unique_txs_in_conflicts"),
        "conflict_free": fresh.get("conflict_free"),
        "dependency_order_valid": fresh.get("dependency_order_valid"),
        "within_capacity": fresh.get("within_capacity"),
        "ancestor_inclusion_rate": fresh.get("ancestor_inclusion_rate"),
        "total_fee_satoshis": fresh.get("total_fee_satoshis"),
        "total_size": fresh.get("total_size"),
        "source_run_id": VERIFIED_RUNS[name],
    }
    if name == "miner":
        summary["warnings"] = [
            "Individual fee-rate selection ignores dependencies and conflicts. Validation failures are reported and were not repaired."
        ]
    return summary


def _verified_summaries() -> Optional[dict[str, dict[str, Any]]]:
    path = PROJECT_ROOT / "experiment_outputs" / "research_runs" / "runs.jsonl"
    if not path.is_file():
        return None
    found: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for name, run_id in VERIFIED_RUNS.items():
            if row.get("run_id") == run_id and row.get("builder") == name:
                found[name] = row
    if any(name not in found for name in ACTIVE_BUILDERS):
        return None
    return found


def _fees_match_database(database_path: Path, txids: dict[str, list[str]], runs: dict[str, dict[str, Any]]) -> bool:
    connection = sqlite3.connect(database_path)
    try:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(transactions)")}
        if "txhash" not in columns or "fee_satoshis" not in columns:
            return False
        for name, ids in txids.items():
            fee_sum = 0
            seen = 0
            for start in range(0, len(ids), 400):
                chunk = ids[start:start + 400]
                marks = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"SELECT txhash, fee_satoshis FROM transactions WHERE txhash IN ({marks})",
                    chunk,
                ).fetchall()
                seen += len(rows)
                fee_sum += sum(int(row[1]) for row in rows if row[1] is not None)
            if seen != len(ids):
                return False
            if fee_sum != int(float(runs[name]["total_fee_satoshis"])):
                return False
    finally:
        connection.close()
    return True


def _compact_result(name: str, payload: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    validation = payload.get("validation")
    if isinstance(validation, dict):
        validation = dict(validation)
        orders = validation.get("order_violations")
        if isinstance(orders, list):
            missing = sum(1 for row in orders if isinstance(row, dict) and row.get("missing") is True)
            validation["dependency_order_violation_count"] = len(orders) - missing
            validation["missing_ancestor_count"] = missing
            if len(orders) > 20:
                validation["order_violations_omitted"] = len(orders)
                validation.pop("order_violations", None)
        conflicts = validation.get("conflicts")
        if isinstance(conflicts, list):
            validation["conflict_count"] = len(conflicts)
            if validation.get("order_violations_omitted"):
                validation.pop("conflicts", None)
    return {
        "name": payload.get("name"),
        "builder": name,
        "builder_version": payload.get("builder_version") or BUILDER_VERSIONS[name],
        "status": payload.get("status"),
        "error": payload.get("error"),
        "snapshot_id": payload.get("snapshot_id"),
        "captured_at": payload.get("captured_at"),
        "capacity_limit": payload.get("capacity_limit"),
        "capacity_unit": payload.get("capacity_unit"),
        "txids": [str(item) for item in payload.get("txids") or []],
        "tx_count": payload.get("tx_count"),
        "total_fee_satoshis": payload.get("total_fee_satoshis"),
        "total_fee_reliable": payload.get("total_fee_reliable"),
        "total_size": payload.get("total_size"),
        "fill_pct": payload.get("fill_pct"),
        "dataset_run": payload.get("dataset_run"),
        "dataset_run_status": payload.get("dataset_run_status"),
        "validation": validation,
        "warnings": list(payload.get("warnings") or []),
        "duration_seconds": payload.get("duration_seconds"),
        "runtime": payload.get("runtime"),
        "model": payload.get("model"),
        "graph_version": payload.get("graph_version") or inputs.get("dependency_policy"),
        "result_saved_at": _now(),
    }


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
