"""Scalability evaluation. Realistic files are audited separately from synthetic stress.

The historical parquet and SQL prefix are not one mempool instant. Sipa dumps
are not in this workspace, so their saved pilot is not rerun. Synthetic timings
are labeled and are not mempool throughput.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import pandas as pd
import pyarrow.parquet as pq
import tracemalloc

from config import BLOCK_SIZE_LIMIT, PREPROCESS_PARQUET_COLUMNS
from data_contract import dependency_data_coverage
from dataset_import import input_refs_for_row
from dependency_graph import build_dependency_graph
from exact_label_dataset import _enumerate, _relations
from strategy_comparison import evaluate_snapshot, snapshots as task14_snapshots
from experiments.ml_guidance.guidance import ARTIFACT_DIR, load_bundle
from model_registry import load_active_models
from sipa_mempool import load_first_snapshot

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "experiment_outputs" / "scalability_evaluation" / "summary.json"
PARQUET_PATH = ROOT / "datasets" / "seed_mempool_1m.parquet"
HISTORICAL_12 = ROOT / "experiment_outputs" / "real_mempool_dataset" / "fixture"
HISTORICAL_2000 = ROOT / "experiment_outputs" / "real_mempool_dataset" / "bounded"
SIPA_SUMMARY = ROOT / "experiment_outputs" / "real_mempool_pilot" / "summary.json"
STRESS_SIZES = (8, 15, 50, 200)


def _sipa_files() -> list[str]:
    found = []
    for pattern in ("*.dat", "*.dat.xz"):
        found.extend(str(path) for path in ROOT.rglob(pattern))
    return found


def audit_parquet() -> dict[str, Any]:
    schema = pq.read_schema(PARQUET_PATH)
    metadata = pq.ParquetFile(PARQUET_PATH).metadata
    sample = pq.ParquetFile(PARQUET_PATH).read_row_group(0, columns=[name for name in PREPROCESS_PARQUET_COLUMNS if name in schema.names]).to_pandas()
    missing = {column: int(sample[column].isna().sum()) for column in sample.columns}
    return {
        "path": str(PARQUET_PATH),
        "bytes": PARQUET_PATH.stat().st_size,
        "rows": int(metadata.num_rows),
        "columns": list(schema.names),
        "kind": "time_ordered_historical_extract",
        "simultaneous_mempool": False,
        "dependency_columns": [name for name in schema.names if "input" in name or "parent" in name or "vin" in name],
        "sample_rows": int(len(sample)),
        "sample_missing_counts": missing,
        "provenance": "datasets/seed_mempool_1m.meta.json records n=1000000. Columns include found_at and mined_at and no input references.",
    }


def _sql_quality(directory: Path, limit: int) -> dict[str, Any]:
    database = directory / f"mempool.limit{limit}.sqlite"
    connection = sqlite3.connect(database)
    try:
        count, null_fee, null_vsize, duplicate_groups = connection.execute(
            """
            SELECT COUNT(*),
                   SUM(CASE WHEN fee_satoshis IS NULL THEN 1 ELSE 0 END),
                   SUM(CASE WHEN vsize IS NULL OR vsize <= 0 THEN 1 ELSE 0 END),
                   (SELECT COUNT(*) FROM (
                        SELECT txhash FROM transactions GROUP BY txhash HAVING COUNT(*) > 1
                   ))
            FROM transactions
            """
        ).fetchone()
    finally:
        connection.close()
    return {
        "database": str(database),
        "rows": int(count),
        "null_fees": int(null_fee or 0),
        "unreliable_sizes": int(null_vsize or 0),
        "duplicate_txid_groups": int(duplicate_groups or 0),
    }


def _historical_frame(directory: Path, limit: int) -> pd.DataFrame:
    """Read a limit-only SQLite cache.

    ``load_snapshot_frame`` asks for an unlimited ``mempool.sqlite`` in the
    same directory. These caches only have ``mempool.limitN.sqlite``.
    """
    database = directory / f"mempool.limit{limit}.sqlite"
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    try:
        rows = list(connection.execute("SELECT * FROM transactions ORDER BY time_unix, txhash"))
    finally:
        connection.close()
    present = {str(row["txhash"]) for row in rows}
    records = []
    for row in rows:
        refs, ref_note = input_refs_for_row(row["vin_json"], row["depends_json"], present)
        fee = row["fee_satoshis"]
        vsize = row["vsize"]
        reliable_size = isinstance(vsize, int) and vsize > 0
        serialized = row["serialized_size"]
        found_at = None if row["time_unix"] is None else pd.Timestamp(int(row["time_unix"]), unit="s", tz="UTC").isoformat()
        records.append({
            "txid": row["txhash"],
            "fee": None if fee is None else int(fee),
            "fee_rate": None if fee is None or not reliable_size else int(fee) / int(vsize),
            "fee_rate_basis": "sat_per_vb",
            "size": None if serialized is None or int(serialized) <= 0 else int(serialized),
            "vsize": vsize,
            "vsize_vb": float(vsize) if reliable_size else None,
            "vsize_reliable": reliable_size,
            "weight": row["weight"],
            "weight_from_api": row["weight"] is not None,
            "found_at": found_at,
            "input_refs": refs,
            "input_ref_note": ref_note,
            "data_source": "historical_dataset",
        })
    return pd.DataFrame.from_records(records)


def audit_historical() -> dict[str, Any]:
    frame = _historical_frame(HISTORICAL_12, 12)
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    return {
        "kind": "historical_sql_prefix",
        "simultaneous_mempool": False,
        "limit_12": {
            "manifest": {
                key: json.loads((HISTORICAL_12 / "manifest.limit12.json").read_text(encoding="utf-8")).get(key)
                for key in ("dataset_name", "label", "entry_time_min", "entry_time_max", "snapshot_reconstruction")
            },
            "transactions": int(len(frame)),
            "unique_txids": int(frame["txid"].nunique()),
            "duplicate_rows": int(frame["txid"].duplicated().sum()),
            "edges": len(graph.get("edges") or []),
            "conflicts": len(graph.get("conflicts") or []),
            "issues": graph.get("issues") or [],
            "coverage": {
                "complete": coverage.get("transactions_with_complete_inputs"),
                "partial": coverage.get("transactions_with_partial_inputs"),
                "unavailable": coverage.get("transactions_with_unavailable_inputs"),
                "known_parent_child_edges": coverage.get("known_parent_child_edges"),
                "unresolved_references": coverage.get("unresolved_references"),
                "conflict_groups": coverage.get("conflict_groups"),
                "reliable_dependency_selection_possible": coverage.get("reliable_dependency_selection_possible"),
                "limitation": coverage.get("limitation"),
            },
            "sql": _sql_quality(HISTORICAL_12, 12),
        },
        "limit_2000_manifest_and_sql": {
            "manifest_scope": json.loads((HISTORICAL_2000 / "manifest.limit2000.json").read_text(encoding="utf-8")).get("snapshot_reconstruction"),
            "sql": _sql_quality(HISTORICAL_2000, 2000),
        },
    }


def _stress_snapshot(n: int, seed: int, structure: str) -> dict[str, Any]:
    from synthetic_mempool import generate_synthetic_mempool

    options = {
        "independent": dict(max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0),
        "chain": dict(max_depth=100000, fanout=1, independent_fraction=0.0, conflict_rate=0.0),
    }[structure]
    frame, truth = generate_synthetic_mempool(
        n, seed, capacity_vb=BLOCK_SIZE_LIMIT, fee_low=3, fee_high=30, vsize_low=2, vsize_high=4, **options,
    )
    from strategy_comparison import _fingerprint

    return {
        "name": f"synthetic-{structure}-n{n}",
        "frame": frame,
        "capacity_vb": BLOCK_SIZE_LIMIT,
        "fingerprint": _fingerprint(frame),
        "role": "synthetic_stress",
        "generator": {"seed": seed, "n": n, "structure": structure, "capacity_vb": BLOCK_SIZE_LIMIT, **options},
        "edges": len(truth["edges"]),
        "conflict_groups": len(truth["conflicts"]),
    }


def _stage_profile(frame: pd.DataFrame) -> dict[str, Any]:
    """One ordinary-call profile. These numbers are not the repetition medians."""
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": BLOCK_SIZE_LIMIT}
    tracemalloc.start()
    started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - started
    _current, graph_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    from dck_pathwidth import select_pathwidth_exact
    from dependency_selector import select_dependency_fee_rate
    from block_builder import build_miner_block
    from candidate_validation import validate_candidate

    started = perf_counter()
    exact = select_pathwidth_exact(frame, capacity, graph)
    exact_seconds = perf_counter() - started
    tracemalloc.start()
    started = perf_counter()
    ancestor = select_dependency_fee_rate(frame, capacity, graph)
    ancestor_seconds = perf_counter() - started
    _current, ancestor_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    started = perf_counter()
    miner = build_miner_block(frame, fee_col="fee_rate", size_col="vsize_vb", block_size_limit=BLOCK_SIZE_LIMIT)
    miner_seconds = perf_counter() - started
    started = perf_counter()
    validation = validate_candidate(frame, miner["txid"].astype(str).tolist(), capacity, graph)
    validation_seconds = perf_counter() - started
    started = perf_counter()
    encoded = json.dumps({"txids": ancestor.get("txids"), "fee": ancestor.get("total_fee_satoshis")}, default=str)
    serialize_seconds = perf_counter() - started
    runtime = exact.get("runtime") or {}
    return {
        "transactions": int(len(frame)),
        "graph_seconds": graph_seconds,
        "graph_tracemalloc_peak_bytes": int(graph_peak),
        "ancestor_selection_seconds": ancestor_seconds,
        "ancestor_tracemalloc_peak_bytes": int(ancestor_peak),
        "miner_fill_seconds": miner_seconds,
        "miner_validation_seconds": validation_seconds,
        "miner_validation_status": validation.get("status"),
        "result_serialization_seconds": serialize_seconds,
        "serialized_bytes": len(encoded),
        "exact_call_seconds": exact_seconds,
        "exactness": exact.get("exactness"),
        "exact_reason": exact.get("reason"),
        "decomposition_seconds": runtime.get("decomposition_seconds"),
        "dp_seconds": runtime.get("dp_seconds"),
        "note": "Single calls with tracemalloc on two stages. Do not compare these with the warm medians.",
    }


def _enumerate_if_small(snapshot: dict[str, Any], exact_fee: Optional[float]) -> Optional[dict[str, Any]]:
    if len(snapshot["frame"]) > 8:
        return None
    rows, conflicts = _relations(snapshot["frame"])
    fee, optima = _enumerate(rows, conflicts, int(snapshot["capacity_vb"]))
    return {
        "enumerated_fee": int(fee),
        "optimal_solution_count": len(optima),
        "solver_returned_exact_fee": exact_fee is not None,
        "matches_exact_fee": exact_fee is not None and int(fee) == int(exact_fee),
        "note": "Enumeration is an independent check for this small synthetic pool. It is not a fee for a larger unsolved pool.",
    }


def run_evaluation(repetitions: int = 3) -> dict[str, Any]:
    parquet_audit = audit_parquet()
    historical = audit_historical()
    loaded = perf_counter()
    legacy = load_active_models()
    model_load_seconds = perf_counter() - loaded
    guidance = load_bundle(ARTIFACT_DIR / "model.joblib")
    from strategy_comparison import _training_bounds

    bounds = _training_bounds()
    historical_frame = _historical_frame(HISTORICAL_12, 12)
    from strategy_comparison import _fingerprint

    historical_snapshot = {
        "name": "historical-sql-prefix-12",
        "frame": historical_frame,
        "capacity_vb": BLOCK_SIZE_LIMIT,
        "fingerprint": _fingerprint(historical_frame),
        "role": "historical_prefix_not_a_simultaneous_mempool",
        "generator": {"source": str(HISTORICAL_12), "limit": 12},
        "edges": historical["limit_12"]["edges"],
        "conflict_groups": historical["limit_12"]["conflicts"],
    }
    sipa_results = []
    for path in sorted(ROOT.glob("data/sipa_mempool/*.dat.xz")):
        parse_started = perf_counter()
        rows, report = load_first_snapshot(path)
        parse_seconds = perf_counter() - parse_started
        frame = pd.DataFrame(rows)
        snapshot = {
            "name": path.name,
            "frame": frame,
            "capacity_vb": BLOCK_SIZE_LIMIT,
            "fingerprint": _fingerprint(frame),
            "role": "sipa_simultaneous_mempool_snapshot",
            "generator": {"source_file": str(path), "parser": report.get("parser_version")},
            "edges": report.get("parent_edges_in_dump"),
            "conflict_groups": 0,
        }
        measured = evaluate_snapshot(
            snapshot, repetitions=repetitions, legacy_models=legacy, guidance=guidance, bounds=bounds,
        )
        measured["parse_seconds"] = parse_seconds
        measured["sipa_report"] = report
        measured["brute_force"] = None
        sipa_results.append(measured)
    historical_result = evaluate_snapshot(
        historical_snapshot, repetitions=1, legacy_models=legacy, guidance=guidance, bounds=bounds,
    )
    stress = []
    for structure in ("independent", "chain"):
        for size in STRESS_SIZES:
            snapshot = _stress_snapshot(size, 81000 + size, structure)
            measured = evaluate_snapshot(
                snapshot, repetitions=repetitions, legacy_models=legacy, guidance=guidance, bounds=bounds,
            )
            exact = next(item for item in measured["methods"] if item["method"] == "pathwidth_exact")
            measured["brute_force"] = _enumerate_if_small(snapshot, exact.get("valid_fee_satoshis"))
            measured["transactions_per_warm_second"] = {
                item["method"]: None if not item.get("wall_seconds_median") else float(size) / float(item["wall_seconds_median"])
                for item in measured["methods"]
            }
            stress.append(measured)
    profile_snapshot = _stress_snapshot(50, 81050, "independent")
    profile = _stage_profile(profile_snapshot["frame"])
    pilot = json.loads(SIPA_SUMMARY.read_text(encoding="utf-8")) if SIPA_SUMMARY.is_file() else None
    return {
        "measurement": "newly_executed_audit_and_synthetic_stress",
        "realistic_simultaneous_snapshot_available": bool(sipa_results),
        "sipa_dump_files_present": _sipa_files(),
        "sipa_snapshots": sipa_results,
        "saved_sipa_pilot": {
            "path": str(SIPA_SUMMARY),
            "present": pilot is not None,
            "reason": "Included only as the earlier saved pilot. The numbers in sipa_snapshots are the new run.",
        },
        "parquet": parquet_audit,
        "historical_sql": historical,
        "capacity_vb": BLOCK_SIZE_LIMIT,
        "capacity_note": "1,000,000 vB is this project's experimental cap. Prototype checks are not Bitcoin consensus validation.",
        "legacy_model_load_seconds": model_load_seconds,
        "historical_prefix_run": historical_result,
        "synthetic_stress": stress,
        "stage_profile_n50_independent": profile,
        "task14_snapshot_names": [item["name"] for item in task14_snapshots()],
        "repetitions": repetitions,
    }


def main() -> None:
    summary = run_evaluation()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    brief = []
    for row in summary["synthetic_stress"]:
        exact = next(item for item in row["methods"] if item["method"] == "pathwidth_exact")
        ancestor = next(item for item in row["methods"] if item["method"] == "ancestor_fee_rate")
        brief.append({
            "name": row["name"],
            "exactness": exact["exactness"],
            "ancestor_fee": ancestor["valid_fee_satoshis"],
            "ancestor_wall": ancestor["wall_seconds_median"],
            "exact_wall": exact["wall_seconds_median"],
        })
    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "parquet_rows": summary["parquet"]["rows"],
        "sipa_files": summary["sipa_dump_files_present"],
        "stress": brief,
        "profile_exactness": summary["stage_profile_n50_independent"]["exactness"],
        "sipa": [row["name"] for row in summary["sipa_snapshots"]],
    }, indent=2))


if __name__ == "__main__":
    main()
