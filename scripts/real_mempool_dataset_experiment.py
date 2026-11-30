"""Bounded comparisons on the local SQL mempool dump.

Reads MemoryPool.sql and writes only under experiment_outputs/real_mempool_dataset.
Does not call port 8000 and does not modify the SQL file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_contract import dependency_data_coverage
from dataset_import import DEFAULT_SQL, import_sql, load_snapshot_frame
from dck_pathwidth import select_pathwidth_exact
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from synthetic_mempool import best_fee_by_enumeration


OUT = ROOT / "experiment_outputs" / "real_mempool_dataset"
FORBIDDEN = ROOT / "experiment_outputs" / "scalability_primary" / "rows.jsonl"
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000}


def _coverage(frame) -> dict:
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    return {
        "complete": coverage.get("transactions_with_complete_inputs"),
        "partial": coverage.get("transactions_with_partial_inputs"),
        "unavailable": coverage.get("transactions_with_unavailable_inputs"),
        "unresolved_references": coverage.get("unresolved_references"),
        "graph": graph,
        "coverage": coverage,
    }


def _fee_row(dataset_id: str, frame, prepared: dict) -> dict:
    result = select_dependency_fee_rate(frame, CAPACITY, prepared["graph"])
    eligibility = result.get("eligibility") or {}
    validation = result.get("validation") or {}
    runtime = result.get("runtime") or {}
    size = result.get("total_size")
    return {
        "dataset_id": dataset_id,
        "method": "dependency_fee",
        "status": result.get("status"),
        "optimal": False,
        "eligible_transactions": eligibility.get("eligible_transactions"),
        "excluded_transactions": eligibility.get("excluded_transactions"),
        "exclusion_reasons": eligibility.get("exclusion_reasons"),
        "selected_transactions": eligibility.get("selected_transactions"),
        "total_fee_satoshis": result.get("total_fee_satoshis"),
        "total_size": size,
        "utilization": None if size is None else float(size) / 1_000_000,
        "runtime_seconds": runtime.get("total_seconds"),
        "peak_memory_bytes": runtime.get("peak_memory_bytes"),
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
    }


def main() -> None:
    if not DEFAULT_SQL.is_file():
        raise SystemExit("MemoryPool.sql is missing.")
    if not FORBIDDEN.is_file():
        raise SystemExit("Refusing to run because the scalability rows file is missing.")
    before = FORBIDDEN.read_bytes()
    source_before = DEFAULT_SQL.stat().st_size
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    datasets = []
    for name, count in (("fixture", 12), ("bounded", 2000)):
        directory = OUT / name
        manifest = import_sql(DEFAULT_SQL, directory, limit=count)
        frame, summary = load_snapshot_frame(directory, imported_limit=count)
        prepared = _coverage(frame)
        dataset_id = f"real-mempool-first-inserts-{count}"
        datasets.append({
            "dataset_id": dataset_id,
            "loaded_transactions": int(len(frame)),
            "imported_transactions": manifest.get("imported_transactions"),
            "duplicate_txhash": manifest.get("duplicate_txhash"),
            "fee_rejected": manifest.get("fee_rejected"),
            "entry_time_min": summary.get("entry_time_min"),
            "entry_time_max": summary.get("entry_time_max"),
            "scope": "First INSERT statements in MemoryPool.sql. The file is not in entry-time order, and it has no removal time, so this is not a mempool at one instant.",
            "complete_inputs": prepared["complete"],
            "partial_inputs": prepared["partial"],
            "unavailable_inputs": prepared["unavailable"],
            "unresolved_references": prepared["unresolved_references"],
            "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
        })
        rows.append(_fee_row(dataset_id, frame, prepared))
        if count <= 16:
            enumerated = best_fee_by_enumeration(frame, 1_000_000)
            rows.append({
                "dataset_id": dataset_id,
                "method": "enumeration",
                "status": "success",
                "optimal": True,
                "eligible_transactions": enumerated.get("eligible_transactions"),
                "selected_transactions": len(enumerated.get("optimal_txids") or []),
                "total_fee_satoshis": enumerated.get("optimal_fee_satoshis"),
                "note": "Brute-force optimum on this prefix only.",
                "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
            })
            exact = select_pathwidth_exact(frame, CAPACITY, prepared["graph"], time_limit_seconds=5)
            rows.append({
                "dataset_id": dataset_id,
                "method": "pathwidth_exact",
                "status": exact.get("status"),
                "optimal": bool(exact.get("optimal")),
                "exactness": exact.get("exactness"),
                "selected_transactions": len(exact.get("txids") or []) if exact.get("status") == "success" else None,
                "total_fee_satoshis": exact.get("total_fee_satoshis"),
                "pathwidth": (exact.get("decomposition") or {}).get("width"),
                "dp_state_count": (exact.get("runtime") or {}).get("state_count"),
                "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
            })
        else:
            rows.append({
                "dataset_id": dataset_id,
                "method": "pathwidth_exact",
                "status": "not_run",
                "optimal": False,
                "exactness": "not_run",
                "total_fee_satoshis": None,
                "selected_transactions": None,
                "note": "Not run above 16 transactions in this experiment. Absence of a result is not an optimal fee.",
                "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
            })
        try:
            from block_builder import build_dependency_aware_ai_block
            from model_registry import describe_models, load_active_models

            _regressor, ranker, calibrator, features = load_active_models()
            scored = build_dependency_aware_ai_block(
                frame,
                ranker,
                features,
                CAPACITY,
                calibrator=calibrator,
                model=describe_models(),
                graph=prepared["graph"],
            )
            eligibility = scored.get("eligibility") or {}
            validation = scored.get("validation") or {}
            rows.append({
                "dataset_id": dataset_id,
                "method": "dependency_ml",
                "status": scored.get("status"),
                "optimal": False,
                "eligible_transactions": eligibility.get("eligible_transactions"),
                "selected_transactions": eligibility.get("selected_transactions"),
                "total_fee_satoshis": scored.get("total_fee_satoshis"),
                "total_size": scored.get("total_size"),
                "validation_status": validation.get("status"),
                "runtime_seconds": (scored.get("runtime") or {}).get("total_seconds"),
                "note": "Active model features derived from fee, serialized size, weight, and entry time. predictions_are_validated is false.",
                "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
            })
        except Exception as exc:
            rows.append({
                "dataset_id": dataset_id,
                "method": "dependency_ml",
                "status": "failed",
                "optimal": False,
                "total_fee_satoshis": None,
                "note": str(exc),
                "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
            })
        print(dataset_id, "loaded", len(frame), "complete", prepared["complete"], flush=True)
    (OUT / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (OUT / "datasets.json").write_text(json.dumps(datasets, indent=2), encoding="utf-8")
    summary = {
        "label": "Historical Dataset — Not Live Bitcoin Mempool Data",
        "source_bytes": source_before,
        "datasets": datasets,
        "rows": len(rows),
        "note": "Entry-time prefixes of the SQL dump. Not a live mempool and not one reconstructed historical instant.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if FORBIDDEN.read_bytes() != before or DEFAULT_SQL.stat().st_size != source_before:
        raise SystemExit("A preserved file changed size.")
    print(json.dumps({"datasets": len(datasets), "rows": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
