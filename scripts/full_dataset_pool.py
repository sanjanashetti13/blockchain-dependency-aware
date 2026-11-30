"""Build on every imported historical row. Does not read the SQL file or port 8000."""

from __future__ import annotations

import json
import sys
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block
from data_contract import dependency_data_coverage
from dataset_import import DEFAULT_SQL, cache_paths, load_snapshot_frame
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from model_registry import describe_models, load_active_models


OUT = ROOT / "experiment_outputs" / "real_mempool_dataset"
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000}
LABEL = "Historical Dataset Pool — Not Live Mempool Data and Not Necessarily One Historical Snapshot"


def _builder_row(method: str, result: dict) -> dict:
    eligibility = result.get("eligibility") or {}
    validation = result.get("validation") or {}
    runtime = result.get("runtime") or {}
    size = result.get("total_size")
    return {
        "method": method,
        "status": result.get("status"),
        "optimal": False,
        "snapshot_transactions": eligibility.get("snapshot_transactions"),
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
        "label": LABEL,
    }


def main() -> None:
    database, _manifest = cache_paths()
    before_db = database.stat().st_size
    before_sql = DEFAULT_SQL.stat().st_size if DEFAULT_SQL.is_file() else None
    tracemalloc.start()
    frame, summary = load_snapshot_frame()
    if summary.get("load_limit") is not None:
        raise SystemExit("A row limit was applied to the full-pool load.")
    if int(summary["loaded_transactions"]) != int(summary["imported_transactions"]):
        raise SystemExit("Loaded count does not match the imported count.")
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    fee = select_dependency_fee_rate(frame, CAPACITY, graph)
    _regressor, ranker, calibrator, features = load_active_models()
    ml = build_dependency_aware_ai_block(
        frame,
        ranker,
        features,
        CAPACITY,
        calibrator=calibrator,
        model=describe_models(),
        graph=graph,
    )
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if database.stat().st_size != before_db:
        raise SystemExit("The SQLite cache changed size.")
    if before_sql is not None and DEFAULT_SQL.stat().st_size != before_sql:
        raise SystemExit("The SQL file changed size.")
    payload = {
        "label": LABEL,
        "scope": summary.get("scope"),
        "selection_method": summary.get("selection_method"),
        "imported_transactions": summary.get("imported_transactions"),
        "loaded_transactions": summary.get("loaded_transactions"),
        "load_limit": summary.get("load_limit"),
        "entry_time_min": summary.get("entry_time_min"),
        "entry_time_max": summary.get("entry_time_max"),
        "complete_inputs": coverage.get("transactions_with_complete_inputs"),
        "partial_inputs": coverage.get("transactions_with_partial_inputs"),
        "unavailable_inputs": coverage.get("transactions_with_unavailable_inputs"),
        "unresolved_references": coverage.get("unresolved_references"),
        "confirmed_external_parent_refs": summary.get("confirmed_external_parent_refs"),
        "unresolved_parent_refs": summary.get("unresolved_parent_refs"),
        "traced_peak_bytes": peak,
        "pathwidth_exact": "not_run",
        "live_requests": 0,
        "builders": [
            _builder_row("dependency_fee", fee),
            _builder_row("dependency_ml", ml),
        ],
        "note": "The full imported pool. Not a live mempool and not one historical instant. The exact solver was not run.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "full_pool_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "loaded": payload["loaded_transactions"],
        "eligible_fee": payload["builders"][0]["eligible_transactions"],
        "fee": payload["builders"][0]["total_fee_satoshis"],
        "ml_fee": payload["builders"][1]["total_fee_satoshis"],
        "complete": payload["complete_inputs"],
        "partial": payload["partial_inputs"],
        "unavailable": payload["unavailable_inputs"],
    }), flush=True)


if __name__ == "__main__":
    main()
