"""Run the four primary builders on an explicit earliest-row historical subset.

This does not replace experiment_outputs/real_mempool_dataset/full_pool_summary.json.
The subset is not the full imported pool and is not one historical mempool instant.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from config import BLOCK_SIZE_LIMIT, MODEL_FEATURES
from dataset_import import load_snapshot_frame
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate, select_optimized_from_miner
from model_registry import load_active_models

OUT = ROOT / "experiment_outputs" / "four_block_historical_subset" / "summary.json"
LIMIT = 500


def _public(result: dict) -> dict:
    seed = result.get("miner_seed") or {}
    validation = result.get("validation") or {}
    eligibility = result.get("eligibility") or {}
    model = result.get("model") or {}
    return {
        "status": result.get("status"),
        "optimal": False,
        "selected_transactions": len(result.get("txids") or []),
        "total_fee_satoshis": result.get("total_fee_satoshis"),
        "total_size": result.get("total_size"),
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "within_capacity": validation.get("within_capacity"),
        "eligible_transactions": eligibility.get("eligible_transactions"),
        "excluded_transactions": eligibility.get("excluded_transactions"),
        "exclusion_reasons": eligibility.get("exclusion_reasons"),
        "runtime_seconds": (result.get("runtime") or {}).get("total_seconds"),
        "peak_memory_bytes": (result.get("runtime") or {}).get("peak_memory_bytes"),
        "ranking_method": model.get("ranking_method"),
        "predictions_are_validated": model.get("predictions_are_validated"),
        "miner_seed_kept": len(seed.get("kept_txids") or []),
        "miner_seed_removed": len(seed.get("removed_txids") or []),
        "miner_seed_added": len(seed.get("added_txids") or []),
        "builder_version": result.get("builder_version"),
        "policy": result.get("policy"),
    }


def main() -> None:
    frame, manifest = load_snapshot_frame(limit=LIMIT)
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": BLOCK_SIZE_LIMIT}
    graph = build_dependency_graph(frame)
    miner = build_miner_block(frame, size_col="vsize_vb", block_size_limit=BLOCK_SIZE_LIMIT)
    miner_ids = [str(value) for value in miner["txid"].tolist()] if "txid" in miner.columns else []
    miner_validation = validate_candidate(frame, miner_ids, capacity, graph)
    optimized = select_optimized_from_miner(frame, capacity, miner_ids, graph=graph)
    fee = select_dependency_fee_rate(frame, capacity, graph=graph)
    ai_public: dict
    try:
        _regressor, ranker, calibrator, features = load_active_models()
        ai = build_dependency_aware_ai_block(
            frame,
            ranker,
            features,
            capacity,
            calibrator=calibrator,
            graph=graph,
        )
        ai_public = _public(ai)
    except FileNotFoundError as exc:
        ai_public = {
            "status": "unavailable",
            "error": str(exc),
            "ranking_method": "unvalidated_legacy_hybrid_score",
            "predictions_are_validated": False,
            "features": list(MODEL_FEATURES),
        }
    summary = {
        "label": "Explicit earliest-entry subset of the imported historical dataset. Not the full pool and not one mempool instant.",
        "load_limit": LIMIT,
        "loaded_transactions": int(len(frame)),
        "imported_transactions": manifest.get("imported_transactions") or manifest.get("row_count"),
        "capacity_limit": BLOCK_SIZE_LIMIT,
        "capacity_unit": "vB",
        "ml_fee_optimization_validated": False,
        "builders": {
            "miner": {
                "status": "invalid_selection" if miner_validation.get("status") != "pass" else "success",
                "optimal": False,
                "selected_transactions": len(miner_ids),
                "total_fee_satoshis": miner_validation.get("total_fee_satoshis"),
                "total_size": miner_validation.get("total_size"),
                "validation_status": miner_validation.get("status"),
                "dependency_order_valid": miner_validation.get("dependency_order_valid"),
                "conflict_free": miner_validation.get("conflict_free"),
                "within_capacity": miner_validation.get("within_capacity"),
                "ranking_method": "individual_fee_rate",
                "repaired": False,
            },
            "optimize": _public(optimized),
            "dependency_ml": ai_public,
            "dependency_fee": _public(fee),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(OUT)
    print(json.dumps({name: {k: row.get(k) for k in ("status", "selected_transactions", "total_fee_satoshis", "validation_status")} for name, row in summary["builders"].items()}, indent=2))


if __name__ == "__main__":
    main()
