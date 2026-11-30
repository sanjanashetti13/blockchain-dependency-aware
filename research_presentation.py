"""Read-only view of the recorded ablation and phase-2 trade-off results.

This module does not run builders and does not rewrite experiment files.
"""

from __future__ import annotations

import json
from typing import Any

from config import PROJECT_ROOT
from tradeoff_analysis import ABLATION_SUMMARY, PHASE2_ROWS, _answers, ablation_check, build_catalog, load_jsonl

HELD_OUT_SUMMARY = PROJECT_ROOT / "experiment_outputs" / "fee_objective_experiment" / "summary.json"


def held_out_summary(path=HELD_OUT_SUMMARY) -> dict[str, Any]:
    """Read the saved held-out summary. This does not rewrite the file."""
    if not path.is_file():
        return {"available": False, "reason": "The held-out summary file is not present."}
    stored = json.loads(path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "source": "experiment_outputs/fee_objective_experiment/summary.json",
        "experiment": stored.get("experiment"),
        "capacity_vb": stored.get("capacity_vb"),
        "cells": stored.get("cells"),
        "plans": stored.get("plans"),
        "sizes": stored.get("sizes"),
        "held_out_seeds": stored.get("held_out_seeds"),
        "model_version": stored.get("model_version"),
        "promote_to_production": stored.get("promote_to_production"),
        "promoted_variant": stored.get("promoted_variant"),
        "reason": stored.get("reason"),
        "dataset_note": stored.get("dataset_note"),
        "counts_versus_ancestor": stored.get("counts_versus_ancestor") or {},
        "objective": stored.get("objective"),
    }


def present(rows_path=PHASE2_ROWS, ablation_path=ABLATION_SUMMARY, held_out_path=HELD_OUT_SUMMARY) -> dict[str, Any]:
    rows = load_jsonl(rows_path)
    ablation = ablation_check(ablation_path)
    catalog = build_catalog(rows, ablation)
    completed = next((row for row in rows if row.get("status") == "completed"), {})
    ablation_model = None
    if ablation_path.is_file():
        stored = json.loads(ablation_path.read_text(encoding="utf-8"))
        ablation_model = (stored.get("model") or {}).get("active_version")
    return {
        "available": bool(catalog["groups"]),
        "dataset_type": catalog["dataset_type"],
        "dataset_note": catalog["dataset_note"],
        "independent_of_dashboard_dataset": True,
        "source_rows": "experiment_outputs/scalability_phase2/rows.jsonl",
        "ablation_source": "experiment_outputs/ml_ablation/summary.json",
        "tradeoff_report": "experiment_outputs/tradeoff_analysis/REPORT.md",
        "phase2_capacity_note": "Phase-2 scalability and its trade-off table use a 50,000 vB capacity. They are not the 1,000,000 vB Scalability Benchmark grid.",
        "held_out": held_out_summary(held_out_path),
        "aggregation": catalog["aggregation"],
        "memory": catalog["memory"],
        "throughput_note": "Local builder throughput is selected transactions divided by construction time on this machine. It is not Bitcoin network TPS.",
        "completed_cells": catalog["completed_cells"],
        "failed_cells": catalog["failed_cells"],
        "not_run": catalog["not_run"],
        "experiment_id": completed.get("experiment_id"),
        "model_version": completed.get("model_version"),
        "ablation_model_version": ablation_model,
        "capacity_vb": completed.get("capacity_vb"),
        "groups": catalog["groups"],
        "ablation": {
            "available": bool(ablation.get("available")),
            "pool_size": ablation.get("pool_size"),
            "seeds": ablation.get("seeds"),
            "capacity_vb": ablation.get("capacity_vb"),
            "note": ablation.get("note"),
            "cells": ablation.get("cells_detail") or [],
        },
        "answers": _answers(catalog),
    }
