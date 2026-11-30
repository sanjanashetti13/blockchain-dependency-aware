"""Time disjoint-parent aggregation and the single-pass graph build.

Untraced repetitions are the timing record. A discarded warm-up call is not
included. Local search is measured separately and is not part of the
construction speedup.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from fee_local_search import select_fee_improving_local_search
from strategy_comparison import _capacity, _fingerprint, valid_revenue

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "experiment_outputs" / "overlapping_ancestor"
REFERENCE_PATH = ROOT / "experiment_outputs" / "ancestor_graph_selection" / "reference_selections.json"
BEFORE_PATH = OUTPUT_DIR / "before.json"
REPETITIONS = 5
SIPA_SEARCH_REPETITIONS = 3


def _spread(values: list[Optional[float]]) -> dict[str, Optional[float]]:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return {"median": None, "min": None, "max": None, "count": 0}
    numbers.sort()
    middle = numbers[len(numbers) // 2]
    return {"median": middle, "min": numbers[0], "max": numbers[-1], "count": len(numbers)}


def _txid_sha256(txids: list[str]) -> str:
    return hashlib.sha256("\n".join(txids).encode()).hexdigest()


def _ancestor_once(frame: pd.DataFrame, capacity: dict[str, Any]) -> dict[str, Any]:
    result = select_dependency_fee_rate(frame, capacity, trace_memory=False)
    runtime = result.get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    validation = result.get("validation") or {}
    sections = getattr(build_dependency_graph, "last_sections", {}) or {}
    txids = list(result.get("txids") or [])
    return {
        "valid_fee": valid_revenue(validation),
        "validity": validation.get("status"),
        "selected_count": len(txids),
        "selected_size": validation.get("total_size"),
        "txid_sha256": _txid_sha256(txids),
        "total_seconds": runtime.get("total_seconds"),
        "graph_seconds": runtime.get("graph_seconds"),
        "coverage_seconds": runtime.get("coverage_seconds"),
        "normalization_seconds": runtime.get("normalization_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "final_order_seconds": runtime.get("final_order_seconds"),
        "init_seconds": detail.get("init_seconds"),
        "prescan_seconds": detail.get("prescan_seconds"),
        "evaluate_seconds": detail.get("evaluate_seconds"),
        "heap_seconds": detail.get("heap_seconds"),
        "tail_seconds": detail.get("tail_seconds"),
        "tail_transactions": detail.get("tail_transactions"),
        "tail_conflicts": detail.get("tail_conflicts"),
        "closure_member_visits": detail.get("closure_member_visits"),
        "aggregation_fallbacks": detail.get("aggregation_fallbacks"),
        "disjoint_parent_packages": detail.get("disjoint_parent_packages"),
        "aggregation": detail.get("aggregation"),
        "input_records": sections.get("input_records"),
        "input_rows": sections.get("input_rows"),
        "dependency_report_seconds": sections.get("dependency_report_seconds"),
        "link_seconds": sections.get("link_seconds"),
        "ancestor_index_seconds": sections.get("ancestor_index_seconds"),
        "finalize_seconds": sections.get("finalize_seconds"),
    }


def _deadline(median: Optional[float], limit: float) -> dict[str, Any]:
    met = median is not None and median <= limit
    return {
        "budget_seconds": limit,
        "median_seconds": median,
        "valid_block_when_deadline_expires": met,
        "reason": (
            "The median untraced call returns a validated block at or before this budget."
            if met
            else "The selector returns its validated block only after the full call. The median call is still running when this budget expires, so no validated block is available."
        ),
    }


def measure_ancestor(frame: pd.DataFrame, capacity: dict[str, Any], repetitions: int) -> dict[str, Any]:
    _ancestor_once(frame, capacity)
    runs = [_ancestor_once(frame, capacity) for _ in range(repetitions)]
    summary: dict[str, Any] = {
        "repetitions": repetitions,
        "warmup_excluded": True,
        "trace_memory": False,
        "valid_fee": _spread([run["valid_fee"] for run in runs]),
        "selected_count": _spread([run["selected_count"] for run in runs]),
        "selected_size": _spread([run["selected_size"] for run in runs]),
        "validity": sorted({str(run["validity"]) for run in runs}),
        "txid_sha256": runs[0]["txid_sha256"],
        "txid_sha256_stable": all(run["txid_sha256"] == runs[0]["txid_sha256"] for run in runs),
        "tail_conflicts": _spread([run["tail_conflicts"] for run in runs]),
        "closure_member_visits": _spread([run["closure_member_visits"] for run in runs]),
        "aggregation_fallbacks": _spread([run["aggregation_fallbacks"] for run in runs]),
        "disjoint_parent_packages": _spread([run["disjoint_parent_packages"] for run in runs]),
        "aggregation": sorted({str(run["aggregation"]) for run in runs}),
        "input_records": runs[0]["input_records"],
        "input_rows": runs[0]["input_rows"],
    }
    numeric = (
        "total_seconds",
        "graph_seconds",
        "coverage_seconds",
        "normalization_seconds",
        "eligibility_seconds",
        "selection_seconds",
        "validation_seconds",
        "final_order_seconds",
        "init_seconds",
        "prescan_seconds",
        "evaluate_seconds",
        "heap_seconds",
        "tail_seconds",
        "dependency_report_seconds",
        "link_seconds",
        "ancestor_index_seconds",
        "finalize_seconds",
    )
    for key in numeric:
        summary[key] = _spread([run[key] for run in runs])
    summary["end_to_end_100ms"] = _deadline(summary["total_seconds"]["median"], 0.1)
    summary["end_to_end_1s"] = _deadline(summary["total_seconds"]["median"], 1.0)
    return summary


def _search_once(frame: pd.DataFrame, capacity: dict[str, Any], budget: Optional[float]) -> dict[str, Any]:
    result = select_fee_improving_local_search(
        frame,
        capacity,
        runtime_budget_seconds=8.0 if budget is None else budget,
    )
    validation = result.get("validation") or {}
    runtime = result.get("runtime") or {}
    return {
        "valid_fee": valid_revenue(validation),
        "validity": validation.get("status"),
        "selected_count": len(result.get("txids") or []),
        "ancestor_seconds": runtime.get("baseline_seconds"),
        "search_seconds": runtime.get("search_seconds"),
        "total_seconds": runtime.get("total_seconds"),
        "accepted": (result.get("search") or {}).get("accepted_improvements"),
    }


def measure_search(frame: pd.DataFrame, capacity: dict[str, Any], repetitions: int) -> list[dict[str, Any]]:
    rows = []
    for name, budget in (("100ms", 0.1), ("1s", 1.0), ("unrestricted_diagnostic", None)):
        _search_once(frame, capacity, budget)
        runs = [_search_once(frame, capacity, budget) for _ in range(repetitions)]
        total = _spread([run["total_seconds"] for run in runs])
        rows.append({
            "budget": name,
            "budget_definition": (
                "search_allowance_after_ancestor_construction"
                if budget is not None
                else "selector_default_8s_search_allowance"
            ),
            "repetitions": repetitions,
            "valid_fee": _spread([run["valid_fee"] for run in runs]),
            "selected_count": _spread([run["selected_count"] for run in runs]),
            "ancestor_seconds": _spread([run["ancestor_seconds"] for run in runs]),
            "search_seconds": _spread([run["search_seconds"] for run in runs]),
            "total_seconds": total,
            "accepted": _spread([run["accepted"] for run in runs]),
            "validity": sorted({str(run["validity"]) for run in runs}),
            "end_to_end_budget_met": None if budget is None else bool(total["median"] is not None and total["median"] <= budget),
            "valid_block_when_deadline_expires": None if budget is None else bool(total["median"] is not None and total["median"] <= budget),
        })
    return rows


def load_cases() -> list[dict[str, Any]]:
    from experiments.ml_local_search.run import training_instances
    from sipa_mempool import load_first_snapshot

    cases = []
    for item in training_instances():
        if item["split"] != "test":
            continue
        cases.append({
            "instance_id": item["instance_id"],
            "role": "held_out_synthetic",
            "frame": item["frame"],
            "capacity": item["capacity"],
            "fingerprint": item["fingerprint"],
            "repetitions": REPETITIONS,
            "search_repetitions": REPETITIONS,
        })
    for path in sorted(ROOT.glob("data/sipa_mempool/*.dat.xz")):
        rows, report = load_first_snapshot(path)
        frame = pd.DataFrame(rows)
        cases.append({
            "instance_id": path.name,
            "role": "historical_sipa_snapshot",
            "frame": frame,
            "capacity": 1_000_000,
            "fingerprint": _fingerprint(frame),
            "repetitions": REPETITIONS,
            "search_repetitions": SIPA_SEARCH_REPETITIONS,
            "transactions": len(rows),
            "snapshot_time_utc": report.get("snapshot_time_utc"),
            "source_sha256": report.get("sha256"),
            "conflict_note": report.get("conflict_note"),
        })
    return cases


def _reference_index() -> dict[str, dict[str, Any]]:
    if not REFERENCE_PATH.exists():
        return {}
    rows = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    return {row["instance_id"]: row for row in rows}


def run_measurements() -> dict[str, Any]:
    reference = _reference_index()
    records = []
    for case in load_cases():
        capacity = _capacity(case["capacity"])
        ancestor = measure_ancestor(case["frame"], capacity, case["repetitions"])
        expected = reference.get(case["instance_id"])
        ancestor["matches_reference_fee"] = None if expected is None else ancestor["valid_fee"]["median"] == expected["fee"]
        ancestor["matches_reference_txid_sha256"] = None if expected is None else ancestor["txid_sha256"] == expected["txid_sha256"]
        ancestor["matches_reference_count"] = None if expected is None else ancestor["selected_count"]["median"] == expected["count"]
        ancestor["matches_reference_size"] = None if expected is None else ancestor["selected_size"]["median"] == expected["size"]
        record = {
            "instance_id": case["instance_id"],
            "role": case["role"],
            "fingerprint": case["fingerprint"],
            "capacity_vb": case["capacity"],
            "transactions": case.get("transactions", len(case["frame"])),
            "ancestor": ancestor,
            "local_search": measure_search(case["frame"], capacity, case["search_repetitions"]),
        }
        if case["role"] == "historical_sipa_snapshot":
            record["snapshot_time_utc"] = case.get("snapshot_time_utc")
            record["source_sha256"] = case.get("source_sha256")
            record["conflict_note"] = case.get("conflict_note")
        records.append(record)
    return {"records": records}


def main() -> None:
    import numpy
    import pandas

    measured = run_measurements()
    summary = {
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
        },
        "timing_methodology": {
            "clock": "time.perf_counter",
            "repetitions": REPETITIONS,
            "warmup": "one untraced call per case is discarded",
            "trace_memory": False,
            "ancestor_total_seconds": "graph, coverage, row normalization, eligibility, package selection, final order, and candidate validation",
            "graph_sections": "recorded from the same untraced build; not an extra traced pass",
            "local_search": "timed separately; its budget is search time after ancestor construction and is not the end-to-end budget",
            "deadlines": "a validated block is available at a deadline only when the median complete call finishes within that deadline",
        },
        "reproduction": "python -m experiments.overlapping_ancestor.run",
        "reference_selections": str(REFERENCE_PATH.relative_to(ROOT)).replace("\\", "/"),
        "before_five_run": str(BEFORE_PATH.relative_to(ROOT)).replace("\\", "/") if BEFORE_PATH.exists() else None,
        "measurements": measured,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([
        {
            "id": record["instance_id"],
            "fee": record["ancestor"]["valid_fee"]["median"],
            "count": record["ancestor"]["selected_count"]["median"],
            "size": record["ancestor"]["selected_size"]["median"],
            "fee_match": record["ancestor"]["matches_reference_fee"],
            "txid_match": record["ancestor"]["matches_reference_txid_sha256"],
            "total": record["ancestor"]["total_seconds"],
            "graph": record["ancestor"]["graph_seconds"],
            "selection": record["ancestor"]["selection_seconds"],
            "validation": record["ancestor"]["validation_seconds"],
            "inside_100ms": record["ancestor"]["end_to_end_100ms"]["valid_block_when_deadline_expires"],
            "inside_1s": record["ancestor"]["end_to_end_1s"]["valid_block_when_deadline_expires"],
        }
        for record in measured["records"]
    ], indent=2))


if __name__ == "__main__":
    main()
