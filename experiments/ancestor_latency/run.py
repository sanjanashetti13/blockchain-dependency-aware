"""Time ancestor construction before and after the latency edits.

The selector, fee accounting, and validator are called as they stand.
Search-only local search is timed separately from ancestor construction.
"""

from __future__ import annotations

import json
import platform
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import pandas as pd

from dependency_selector import select_dependency_fee_rate
from fee_local_search import select_fee_improving_local_search
from strategy_comparison import _capacity, _fingerprint, valid_revenue

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "experiment_outputs" / "ancestor_latency"
BEFORE_PATH = OUTPUT_DIR / "before.json"
REPETITIONS = 5
SIPA_REPETITIONS = 5


def _spread(values: list[Optional[float]]) -> dict[str, Optional[float]]:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return {"median": None, "min": None, "max": None, "count": 0}
    numbers.sort()
    return {"median": numbers[len(numbers) // 2], "min": numbers[0], "max": numbers[-1], "count": len(numbers)}


def _ancestor_once(frame: pd.DataFrame, capacity: dict[str, Any]) -> dict[str, Any]:
    result = select_dependency_fee_rate(frame, capacity, trace_memory=False)
    runtime = result.get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    validation = result.get("validation") or {}
    return {
        "valid_fee": valid_revenue(validation),
        "validity": validation.get("status"),
        "selected_count": len(result.get("txids") or []),
        "selected_size": validation.get("total_size"),
        "txids": list(result.get("txids") or []),
        "total_seconds": runtime.get("total_seconds"),
        "graph_seconds": runtime.get("graph_seconds"),
        "coverage_seconds": runtime.get("coverage_seconds"),
        "normalization_seconds": runtime.get("normalization_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "init_seconds": detail.get("init_seconds"),
        "loop_seconds": detail.get("loop_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "time_to_first_valid_seconds": runtime.get("total_seconds") if valid_revenue(validation) is not None else None,
    }


def measure_ancestor(frame: pd.DataFrame, capacity: dict[str, Any], repetitions: int) -> dict[str, Any]:
    _ancestor_once(frame, capacity)
    runs = [_ancestor_once(frame, capacity) for _ in range(repetitions)]
    summary = {
        "repetitions": repetitions,
        "valid_fee": _spread([run["valid_fee"] for run in runs]),
        "selected_count": _spread([run["selected_count"] for run in runs]),
        "selected_size": _spread([run["selected_size"] for run in runs]),
        "validity": sorted({str(run["validity"]) for run in runs}),
        "txids_stable": all(run["txids"] == runs[0]["txids"] for run in runs),
        "time_to_first_valid_seconds": _spread([run["time_to_first_valid_seconds"] for run in runs]),
    }
    for key in (
        "total_seconds", "graph_seconds", "coverage_seconds", "normalization_seconds",
        "eligibility_seconds", "selection_seconds", "init_seconds", "loop_seconds", "validation_seconds",
    ):
        summary[key] = _spread([run[key] for run in runs])
    summary["block_inside_100ms"] = bool(summary["time_to_first_valid_seconds"]["median"] is not None and summary["time_to_first_valid_seconds"]["median"] <= 0.1)
    summary["block_inside_1s"] = bool(summary["time_to_first_valid_seconds"]["median"] is not None and summary["time_to_first_valid_seconds"]["median"] <= 1.0)
    return summary


def _search_once(frame: pd.DataFrame, capacity: dict[str, Any], budget: Optional[float]) -> dict[str, Any]:
    kwargs = {"trace_memory": False}
    if budget is not None:
        kwargs = {}
    result = select_fee_improving_local_search(
        frame, capacity, runtime_budget_seconds=8.0 if budget is None else budget,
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
        "generated": (result.get("search") or {}).get("candidates_generated"),
    }


def measure_search(frame: pd.DataFrame, capacity: dict[str, Any], repetitions: int) -> list[dict[str, Any]]:
    rows = []
    for name, budget in (("100ms", 0.1), ("1s", 1.0), ("unrestricted_diagnostic", None)):
        _search_once(frame, capacity, budget)
        runs = [_search_once(frame, capacity, budget) for _ in range(repetitions)]
        rows.append({
            "budget": name,
            "budget_definition": "search_allowance_after_ancestor" if budget is not None else "selector_default_8s_search_allowance",
            "repetitions": repetitions,
            "valid_fee": _spread([run["valid_fee"] for run in runs]),
            "ancestor_seconds": _spread([run["ancestor_seconds"] for run in runs]),
            "search_seconds": _spread([run["search_seconds"] for run in runs]),
            "total_seconds": _spread([run["total_seconds"] for run in runs]),
            "accepted": _spread([run["accepted"] for run in runs]),
            "generated": _spread([run["generated"] for run in runs]),
            "validity": sorted({str(run["validity"]) for run in runs}),
            "block_inside_end_to_end_budget": None if budget is None else bool(
                _spread([run["total_seconds"] for run in runs])["median"] is not None
                and _spread([run["total_seconds"] for run in runs])["median"] <= budget
            ),
        })
    return rows


def traced_peak(frame: pd.DataFrame, capacity: dict[str, Any]) -> dict[str, Any]:
    tracemalloc.start()
    started = perf_counter()
    result = select_dependency_fee_rate(frame, capacity, trace_memory=False)
    elapsed = perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "traced_peak_bytes": peak,
        "traced_call_seconds": elapsed,
        "note": "tracemalloc was on for this call only. It is not included in the untraced medians.",
        "valid_fee": valid_revenue(result.get("validation")),
    }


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
            "repetitions": SIPA_REPETITIONS,
            "search_repetitions": 3,
            "transactions": len(rows),
            "snapshot_time_utc": report.get("snapshot_time_utc"),
            "source_sha256": report.get("sha256"),
            "conflict_note": report.get("conflict_note"),
        })
    return cases


def run_measurements(search: bool) -> dict[str, Any]:
    records = []
    for case in load_cases():
        capacity = _capacity(case["capacity"])
        ancestor = measure_ancestor(case["frame"], capacity, case["repetitions"])
        record = {
            "instance_id": case["instance_id"],
            "role": case["role"],
            "fingerprint": case["fingerprint"],
            "capacity_vb": case["capacity"],
            "transactions": case.get("transactions", len(case["frame"])),
            "ancestor": ancestor,
        }
        if search and case["role"] != "historical_sipa_snapshot":
            record["local_search"] = measure_search(case["frame"], capacity, case["search_repetitions"])
        if search and case["role"] == "historical_sipa_snapshot":
            record["local_search"] = measure_search(case["frame"], capacity, case["search_repetitions"])
            record["snapshot_time_utc"] = case.get("snapshot_time_utc")
            record["source_sha256"] = case.get("source_sha256")
            record["conflict_note"] = case.get("conflict_note")
            record["traced_peak"] = traced_peak(case["frame"], capacity)
        records.append(record)
    return {"records": records}


def main() -> None:
    import numpy
    import pandas

    after = run_measurements(search=True)
    before = json.loads(BEFORE_PATH.read_text(encoding="utf-8")) if BEFORE_PATH.exists() else None
    summary = {
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
        },
        "timing_note": "Medians exclude a discarded warm-up call and exclude tracemalloc. Ancestor total_seconds includes graph construction.",
        "before": before,
        "after": after,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([
        {
            "id": record["instance_id"],
            "fee": record["ancestor"]["valid_fee"]["median"],
            "total": record["ancestor"]["total_seconds"],
            "graph": record["ancestor"]["graph_seconds"]["median"],
            "elig": record["ancestor"]["eligibility_seconds"]["median"],
            "sel": record["ancestor"]["selection_seconds"]["median"],
            "inside_100ms": record["ancestor"]["block_inside_100ms"],
            "inside_1s": record["ancestor"]["block_inside_1s"],
        }
        for record in after["records"]
    ], indent=2))


if __name__ == "__main__":
    main()
