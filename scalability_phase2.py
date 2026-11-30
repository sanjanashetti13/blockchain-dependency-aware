"""Computational scalability of candidate-block construction.

Synthetic pools only. This does not read or write experiment_outputs/ml_ablation.
Production selector defaults are unchanged. Full AI uses learned_ranking=True.
The optional no-ML series uses the existing learned_ranking=False ablation.

Pool sizes above the ones listed here were not run. Deep chains above 1,000
transactions are not run; a prior chain probe was already too slow to extend.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import statistics
import sys
import tracemalloc
from ctypes import wintypes
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_ablation import _fingerprint, _finite, _git, _percent, _ratio
from synthetic_mempool import STRUCTURES, generate_synthetic_mempool

EXPERIMENT_ID = "scalability-phase2-v1"
OUTPUT = ROOT / "experiment_outputs" / "scalability_phase2"
CAPACITY_VB = 50_000
TIMING_REPEATS = 3
SEEDS = (11001, 11002, 11003, 11004, 11005)
SIZES = (400, 1000, 5000, 10000)
PLANS = ("independent", "shallow", "fanout", "conflicts")
DEEP_SIZES = (400, 1000)
DEEP_SEEDS = (11001, 11002, 11003)
DEEP_SKIPPED = (5000, 10000)
ALGORITHMS = ("miner", "ancestor_fee_rate", "ai_full", "ai_no_ml")


def throughput(transactions: Any, seconds: Any) -> float | None:
    count = _finite(transactions)
    duration = _finite(seconds)
    if count is None or count < 0 or duration is None or duration <= 0:
        return None
    return count / duration


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def median(values: list[float | None]) -> float | None:
    clean = [float(value) for value in values if _finite(value) is not None]
    if not clean:
        return None
    return float(statistics.median(clean))


def iqr(values: list[float | None]) -> float | None:
    clean = [float(value) for value in values if _finite(value) is not None]
    if len(clean) < 2:
        return None
    low = _quantile(clean, 0.25)
    high = _quantile(clean, 0.75)
    if low is None or high is None:
        return None
    return high - low


def arm_metrics(name: str, raw: dict[str, Any] | None, *, capacity_vb: int, error: str | None = None) -> dict[str, Any]:
    if raw is None:
        return {"algorithm": name, "status": "failed", "error": error, "fee_is_valid_revenue": False, "valid_fee_satoshis": None}
    validation = raw.get("validation") or {}
    runtime = raw.get("runtime") or {}
    valid = validation.get("status") in {"pass", "empty"} and raw.get("status") == "success"
    fee = _finite(raw.get("total_fee_satoshis")) if raw.get("total_fee_reliable") and valid else None
    size = _finite(raw.get("total_size") if raw.get("total_size") is not None else validation.get("total_size"))
    tx_count = len(raw.get("txids") or [])
    selection = _finite(runtime.get("selection_seconds"))
    total = _finite(runtime.get("total_seconds"))
    orders = validation.get("order_violations") if isinstance(validation.get("order_violations"), list) else None
    return {
        "algorithm": name,
        "status": raw.get("status") or "failed",
        "error": raw.get("error") or error,
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "within_capacity": validation.get("within_capacity"),
        "order_violation_count": None if orders is None else len(orders),
        "missing_ancestor_count": None if orders is None else sum(1 for row in orders if isinstance(row, dict) and row.get("missing")),
        "conflict_count": len(validation["conflicts"]) if isinstance(validation.get("conflicts"), list) else None,
        "valid_fee_satoshis": fee,
        "valid_fee_btc": None if fee is None else fee / 100_000_000,
        "attempted_raw_fee_satoshis": _finite(validation.get("total_fee_satoshis")),
        "fee_is_valid_revenue": fee is not None,
        "tx_count": tx_count,
        "total_size": size,
        "capacity_utilization": None if size is None else size / capacity_vb,
        "average_fee_rate_sat_per_vb": None if fee is None or size is None or size <= 0 else fee / size,
        "graph_seconds": _finite(runtime.get("graph_seconds")),
        "score_seconds": _finite(runtime.get("score_seconds")),
        "selection_seconds": selection if selection is not None and selection > 0 else None,
        "validation_seconds": _finite(runtime.get("validation_seconds")),
        "total_seconds": total if total is not None and total > 0 else None,
        "selection_throughput_tx_per_s": throughput(tx_count, selection),
        "end_to_end_throughput_tx_per_s": throughput(tx_count, total),
        "selection_id": hashlib.sha256("\n".join(raw.get("txids") or []).encode("utf-8")).hexdigest(),
        "peak_traced_bytes": runtime.get("peak_memory_bytes"),
        "rss_after_bytes": runtime.get("rss_after_bytes"),
        "process_peak_working_set_bytes": runtime.get("process_peak_working_set_bytes"),
    }


def _repeat_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    def column(name: str) -> list[float | None]:
        return [sample.get(name) for sample in samples]
    return {
        "repeats": len(samples),
        "selection_seconds": median(column("selection_seconds")),
        "selection_iqr": iqr(column("selection_seconds")),
        "total_seconds": median(column("total_seconds")),
        "total_iqr": iqr(column("total_seconds")),
        "selection_throughput_tx_per_s": median(column("selection_throughput_tx_per_s")),
        "end_to_end_throughput_tx_per_s": median(column("end_to_end_throughput_tx_per_s")),
        "aggregation": "median of untraced repeats; variability is the interquartile range",
    }


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Median across seeds for one dataset fingerprint family, plan, size, and algorithm.

    Rows with a different experiment id, capacity, or dataset type are not combined.
    Invalid fees are omitted from the fee median. Failed rows stay in the counts.
    """
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") == "not_run":
            continue
        for algorithm in ALGORITHMS:
            arm = (row.get("algorithms") or {}).get(algorithm)
            if not arm:
                continue
            key = (
                row.get("experiment_id"),
                row.get("dataset_type"),
                row.get("capacity_vb"),
                row.get("plan"),
                row.get("n"),
                algorithm,
            )
            groups.setdefault(key, []).append({"row": row, "arm": arm})
    summary = []
    for key, items in sorted(groups.items(), key=lambda item: (str(item[0][3]), int(item[0][4] or 0), item[0][5])):
        experiment_id, dataset_type, capacity, plan, size, algorithm = key
        attempted = len(items)
        failed = sum(1 for item in items if item["arm"].get("status") == "failed" or item["row"].get("status") == "failed")
        valid_fees = [
            item["arm"].get("valid_fee_satoshis")
            for item in items
            if item["arm"].get("fee_is_valid_revenue") and item["arm"].get("valid_fee_satoshis") is not None
        ]
        totals = [((item["arm"].get("timing") or {}).get("total_seconds")) for item in items if item["arm"].get("status") != "failed"]
        throughputs = [((item["arm"].get("timing") or {}).get("end_to_end_throughput_tx_per_s")) for item in items if item["arm"].get("status") != "failed"]
        memory = [item["arm"].get("peak_traced_bytes") for item in items if _finite(item["arm"].get("peak_traced_bytes")) is not None]
        utilization = [
            item["arm"].get("capacity_utilization")
            for item in items
            if item["arm"].get("fee_is_valid_revenue") and item["arm"].get("capacity_utilization") is not None
        ]
        summary.append({
            "experiment_id": experiment_id,
            "dataset_type": dataset_type,
            "capacity_vb": capacity,
            "plan": plan,
            "n": size,
            "algorithm": algorithm,
            "attempted_runs": attempted,
            "failed_runs": failed,
            "successful_runs": attempted - failed,
            "valid_candidates": len(valid_fees),
            "median_total_seconds": median(totals),
            "total_seconds_iqr": iqr(totals),
            "median_end_to_end_throughput_tx_per_s": median(throughputs),
            "throughput_iqr": iqr(throughputs),
            "median_valid_fee_satoshis": median(valid_fees),
            "valid_fee_iqr": iqr(valid_fees),
            "median_utilization": median(utilization),
            "median_peak_traced_bytes": median(memory),
            "peak_traced_iqr": iqr(memory),
            "memory_method": "tracemalloc peak of one separate call per seed; not process RSS",
        })
    return summary


def compare_with_ancestor(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {(item["plan"], item["n"], item["capacity_vb"], item["algorithm"]): item for item in groups}
    comparisons = []
    for item in groups:
        if item["algorithm"] not in {"ai_full", "ai_no_ml"}:
            continue
        baseline = index.get((item["plan"], item["n"], item.get("capacity_vb"), "ancestor_fee_rate"))
        if baseline is None or baseline.get("experiment_id") != item.get("experiment_id"):
            continue
        if baseline.get("capacity_vb") != item.get("capacity_vb"):
            continue
        comparisons.append({
            "plan": item["plan"],
            "n": item["n"],
            "capacity_vb": item.get("capacity_vb"),
            "algorithm": item["algorithm"],
            "fee_difference_pct": _percent(item.get("median_valid_fee_satoshis"), baseline.get("median_valid_fee_satoshis")),
            "runtime_ratio": _ratio(item.get("median_total_seconds"), baseline.get("median_total_seconds")),
            "throughput_ratio": _ratio(item.get("median_end_to_end_throughput_tx_per_s"), baseline.get("median_end_to_end_throughput_tx_per_s")),
            "memory_ratio": _ratio(item.get("median_peak_traced_bytes"), baseline.get("median_peak_traced_bytes")),
        })
    return comparisons


def _process_memory() -> dict[str, int | None]:
    """Working set and lifetime peak of this process. The peak is not per algorithm."""
    try:
        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return {"rss_after_bytes": None, "process_peak_working_set_bytes": None}
        return {
            "rss_after_bytes": int(counters.WorkingSetSize),
            "process_peak_working_set_bytes": int(counters.PeakWorkingSetSize),
        }
    except Exception:
        return {"rss_after_bytes": None, "process_peak_working_set_bytes": None}


def _done(path: Path) -> set[tuple]:
    found: set[tuple] = set()
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") in {"completed", "failed"}:
            found.add((row.get("experiment_id"), row.get("plan"), row.get("n"), row.get("seed"), row.get("capacity_vb")))
    return found


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _execute_cell(plan: str, size: int, seed: int, calls: dict[str, Callable[[bool], dict[str, Any]]], *, capacity_vb: int, fingerprint: str, edge_count: int, conflict_count: int, graph_seconds: float, model: dict[str, Any]) -> dict[str, Any]:
    algorithms = {}
    for name, call in calls.items():
        samples = []
        error = None
        try:
            for repetition in range(1, TIMING_REPEATS + 1):
                started = perf_counter()
                raw = call(False)
                if _finite((raw.get("runtime") or {}).get("total_seconds")) is None:
                    runtime = dict(raw.get("runtime") or {})
                    runtime["total_seconds"] = perf_counter() - started
                    raw["runtime"] = runtime
                metrics = arm_metrics(name, raw, capacity_vb=capacity_vb)
                metrics["repetition"] = repetition
                metrics.pop("peak_traced_bytes", None)
                samples.append(metrics)
            traced_raw = call(True)
            traced = arm_metrics(name, traced_raw, capacity_vb=capacity_vb)
            memory = _process_memory()
        except Exception as exc:
            error = str(exc)
            algorithms[name] = {"algorithm": name, "status": "failed", "error": error, "fee_is_valid_revenue": False, "valid_fee_satoshis": None, "timing": {}}
            continue
        representative = dict(samples[0])
        representative["timing"] = _repeat_summary(samples)
        representative["selection_identical_across_repeats"] = all(
            sample.get("selection_id") == samples[0].get("selection_id") and sample.get("valid_fee_satoshis") == samples[0].get("valid_fee_satoshis")
            for sample in samples
        )
        representative["peak_traced_bytes"] = traced.get("peak_traced_bytes")
        representative["rss_after_bytes"] = memory["rss_after_bytes"]
        representative["process_peak_working_set_bytes"] = memory["process_peak_working_set_bytes"]
        representative["memory_note"] = (
            "peak_traced_bytes is tracemalloc for one extra call and is excluded from the timing median. "
            "rss_after_bytes is the process working set after that call. "
            "process_peak_working_set_bytes is the lifetime peak of this process, so it is not a per-algorithm peak."
        )
        if name == "miner":
            representative["timing"]["selection_seconds"] = None
            representative["timing"]["selection_throughput_tx_per_s"] = None
            representative["score_seconds"] = None
        algorithms[name] = representative
    status = "failed" if any(item.get("status") == "failed" for item in algorithms.values()) else "completed"
    return {
        "experiment_id": EXPERIMENT_ID,
        "dataset_type": "synthetic_controlled",
        "dataset_id": f"synthetic-{plan}-n{size}-seed{seed}-cap{capacity_vb}",
        "dataset_note": "Generated by synthetic_mempool.generate_synthetic_mempool. Not a Bitcoin network snapshot, the 2021 log, or the Sipa dump.",
        "fingerprint": fingerprint,
        "plan": plan,
        "n": size,
        "edge_count": edge_count,
        "conflict_count_in_generator": conflict_count,
        "seed": seed,
        "capacity_vb": capacity_vb,
        "timing_repeats": TIMING_REPEATS,
        "graph_build_seconds": graph_seconds,
        "graph_build_note": "Shared graph build. It is not added again into each algorithm total.",
        "feature_generation_note": "Feature generation is inside AI score_seconds and is not timed separately.",
        "model_version": model.get("active_version"),
        "status": status,
        "algorithms": algorithms,
    }


def _calls(frame, graph, capacity, ranker, features, calibrator, model) -> dict[str, Callable[[bool], dict[str, Any]]]:
    from block_builder import build_dependency_aware_ai_block, build_miner_block
    from candidate_validation import validate_candidate
    from dependency_selector import select_dependency_fee_rate

    def miner(trace: bool) -> dict[str, Any]:
        if trace and not tracemalloc.is_tracing():
            tracemalloc.start()
            tracing = True
        else:
            tracing = False
        try:
            block = build_miner_block(frame, size_col="vsize_vb", block_size_limit=capacity["limit"])
            txids = [str(item) for item in block["txid"].tolist()] if "txid" in block.columns else []
            validation = validate_candidate(frame, txids, capacity, graph)
            peak = tracemalloc.get_traced_memory()[1] if tracing else None
        finally:
            if tracing:
                tracemalloc.stop()
        return {
            "builder": "miner",
            "status": "success" if validation.get("status") in {"pass", "empty"} else "invalid_selection",
            "txids": txids,
            "total_fee_satoshis": validation.get("total_fee_satoshis"),
            "total_fee_reliable": bool(validation.get("total_fee_reliable")),
            "total_size": validation.get("total_size"),
            "validation": validation,
            "runtime": {"selection_seconds": None, "total_seconds": None, "peak_memory_bytes": peak, "score_seconds": None},
        }

    def ancestor(trace: bool) -> dict[str, Any]:
        return select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=trace)

    def full(trace: bool) -> dict[str, Any]:
        return build_dependency_aware_ai_block(frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph, trace_memory=trace, learned_ranking=True)

    def no_ml(trace: bool) -> dict[str, Any]:
        return build_dependency_aware_ai_block(frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph, trace_memory=trace, learned_ranking=False)

    return {"miner": miner, "ancestor_fee_rate": ancestor, "ai_full": full, "ai_no_ml": no_ml}


def _not_run(plan: str, size: int, reason: str) -> dict[str, Any]:
    return {
        "experiment_id": EXPERIMENT_ID,
        "dataset_type": "synthetic_controlled",
        "plan": plan,
        "n": size,
        "seed": None,
        "capacity_vb": CAPACITY_VB,
        "status": "not_run",
        "reason": reason,
        "algorithms": {},
    }


def run(output: Path = OUTPUT) -> dict[str, Any]:
    if output.resolve() == (ROOT / "experiment_outputs" / "ml_ablation").resolve():
        raise RuntimeError("Refusing to write scalability results into the ablation directory.")
    from dependency_graph import build_dependency_graph
    from model_registry import describe_models, load_active_models

    output.mkdir(parents=True, exist_ok=True)
    sink = output / "rows.jsonl"
    done = _done(sink)
    load_started = perf_counter()
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    model_load_seconds = perf_counter() - load_started
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}
    jobs: list[tuple[str, int, int]] = []
    for size in SIZES:
        for plan in PLANS:
            for seed in SEEDS:
                jobs.append((plan, size, seed))
    for size in DEEP_SIZES:
        for seed in DEEP_SEEDS:
            jobs.append(("deep_chain", size, seed))
    for size in DEEP_SKIPPED:
        record = _not_run(
            "deep_chain",
            size,
            "Not run. Ancestor selection on a pure chain is quadratic; a recorded 2,000-chain selection took about 23 seconds in scalability_primary. This phase stops deep chains at 1,000 transactions.",
        )
        if ("not_run", "deep_chain", size) not in {(row.get("status"), row.get("plan"), row.get("n")) for row in _load_rows(sink)}:
            with sink.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
    for plan, size, seed in jobs:
        key = (EXPERIMENT_ID, plan, size, seed, CAPACITY_VB)
        if key in done:
            continue
        spec = STRUCTURES[plan]
        frame, truth = generate_synthetic_mempool(
            size, seed, capacity_vb=CAPACITY_VB,
            max_depth=spec["max_depth"], fanout=spec["fanout"],
            independent_fraction=spec["independent_fraction"], conflict_rate=spec["conflict_rate"],
        )
        fingerprint = _fingerprint(frame)
        graph_started = perf_counter()
        graph = build_dependency_graph(frame)
        graph_seconds = perf_counter() - graph_started
        try:
            record = _execute_cell(
                plan, size, seed,
                _calls(frame, graph, capacity, ranker, features, calibrator, model),
                capacity_vb=CAPACITY_VB,
                fingerprint=fingerprint,
                edge_count=len(truth.get("edges") or []),
                conflict_count=len(truth.get("conflicts") or []),
                graph_seconds=graph_seconds,
                model=model,
            )
        except Exception as exc:
            record = {
                "experiment_id": EXPERIMENT_ID,
                "dataset_type": "synthetic_controlled",
                "plan": plan,
                "n": size,
                "seed": seed,
                "capacity_vb": CAPACITY_VB,
                "fingerprint": fingerprint,
                "status": "failed",
                "error": str(exc),
                "algorithms": {},
            }
        with sink.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        done.add(key)
        fees = (record.get("algorithms") or {}).get("ai_full", {}).get("valid_fee_satoshis")
        print(f"{plan} n={size} seed={seed} status={record['status']} ai_fee={fees}", flush=True)
    catalog = _catalog(sink, model, model_load_seconds)
    (output / "summary.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text(_report(catalog), encoding="utf-8")
    _write_charts(catalog, output)
    return catalog


def _catalog(sink: Path, model: dict[str, Any], model_load_seconds: float) -> dict[str, Any]:
    rows = _load_rows(sink)
    measured = [row for row in rows if row.get("status") in {"completed", "failed"}]
    groups = aggregate(measured)
    return {
        "experiment_id": EXPERIMENT_ID,
        "dataset_type": "synthetic_controlled",
        "dataset_note": "Synthetic controlled workload. Not the 2021 historical log and not the Sipa mempool dump.",
        "capacity_vb": CAPACITY_VB,
        "sizes": list(SIZES),
        "plans": list(PLANS),
        "deep_chain_sizes": list(DEEP_SIZES),
        "deep_chain_not_run": list(DEEP_SKIPPED),
        "seeds": list(SEEDS),
        "deep_chain_seeds": list(DEEP_SEEDS),
        "timing_repeats": TIMING_REPEATS,
        "measured_cells": len(measured),
        "not_run": [row for row in rows if row.get("status") == "not_run"],
        "failed_cells": sum(1 for row in measured if row.get("status") == "failed"),
        "model_load_seconds": model_load_seconds,
        "model_version": model.get("active_version"),
        "code": _git(),
        "throughput": {
            "selection": "selected transactions / selection_seconds. N/A when that field is missing or not positive. Miner does not record a selection split.",
            "end_to_end": "selected transactions / total_seconds. AI totals include scoring. Not Bitcoin network TPS.",
        },
        "groups": groups,
        "comparisons": compare_with_ancestor(groups),
    }


def _fmt(value: Any, digits: int = 3) -> str:
    number = _finite(value)
    if number is None:
        return "N/A"
    if digits == 0:
        return f"{number:,.0f}"
    return f"{number:,.{digits}f}"


def _report(catalog: dict[str, Any]) -> str:
    lines = [
        "# Scalability phase 2",
        "",
        "Synthetic controlled workload. Capacity is 50,000 vB for every cell. This is local candidate-block construction, not Bitcoin network TPS.",
        "",
        f"Experiment `{catalog['experiment_id']}`. Model `{catalog['model_version']}`. Timing repeats: {catalog['timing_repeats']}. Measured cells: {catalog['measured_cells']}. Failed cells: {catalog['failed_cells']}.",
        f"Seeds for the main grid: {catalog['seeds']}. Deep-chain seeds: {catalog['deep_chain_seeds']}. Deep chain was not run at {catalog['deep_chain_not_run']}.",
        "",
        "Aggregation is the median across seeds of each seed's median untraced timing. Variability is the interquartile range. Invalid-candidate fees are excluded from fee medians.",
        "",
        "| Plan | Pool | Algorithm | Attempted | Failed | Valid | Median seconds | IQR | Median tx/s | Median valid fee | Median peak traced bytes |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in catalog["groups"]:
        lines.append(
            f"| {group['plan']} | {group['n']} | {group['algorithm']} | {group['attempted_runs']} | {group['failed_runs']} | {group['valid_candidates']} | {_fmt(group['median_total_seconds'])} | {_fmt(group['total_seconds_iqr'])} | {_fmt(group['median_end_to_end_throughput_tx_per_s'], 1)} | {_fmt(group['median_valid_fee_satoshis'], 0)} | {_fmt(group['median_peak_traced_bytes'], 0)} |"
        )
    lines.extend(["", "## Full AI versus Ancestor Fee-Rate", "", "| Plan | Pool | Fee difference % | Runtime ratio | Throughput ratio | Memory ratio |", "|---|---:|---:|---:|---:|---:|"])
    for item in catalog["comparisons"]:
        if item["algorithm"] != "ai_full":
            continue
        lines.append(
            f"| {item['plan']} | {item['n']} | {_fmt(item['fee_difference_pct'], 2)} | {_fmt(item['runtime_ratio'])} | {_fmt(item['throughput_ratio'])} | {_fmt(item['memory_ratio'])} |"
        )
    lines.extend([
        "",
        "Fee difference is (AI median valid fee - ancestor median valid fee) / ancestor median valid fee × 100. A negative value means AI collected less valid fee.",
        "Runtime ratio above 1 means AI took longer. Memory ratio uses tracemalloc peaks, not process RSS.",
        "Feature generation is not split from AI scoring. Process lifetime peak RSS is recorded on each raw row and is not used as a per-algorithm peak.",
    ])
    for skipped in catalog["not_run"]:
        lines.append(f"Not run: {skipped.get('plan')} n={skipped.get('n')}. {skipped.get('reason')}")
    return "\n".join(lines) + "\n"


def _write_charts(catalog: dict[str, Any], output: Path) -> None:
    specs = [
        ("time", "median_total_seconds", "End-to-end construction time", "seconds"),
        ("throughput", "median_end_to_end_throughput_tx_per_s", "End-to-end builder throughput", "tx/s"),
        ("memory", "median_peak_traced_bytes", "Peak tracemalloc memory", "bytes"),
        ("fee", "median_valid_fee_satoshis", "Valid fee revenue", "satoshis"),
        ("utilization", "median_utilization", "Capacity utilization", "fraction of 50000 vB"),
    ]
    colors = {"miner": "#fbbf24", "ancestor_fee_rate": "#34d399", "ai_full": "#22d3ee", "ai_no_ml": "#a78bfa"}
    plans = []
    for group in catalog["groups"]:
        if group["plan"] not in plans:
            plans.append(group["plan"])
    for slug, field, title, unit in specs:
        width, panel_h, pad = 760, 210, 36
        height = 28 + panel_h * max(1, len(plans))
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">']
        parts.append(f'<rect width="100%" height="100%" fill="#07111f"/>')
        parts.append(f'<text x="16" y="18" fill="#e2e8f0" font-size="13">{title} ({unit})</text>')
        for index, plan in enumerate(plans):
            top = 28 + index * panel_h
            subset = [group for group in catalog["groups"] if group["plan"] == plan]
            sizes = sorted({int(group["n"]) for group in subset})
            values = [group.get(field) for group in subset if _finite(group.get(field)) is not None]
            y_max = max([1.0, *[float(value) for value in values]])
            parts.append(f'<text x="16" y="{top + 16}" fill="#94a3b8" font-size="11">{plan}</text>')
            if not sizes:
                continue
            def x_at(size: int) -> float:
                slot = sizes.index(size)
                span = max(1, len(sizes) - 1)
                return 70 + slot / span * (width - 100)
            def y_at(value: float) -> float:
                return top + panel_h - 28 - (value / y_max) * (panel_h - 58)
            for size in sizes:
                parts.append(f'<text x="{x_at(size):.1f}" y="{top + panel_h - 8}" fill="#64748b" font-size="10" text-anchor="middle">{size}</text>')
            for algorithm in ALGORITHMS:
                points = []
                for size in sizes:
                    match = next((group for group in subset if group["algorithm"] == algorithm and int(group["n"]) == size), None)
                    if match is None or _finite(match.get(field)) is None:
                        points.append(None)
                    else:
                        points.append((x_at(size), y_at(float(match[field]))))
                commands = []
                drawing = False
                for point in points:
                    if point is None:
                        drawing = False
                        continue
                    commands.append(("L" if drawing else "M") + f"{point[0]:.1f},{point[1]:.1f}")
                    drawing = True
                parts.append(f'<path d="{" ".join(commands)}" fill="none" stroke="{colors[algorithm]}" stroke-width="2"/>')
                for point in points:
                    if point is None:
                        continue
                    parts.append(f'<circle cx="{point[0]:.1f}" cy="{point[1]:.1f}" r="2.5" fill="{colors[algorithm]}"/>')
        parts.append('<text x="16" y="{0}" fill="#fbbf24" font-size="10">Miner</text>'.format(height - 4))
        parts.append(f'<text x="70" y="{height - 4}" fill="#34d399" font-size="10">Ancestor</text>')
        parts.append(f'<text x="150" y="{height - 4}" fill="#22d3ee" font-size="10">Full AI</text>')
        parts.append(f'<text x="220" y="{height - 4}" fill="#a78bfa" font-size="10">No ML</text>')
        parts.append("</svg>")
        (output / f"{slug}.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    run()
