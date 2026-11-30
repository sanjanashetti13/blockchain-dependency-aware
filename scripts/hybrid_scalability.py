"""Scalability grid for fee-rate, AI, and the cached hybrid repair.

Writes experiment_outputs/hybrid_scalability/. Does not write
experiment_outputs/scalability_primary/. Completed rows are appended and
skipped on a later run. Hybrid uses the adaptive repair budget, which is
stored on each row. Input per second is local selection throughput, not
Bitcoin network TPS.
"""

from __future__ import annotations

import json
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ctypes
from ctypes import wintypes

from block_builder import build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_scalability"
CAPACITY = 1_000_000
SIZES = (20_000, 30_000, 50_000, 75_000, 100_000)
SEEDS = (11001, 11002, 11003)
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)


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


def _rss() -> int | None:
    try:
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        return int(counters.WorkingSetSize) if ok else None
    except Exception:
        return None


def _done(path: Path) -> set[tuple]:
    found = set()
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") in {"completed", "failed"}:
            found.add((row.get("plan"), row.get("n"), row.get("seed")))
    return found


def _call(function):
    rss_before = _rss()
    tracemalloc.start()
    started = perf_counter()
    try:
        value = function()
        error = None
    except Exception as exc:
        value = None
        error = str(exc)
    elapsed = perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return value, error, elapsed, int(peak), rss_before, _rss()


def _strategy(name: str, raw: dict | None, error: str | None, elapsed: float, peak: int, rss_after, n: int) -> dict:
    if raw is None:
        return {
            "strategy": name,
            "status": "failed",
            "error": error,
            "optimal": False,
            "total_fee_satoshis": None,
            "end_to_end_seconds": elapsed,
            "input_per_second": None,
            "peak_traced_bytes": peak,
            "rss_after_bytes": rss_after,
        }
    validation = raw.get("validation") or {}
    runtime = raw.get("runtime") or {}
    valid = validation.get("status") in {"pass", "empty"}
    status = raw.get("status")
    fee = raw.get("total_fee_satoshis") if raw.get("total_fee_reliable") and (valid or name == "miner") else None
    if name == "miner" and not valid:
        comparable_fee = None
    else:
        comparable_fee = fee if valid else None
    size = raw.get("total_size") if status in {"success", "invalid_selection"} else None
    return {
        "strategy": name,
        "status": status,
        "error": error or raw.get("error"),
        "optimal": False,
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "within_capacity": validation.get("within_capacity"),
        "tx_count": len(raw.get("txids") or []) if status in {"success", "invalid_selection"} else None,
        "total_fee_satoshis": comparable_fee,
        "reported_fee_satoshis": raw.get("total_fee_satoshis"),
        "total_size": size,
        "capacity_utilization": None if size is None else float(size) / CAPACITY,
        "selection_seconds": runtime.get("selection_seconds"),
        "repair_seconds": runtime.get("repair_seconds"),
        "end_to_end_seconds": elapsed,
        "input_per_second": None if elapsed <= 0 else n / elapsed,
        "peak_traced_bytes": peak,
        "rss_after_bytes": rss_after,
        "repair_limits": None if not isinstance(raw.get("repair"), dict) else {
            key: raw["repair"].get(key)
            for key in ("max_iterations", "max_candidates", "max_drop_packages", "time_limit_seconds", "patience", "stopped_reason", "engine", "adaptive")
        },
    }


def _cell(plan, size, seed, ranker, calibrator, features, model) -> dict:
    frame, _truth = generate_synthetic_mempool(
        size,
        seed,
        capacity_vb=CAPACITY,
        max_depth=plan["max_depth"],
        fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"],
        conflict_rate=plan["conflict_rate"],
    )
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY}

    def miner():
        block = build_miner_block(frame, size_col="vsize_vb", block_size_limit=CAPACITY)
        txids = [str(item) for item in block["txid"].tolist()] if "txid" in block.columns else []
        validation = validate_candidate(frame, txids, capacity, graph)
        status = "success" if validation.get("status") in {"pass", "empty"} else "invalid_selection"
        return {
            "status": status,
            "txids": txids,
            "total_fee_satoshis": validation.get("total_fee_satoshis"),
            "total_fee_reliable": bool(validation.get("total_fee_reliable")),
            "total_size": validation.get("total_size"),
            "validation": validation,
            "optimal": False,
            "runtime": {"selection_seconds": None},
        }

    def fee():
        return select_dependency_fee_rate(frame, capacity, graph=graph)

    def ai():
        return build_dependency_aware_ai_block(frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph)

    def hybrid():
        from block_builder import _score_pool_for_ai
        from config import HYBRID_SCORE_COL

        scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
        scores = {}
        for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if txid and number == number:
                scores[txid] = number
        return select_hybrid_repair(frame, capacity, scores, model=model, graph=graph, engine="cached", adaptive=True)

    strategies = {}
    for name, function in (("miner", miner), ("ancestor_fee_rate", fee), ("ai", ai), ("hybrid_repair", hybrid)):
        value, error, elapsed, peak, _before, rss_after = _call(function)
        strategies[name] = _strategy(name, value, error, elapsed, peak, rss_after, size)
    fee_value = strategies["ancestor_fee_rate"].get("total_fee_satoshis")
    for name, item in strategies.items():
        item["fee_difference_vs_ancestor_fee_rate"] = None
        if fee_value is None or item.get("total_fee_satoshis") is None:
            continue
        if name == "miner" and item.get("validation_status") != "pass":
            continue
        item["fee_difference_vs_ancestor_fee_rate"] = float(item["total_fee_satoshis"]) - float(fee_value)
    return {
        "plan": plan["name"],
        "n": size,
        "seed": seed,
        "capacity_vb": CAPACITY,
        "status": "completed" if all(item["status"] != "failed" for item in strategies.values()) else "failed",
        "graph_seconds": round(graph_seconds, 6),
        "hybrid_budget": "adaptive",
        "strategies": strategies,
    }


def _summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for plan in sorted({row["plan"] for row in rows}):
        for size in sorted({row["n"] for row in rows if row["plan"] == plan}):
            group = [row for row in rows if row["plan"] == plan and row["n"] == size and row["status"] == "completed"]
            if not group:
                continue
            entry = {"plan": plan, "n": size, "seeds": len(group)}
            for name in ("ancestor_fee_rate", "ai", "hybrid_repair"):
                times = sorted(float(row["strategies"][name]["end_to_end_seconds"]) for row in group)
                fees = [row["strategies"][name]["total_fee_satoshis"] for row in group]
                entry[name] = {
                    "median_end_to_end_seconds": times[len(times) // 2],
                    "max_end_to_end_seconds": times[-1],
                    "percentile_note": "Three seeds. The maximum is reported instead of a stable 95th percentile.",
                    "mean_fee_satoshis": None if any(fee is None for fee in fees) else sum(fees) / len(fees),
                    "validation_pass": sum(1 for row in group if row["strategies"][name]["validation_status"] == "pass"),
                }
            summary.append(entry)
    return summary


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sink = OUTPUT / "rows.jsonl"
    done = _done(sink)
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    for size in SIZES:
        for plan in PLANS:
            for seed in SEEDS:
                key = (plan["name"], size, seed)
                if key in done:
                    continue
                print(f"cell {plan['name']} n={size} seed={seed}", flush=True)
                try:
                    row = _cell(plan, size, seed, ranker, calibrator, features, model)
                except Exception as exc:
                    row = {"plan": plan["name"], "n": size, "seed": seed, "status": "failed", "error": str(exc), "strategies": {}}
                with sink.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                hybrid = (row.get("strategies") or {}).get("hybrid_repair") or {}
                print(f"  status {row['status']} hybrid {hybrid.get('status')} {hybrid.get('end_to_end_seconds')}", flush=True)
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "experiment": "hybrid_scalability",
        "capacity_vb": CAPACITY,
        "sizes": list(SIZES),
        "seeds": list(SEEDS),
        "plans": [plan["name"] for plan in PLANS],
        "hybrid_engine": "cached",
        "hybrid_budget": "adaptive",
        "throughput": "input_per_second is the pool size divided by that strategy's end-to-end call. It is not Bitcoin network TPS.",
        "memory": "peak_traced_bytes is tracemalloc for one strategy call. rss_after_bytes is the process working set and includes the interpreter.",
        "completed": sum(1 for row in rows if row.get("status") == "completed"),
        "failed": sum(1 for row in rows if row.get("status") == "failed"),
        "expected": len(SIZES) * len(PLANS) * len(SEEDS),
        "groups": _summarize([row for row in rows if row.get("strategies")]),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"completed {summary['completed']} / {summary['expected']}")


if __name__ == "__main__":
    main()
