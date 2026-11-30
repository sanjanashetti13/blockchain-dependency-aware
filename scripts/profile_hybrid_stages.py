"""Paired wall-clock and tracemalloc stage profile.

Does not write experiment_outputs/hybrid_scalability or scalability_primary.
One seed is not a 95th percentile. Input transactions per second use the
named interval in each row.
"""

from __future__ import annotations

import json
import platform
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_stage_profile"
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000}
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)


def _rss() -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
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
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize)
    except Exception:
        return None


def _measure(function, trace: bool):
    if trace:
        tracemalloc.start()
    started = perf_counter()
    result = function()
    elapsed = perf_counter() - started
    peak = None
    if trace:
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    runtime = result.get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    repair = result.get("repair") if isinstance(result.get("repair"), dict) else {}
    return {
        "measurement": "tracemalloc" if trace else "wall_clock",
        "end_to_end_seconds": elapsed,
        "peak_traced_bytes": None if peak is None else int(peak),
        "rss_after_bytes": _rss(),
        "validation_status": (result.get("validation") or {}).get("status"),
        "total_fee_satoshis": result.get("total_fee_satoshis"),
        "tx_count": len(result.get("txids") or []),
        "graph_seconds": runtime.get("graph_seconds"),
        "coverage_seconds": runtime.get("coverage_seconds"),
        "normalization_seconds": runtime.get("normalization_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "final_order_seconds": runtime.get("final_order_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "init_seconds": detail.get("init_seconds"),
        "loop_seconds": detail.get("loop_seconds"),
        "order_seconds": detail.get("order_seconds"),
        "closure_member_visits": detail.get("closure_member_visits"),
        "commits": detail.get("commits"),
        "conflict_checks": detail.get("conflict_checks"),
        "seed_seconds": runtime.get("seed_seconds"),
        "repair_seconds": runtime.get("repair_seconds"),
        "repair_validation_seconds": repair.get("validation_seconds"),
        "candidate_generation_seconds": repair.get("candidate_generation_seconds"),
        "candidates_considered": repair.get("candidates_considered"),
        "feasible_candidates": repair.get("feasible_candidates"),
        "accepted_repairs": repair.get("accepted"),
        "stopped_reason": repair.get("stopped_reason"),
        "trace_memory_flag": runtime.get("trace_memory"),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    from block_builder import _score_pool_for_ai
    from config import HYBRID_SCORE_COL

    warmup, _truth = generate_synthetic_mempool(400, 1, capacity_vb=1_000_000, max_depth=2, fanout=2, independent_fraction=0.5, conflict_rate=0.0)
    warmup_graph = build_dependency_graph(warmup)
    select_dependency_fee_rate(warmup, CAPACITY, graph=warmup_graph, trace_memory=False)
    rows = []
    cases = [(20_000, plan, 11001) for plan in PLANS] + [
        (50_000, PLANS[2], 11001),
        (100_000, PLANS[0], 11001),
    ]
    for size, plan, seed in cases:
        print(f"cell {plan['name']} n={size}", flush=True)
        load_started = perf_counter()
        frame, _truth = generate_synthetic_mempool(
            size,
            seed,
            capacity_vb=1_000_000,
            max_depth=plan["max_depth"],
            fanout=plan["fanout"],
            independent_fraction=plan["independent_fraction"],
            conflict_rate=plan["conflict_rate"],
        )
        load_seconds = perf_counter() - load_started
        graph_started = perf_counter()
        graph = build_dependency_graph(frame)
        graph_seconds = perf_counter() - graph_started
        score_started = perf_counter()
        scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
        score_seconds = perf_counter() - score_started
        scores = {}
        for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if txid and number == number:
                scores[txid] = number
        for mode, trace in (("wall_clock", False), ("tracemalloc", True)):
            fee = _measure(lambda: select_dependency_fee_rate(frame, CAPACITY, graph=graph, trace_memory=trace), trace)
            hybrid = _measure(
                lambda: select_hybrid_repair(
                    frame, CAPACITY, scores, model=model, graph=graph, engine="cached", adaptive=True, trace_memory=trace,
                ),
                trace,
            )
            rows.append({
                "plan": plan["name"],
                "n": size,
                "seed": seed,
                "python": platform.python_version(),
                "load_seconds": load_seconds,
                "graph_seconds": graph_seconds,
                "score_seconds": score_seconds,
                "fee_rate": fee,
                "hybrid": hybrid,
            })
            print(
                f"  {mode} fee {fee['end_to_end_seconds']:.2f}s sel {fee['selection_seconds']:.2f}s "
                f"hybrid {hybrid['end_to_end_seconds']:.2f}s repair {hybrid['repair_seconds']}",
                flush=True,
            )
    payload = {
        "experiment": "hybrid_stage_profile",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "warmup": "One 400-transaction fee-rate call before the measured cells.",
        "throughput": "Not Bitcoin network TPS. Divide n by the named seconds field.",
        "percentile": "These rows are single seeds. No 95th percentile is computed.",
        "rows": rows,
    }
    path = OUTPUT / "profile.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
