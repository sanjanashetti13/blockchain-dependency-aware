"""Wall-clock scalability grid for fee-rate, AI, and hybrid repair.

Writes experiment_outputs/hybrid_wallclock_scalability/. Does not modify
experiment_outputs/hybrid_scalability or scalability_primary.

Calls use trace_memory=False, so timings are not comparable to the traced
90-cell grid. Input transactions per second are pool size divided by the
named end-to-end seconds. That is not Bitcoin network TPS. Three seeds are
not a 95th percentile.
"""

from __future__ import annotations

import json
import sys
import ctypes
from ctypes import wintypes
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_wallclock_scalability"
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
    """Working set of this process. Untyped ctypes handles return error 6 on 64-bit Windows."""
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize)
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


def _pack(name: str, raw: dict | None, error: str | None, elapsed: float, n: int) -> dict:
    if raw is None:
        return {"strategy": name, "status": "failed", "error": error, "end_to_end_seconds": elapsed, "input_per_second": None, "validation_status": None, "total_fee_satoshis": None}
    validation = raw.get("validation") or {}
    runtime = raw.get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    repair = raw.get("repair") if isinstance(raw.get("repair"), dict) else {}
    valid = validation.get("status") in {"pass", "empty"}
    fee = raw.get("total_fee_satoshis") if raw.get("total_fee_reliable") and valid else None
    if name == "miner" and not valid:
        fee = None
    return {
        "strategy": name,
        "status": raw.get("status"),
        "error": error or raw.get("error"),
        "optimal": False,
        "validation_status": validation.get("status"),
        "tx_count": len(raw.get("txids") or []),
        "total_fee_satoshis": fee,
        "total_size": raw.get("total_size") if valid or name == "miner" else None,
        "capacity_utilization": None if not valid or raw.get("total_size") is None else float(raw["total_size"]) / CAPACITY,
        "end_to_end_seconds": elapsed,
        "input_per_second": None if elapsed <= 0 else n / elapsed,
        "rss_after_bytes": _rss(),
        "selection_seconds": runtime.get("selection_seconds"),
        "score_seconds": runtime.get("score_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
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
        "candidates_considered": repair.get("candidates_considered"),
        "feasible_candidates": repair.get("feasible_candidates"),
        "accepted_repairs": repair.get("accepted"),
        "stopped_reason": repair.get("stopped_reason"),
        "best_fee_satoshis": repair.get("best_fee_satoshis"),
        "measurement": "wall_clock",
        "trace_memory": False,
    }


def _cell(plan, size, seed, ranker, calibrator, features, model) -> dict:
    load_started = perf_counter()
    frame, _truth = generate_synthetic_mempool(
        size, seed, capacity_vb=CAPACITY,
        max_depth=plan["max_depth"], fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"], conflict_rate=plan["conflict_rate"],
    )
    load_seconds = perf_counter() - load_started
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY}

    def miner():
        block = build_miner_block(frame, size_col="vsize_vb", block_size_limit=CAPACITY)
        txids = [str(item) for item in block["txid"].tolist()] if "txid" in block.columns else []
        validation = validate_candidate(frame, txids, capacity, graph)
        status = "success" if validation.get("status") in {"pass", "empty"} else "invalid_selection"
        return {"status": status, "txids": txids, "total_fee_satoshis": validation.get("total_fee_satoshis"), "total_fee_reliable": bool(validation.get("total_fee_reliable")), "total_size": validation.get("total_size"), "validation": validation, "optimal": False, "runtime": {}}

    def fee():
        return select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=False)

    def ai():
        return build_dependency_aware_ai_block(frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph, trace_memory=False)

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
        return select_hybrid_repair(frame, capacity, scores, model=model, graph=graph, engine="cached", adaptive=True, trace_memory=False)

    strategies = {}
    for name, function in (("miner", miner), ("ancestor_fee_rate", fee), ("ai", ai), ("hybrid_repair", hybrid)):
        started = perf_counter()
        try:
            value = function()
            error = None
        except Exception as exc:
            value = None
            error = str(exc)
        strategies[name] = _pack(name, value, error, perf_counter() - started, size)
    fee_value = strategies["ancestor_fee_rate"].get("total_fee_satoshis")
    ai_value = strategies["ai"].get("total_fee_satoshis")
    for name, item in strategies.items():
        item["fee_difference_vs_ancestor_fee_rate"] = None if fee_value is None or item.get("total_fee_satoshis") is None else float(item["total_fee_satoshis"]) - float(fee_value)
        item["fee_difference_vs_ai"] = None if ai_value is None or item.get("total_fee_satoshis") is None or name == "miner" else float(item["total_fee_satoshis"]) - float(ai_value)
    return {
        "plan": plan["name"], "n": size, "seed": seed, "capacity_vb": CAPACITY,
        "status": "completed" if all(item["status"] != "failed" for item in strategies.values()) else "failed",
        "load_seconds": round(load_seconds, 6),
        "graph_seconds": round(graph_seconds, 6),
        "measurement": "wall_clock",
        "strategies": strategies,
    }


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
                print(f"  {row['status']} hybrid {hybrid.get('end_to_end_seconds')} fee {hybrid.get('total_fee_satoshis')} {hybrid.get('stopped_reason')}", flush=True)
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "experiment": "hybrid_wallclock_scalability",
        "measurement": "wall_clock",
        "trace_memory": False,
        "not_comparable_to": "experiment_outputs/hybrid_scalability traced runs",
        "throughput": "input_per_second is pool size divided by that strategy's wall-clock end-to-end call. It is not Bitcoin network TPS.",
        "percentile": "Three seeds support a median, minimum, and maximum. They do not support a 95th percentile.",
        "completed": sum(1 for row in rows if row.get("status") == "completed"),
        "failed": sum(1 for row in rows if row.get("status") == "failed"),
        "expected": len(SIZES) * len(PLANS) * len(SEEDS),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"completed {summary['completed']} / {summary['expected']}")


if __name__ == "__main__":
    main()
