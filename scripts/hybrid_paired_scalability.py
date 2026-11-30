"""Paired wall-clock and tracemalloc scalability grid.

Writes experiment_outputs/hybrid_paired_scalability/ only.
Does not modify scalability_primary, hybrid_scalability, or the dashboard audit.

Throughput is input transactions divided by the named interval.
It is not Bitcoin network throughput. Three seeds are not a 95th percentile.
Miner fees are omitted from revenue comparisons when validation is not pass.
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

import ctypes
from ctypes import wintypes

from block_builder import build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_paired_scalability"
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


def _score(frame, ranker, features, calibrator) -> tuple[dict[str, float], float]:
    from block_builder import _score_pool_for_ai
    from config import HYBRID_SCORE_COL

    started = perf_counter()
    scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
    elapsed = perf_counter() - started
    scores = {}
    if "txid" in scored.columns and HYBRID_SCORE_COL in scored.columns:
        for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if txid and number == number:
                scores[txid] = number
    return scores, elapsed


def _view(raw: dict | None, error: str | None, elapsed: float, peak: int | None, rss: int | None, n: int) -> dict:
    if raw is None:
        return {"status": "failed", "error": error, "end_to_end_seconds": elapsed, "input_per_second": None, "peak_traced_bytes": peak, "rss_after_bytes": rss}
    validation = raw.get("validation") or {}
    runtime = raw.get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    repair = raw.get("repair") if isinstance(raw.get("repair"), dict) else {}
    valid = validation.get("status") in {"pass", "empty"}
    fee = raw.get("total_fee_satoshis") if raw.get("total_fee_reliable") and valid else None
    return {
        "status": raw.get("status"),
        "error": error or raw.get("error"),
        "optimal": False,
        "validation_status": validation.get("status"),
        "total_fee_satoshis": fee,
        "total_size": raw.get("total_size") if valid else None,
        "tx_count": len(raw.get("txids") or []) if raw.get("status") in {"success", "invalid_selection"} else None,
        "capacity_utilization": None if not valid or raw.get("total_size") is None else float(raw["total_size"]) / CAPACITY,
        "end_to_end_seconds": elapsed,
        "input_per_second": None if elapsed <= 0 else n / elapsed,
        "peak_traced_bytes": peak,
        "rss_after_bytes": rss,
        "tracemalloc_active": runtime.get("tracemalloc_active"),
        "graph_seconds": runtime.get("graph_seconds"),
        "coverage_seconds": runtime.get("coverage_seconds"),
        "normalization_seconds": runtime.get("normalization_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "ordering_seconds": runtime.get("ordering_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "score_seconds": runtime.get("score_seconds"),
        "seed_seconds": runtime.get("seed_seconds"),
        "repair_seconds": runtime.get("repair_seconds"),
        "init_seconds": detail.get("init_seconds"),
        "loop_seconds": detail.get("loop_seconds"),
        "closure_member_visits": detail.get("closure_member_visits"),
        "commits": detail.get("commits"),
        "conflict_checks": detail.get("conflict_checks"),
        "repair_candidates_considered": repair.get("candidates_considered"),
        "repair_feasible_candidates": repair.get("feasible_candidates"),
        "repair_accepted": repair.get("accepted"),
        "repair_rejected": repair.get("rejected"),
        "repair_stopped_reason": repair.get("stopped_reason"),
        "repair_best_fee_satoshis": repair.get("best_fee_satoshis"),
        "repair_proposal_seconds": repair.get("proposal_seconds"),
        "repair_validation_seconds": repair.get("validation_seconds"),
        "budget_basis": repair.get("budget_basis"),
    }


def _timed(function, trace: bool):
    rss_before = _rss()
    if trace:
        tracemalloc.start()
    started = perf_counter()
    try:
        value = function()
        error = None
    except Exception as exc:
        value = None
        error = str(exc)
    elapsed = perf_counter() - started
    peak = None
    if trace:
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak = int(peak)
    return value, error, elapsed, peak, rss_before, _rss()


def _cell(plan, size, seed, ranker, calibrator, features, model) -> dict:
    gen_started = perf_counter()
    frame, _truth = generate_synthetic_mempool(
        size,
        seed,
        capacity_vb=CAPACITY,
        max_depth=plan["max_depth"],
        fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"],
        conflict_rate=plan["conflict_rate"],
    )
    generation_seconds = perf_counter() - gen_started
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY}
    scores, score_seconds = _score(frame, ranker, features, calibrator)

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
            "runtime": {},
        }

    def fee(trace: bool):
        return select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=trace)

    def ai(trace: bool):
        return build_dependency_aware_ai_block(
            frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph, trace_memory=trace,
        )

    def hybrid(trace: bool):
        return select_hybrid_repair(
            frame, capacity, scores, model=model, graph=graph, engine="cached", adaptive=True, trace_memory=trace,
        )

    strategies = {}
    for name, builder in (
        ("miner", miner),
        ("ancestor_fee_rate", lambda: fee(False)),
        ("ai", lambda: ai(False)),
        ("hybrid_repair", lambda: hybrid(False)),
    ):
        value, error, elapsed, _peak, _before, rss = _timed(builder, trace=False)
        item = _view(value, error, elapsed, None, rss, size)
        if name == "miner" and item.get("validation_status") != "pass":
            item["total_fee_satoshis"] = None
            item["fee_comparable"] = False
        else:
            item["fee_comparable"] = item.get("validation_status") in {"pass", "empty"}
        strategies[name] = {"wall": item}

    for name, builder in (
        ("ancestor_fee_rate", lambda: fee(True)),
        ("ai", lambda: ai(True)),
        ("hybrid_repair", lambda: hybrid(True)),
    ):
        value, error, elapsed, peak, _before, rss = _timed(builder, trace=True)
        strategies[name]["traced"] = _view(value, error, elapsed, peak, rss, size)

    for name in ("hybrid_repair",):
        for mode in ("wall", "traced"):
            item = strategies[name][mode]
            if item.get("end_to_end_seconds") is None:
                continue
            combined = float(item["end_to_end_seconds"]) + score_seconds
            item["end_to_end_including_shared_score_seconds"] = combined
            item["input_per_second_including_shared_score"] = None if combined <= 0 else size / combined

    fee_wall = strategies["ancestor_fee_rate"]["wall"].get("total_fee_satoshis")
    ai_wall = strategies["ai"]["wall"].get("total_fee_satoshis")
    for name, item in strategies.items():
        wall = item["wall"]
        wall["fee_difference_vs_ancestor_fee_rate"] = None
        wall["fee_difference_vs_ai"] = None
        if wall.get("fee_comparable") and fee_wall is not None and wall.get("total_fee_satoshis") is not None and name != "miner":
            wall["fee_difference_vs_ancestor_fee_rate"] = float(wall["total_fee_satoshis"]) - float(fee_wall)
        if wall.get("fee_comparable") and ai_wall is not None and wall.get("total_fee_satoshis") is not None and name not in {"miner", "ai"}:
            wall["fee_difference_vs_ai"] = float(wall["total_fee_satoshis"]) - float(ai_wall)
    return {
        "plan": plan["name"],
        "n": size,
        "seed": seed,
        "capacity_vb": CAPACITY,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "status": "completed" if all(item["wall"].get("status") != "failed" for item in strategies.values()) else "failed",
        "generation_seconds": round(generation_seconds, 6),
        "graph_seconds": round(graph_seconds, 6),
        "score_seconds": round(score_seconds, 6),
        "score_timing": "Feature generation and model scoring for the shared score dict. Outside strategy end-to-end timers. Not traced.",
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
                wall = ((row.get("strategies") or {}).get("hybrid_repair") or {}).get("wall") or {}
                print(f"  status {row.get('status')} hybrid_wall {wall.get('end_to_end_seconds')} fee {wall.get('total_fee_satoshis')}", flush=True)
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "experiment": "hybrid_paired_scalability",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "capacity_vb": CAPACITY,
        "sizes": list(SIZES),
        "seeds": list(SEEDS),
        "plans": [plan["name"] for plan in PLANS],
        "expected": len(SIZES) * len(PLANS) * len(SEEDS),
        "completed": sum(1 for row in rows if row.get("status") == "completed"),
        "failed": sum(1 for row in rows if row.get("status") == "failed"),
        "throughput": "input_per_second is pool size divided by that strategy's end-to-end seconds for the named mode. Not Bitcoin network TPS.",
        "memory": "peak_traced_bytes is tracemalloc for the traced call only. rss_after_bytes is process working set after the call.",
        "percentile": "Three seeds support a median. They do not support a 95th percentile.",
        "miner": "Miner fee is null when prototype validation is not pass.",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"completed {summary['completed']} / {summary['expected']}")


if __name__ == "__main__":
    main()
