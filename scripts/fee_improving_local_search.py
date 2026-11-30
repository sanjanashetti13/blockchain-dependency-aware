"""Pilot for bounded fee-improving local search.

Writes only experiment_outputs/fee_improving_local_search/.
Does not change the ancestor selector, the AI block, or earlier outputs.

The continuation rule is fixed here before the pilot runs. The full matrix
is not started unless at least two pilot cells improve and the median
improvement is at least 0.1 percent. Dust gains are not a reason to expand.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import statistics
import sys
import traceback
from ctypes import wintypes
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import _score_pool_for_ai  # noqa: E402
from config import HYBRID_SCORE_COL  # noqa: E402
from dependency_graph import build_dependency_graph  # noqa: E402
from fee_local_search import (  # noqa: E402
    MAX_ACCEPTED,
    MAX_CANDIDATES_PER_ROUND,
    MAX_DROPS,
    MAX_EVALUATED,
    TIME_LIMIT_SECONDS,
    select_fee_improving_local_search,
)
from model_registry import describe_models, load_active_models  # noqa: E402
from synthetic_mempool import generate_synthetic_mempool  # noqa: E402

OUTPUT = ROOT / "experiment_outputs" / "fee_improving_local_search"
PROTECTED = (
    ROOT / "experiment_outputs" / "adaptive_ai_evaluation",
    ROOT / "experiment_outputs" / "ancestor_ai_revenue_gap_diagnostic",
    ROOT / "experiment_outputs" / "hybrid_repair_value_experiment",
    ROOT / "experiment_outputs" / "hybrid_seed_reuse_ablation",
    ROOT / "experiment_outputs" / "hybrid_wallclock_scalability",
    ROOT / "experiment_outputs" / "hybrid_scalability",
    ROOT / "experiment_outputs" / "scalability_primary",
)
CAPACITY_VB = 1_000_000
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}
# Beyond the adaptive experiment's development seeds 11001-11003 and held-out 12001-12003.
PILOT_SEED = 13001
MIN_IMPROVED_CELLS = 2
MIN_MEDIAN_PERCENT = 0.1
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)


def refuse_protected(path: Path) -> None:
    resolved = path.resolve()
    for protected in PROTECTED:
        if resolved == protected.resolve():
            raise RuntimeError(f"Refusing to write the protected directory {protected}.")
    if resolved.name != "fee_improving_local_search":
        raise RuntimeError(f"Unexpected output directory {resolved}.")


def reliable_fee(validation: dict | None) -> float | None:
    if not validation or validation.get("status") not in {"pass", "empty"}:
        return None
    if not validation.get("total_fee_reliable"):
        return None
    fee = validation.get("total_fee_satoshis")
    return None if fee is None else float(fee)


def percentage_change(new: float | None, base: float | None) -> float | None:
    if new is None or base is None or base == 0:
        return None
    return 100.0 * (float(new) - float(base)) / float(base)


def _rss() -> int | None:
    try:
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


def _scores(frame, ranker, features, calibrator) -> tuple[dict[str, float], float]:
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
                scores[str(txid)] = number
    return scores, elapsed


def _pack(result: dict, rss_before: int | None, rss_after: int | None) -> dict:
    validation = result.get("validation") or {}
    fee = result.get("total_fee_satoshis") if result.get("status") == "success" else None
    baseline_fee = (result.get("baseline") or {}).get("total_fee_satoshis")
    size = validation.get("total_size") if fee is not None else None
    search = result.get("search") or {}
    runtime = result.get("runtime") or {}
    return {
        "status": result.get("status"),
        "error": result.get("error"),
        "optimal": False,
        "validation_status": validation.get("status"),
        "order_violation_count": len(validation.get("order_violations") or []),
        "conflict_count": len(validation.get("conflicts") or []),
        "baseline_fee_satoshis": baseline_fee,
        "total_fee_satoshis": fee,
        "fee_delta_satoshis": None if fee is None or baseline_fee is None else float(fee) - float(baseline_fee),
        "fee_delta_percent": percentage_change(fee, baseline_fee),
        "tx_count": None if fee is None else len(result.get("txids") or []),
        "total_size": size,
        "capacity_utilization": None if size is None else float(size) / CAPACITY_VB,
        "block_hash": result.get("block_hash"),
        "matches_baseline": search.get("matches_baseline"),
        "stop_reason": search.get("stop_reason"),
        "candidates_generated": search.get("candidates_generated"),
        "candidates_evaluated": search.get("candidates_evaluated"),
        "feasible_moves": search.get("feasible_moves"),
        "invalid_moves": search.get("invalid_moves"),
        "rejected_not_strictly_better": search.get("rejected_not_strictly_better"),
        "accepted_improvements": search.get("accepted_improvements"),
        "accepted_by_move": search.get("accepted_by_move"),
        "fee_trajectory": search.get("fee_trajectory"),
        "baseline_seconds": runtime.get("baseline_seconds"),
        "generation_seconds": runtime.get("generation_seconds"),
        "evaluation_seconds": runtime.get("evaluation_seconds"),
        "search_seconds": runtime.get("search_seconds"),
        "total_seconds": runtime.get("total_seconds"),
        "evaluations_per_second": None
        if not search.get("candidates_evaluated") or not runtime.get("search_seconds")
        else float(search["candidates_evaluated"]) / float(runtime["search_seconds"]),
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "rss_note": "Post-call working set, not a peak.",
    }


def _cell(plan, ranker, features, calibrator) -> dict:
    load_started = perf_counter()
    frame, _truth = generate_synthetic_mempool(
        20_000, PILOT_SEED, capacity_vb=CAPACITY_VB,
        max_depth=plan["max_depth"], fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"], conflict_rate=plan["conflict_rate"],
    )
    load_seconds = perf_counter() - load_started
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    scores, score_seconds = _scores(frame, ranker, features, calibrator)
    variants = {}
    for name, proposal in (("fee_rate", "fee_rate"), ("ml_score", "ml_score")):
        before = _rss()
        result = select_fee_improving_local_search(
            frame, CAPACITY, graph=graph, scores=scores, proposal=proposal,
        )
        after = _rss()
        packed = _pack(result, before, after)
        extra = score_seconds if proposal == "ml_score" else 0.0
        packed["workflow_seconds"] = load_seconds + graph_seconds + extra + float(packed["total_seconds"] or 0)
        packed["input_transactions_per_workflow_second"] = 20_000 / packed["workflow_seconds"] if packed["workflow_seconds"] else None
        packed["throughput_is_not_network_tps"] = True
        if packed["fee_delta_satoshis"] is not None and packed["search_seconds"]:
            packed["satoshis_per_extra_second"] = float(packed["fee_delta_satoshis"]) / float(packed["search_seconds"])
        else:
            packed["satoshis_per_extra_second"] = None
        variants[name] = packed
    fee_delta = variants["fee_rate"]["fee_delta_satoshis"]
    if fee_delta is not None and fee_delta < -1e-6:
        raise RuntimeError(f"{plan['name']} fee-rate search finished below its baseline.")
    return {
        "status": "completed",
        "cohort": "pilot",
        "plan": plan["name"],
        "n": 20_000,
        "seed": PILOT_SEED,
        "capacity_vb": CAPACITY_VB,
        "capacity_note": "Project experimental virtual-size limit of 1,000,000 vB.",
        "load_seconds": load_seconds,
        "graph_seconds": graph_seconds,
        "feature_and_inference_seconds": score_seconds,
        "variants": variants,
    }


def _stat(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def summarize(rows: list[dict]) -> dict:
    completed = [row for row in rows if row.get("status") == "completed"]
    out = {"completed": len(completed), "failed": sum(1 for row in rows if row.get("status") == "failed")}
    for name in ("fee_rate", "ml_score"):
        deltas, percents, searches, improved = [], [], [], 0
        below = 0
        for row in completed:
            item = (row.get("variants") or {}).get(name) or {}
            delta = item.get("fee_delta_satoshis")
            if delta is None:
                continue
            deltas.append(float(delta))
            if float(delta) > 1e-6:
                improved += 1
            if float(delta) < -1e-6:
                below += 1
            if item.get("fee_delta_percent") is not None:
                percents.append(float(item["fee_delta_percent"]))
            if item.get("search_seconds") is not None:
                searches.append(float(item["search_seconds"]))
        out[name] = {
            "compared": len(deltas),
            "higher": improved,
            "equal": sum(1 for value in deltas if abs(value) <= 1e-6),
            "lower": below,
            "fee_delta_satoshis": _stat(deltas),
            "fee_delta_percent": _stat(percents),
            "search_seconds": _stat(searches),
            "invariant_never_below_baseline": below == 0,
        }
    improved_cells = out.get("fee_rate", {}).get("higher", 0)
    median_percent = ((out.get("fee_rate") or {}).get("fee_delta_percent") or {}).get("median")
    expand = improved_cells >= MIN_IMPROVED_CELLS and median_percent is not None and median_percent >= MIN_MEDIAN_PERCENT
    out["continue_to_full_matrix"] = expand
    out["continuation_rule"] = {
        "minimum_improved_cells": MIN_IMPROVED_CELLS,
        "minimum_median_percent": MIN_MEDIAN_PERCENT,
        "reason": "At least two pilot cells must improve, and the median gain must be at least 0.1 percent.",
    }
    out["significance_test"] = "not_run"
    return out


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not args.pilot:
        raise SystemExit("Pass --pilot. The full matrix is not run unless the pilot report says to continue.")
    refuse_protected(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    described = describe_models()
    _regressor, ranker, calibrator, features = load_active_models()
    rows_path = OUTPUT / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row.get("plan"), row.get("seed")))
    for plan in PLANS:
        if (plan["name"], PILOT_SEED) in done:
            continue
        print(f"start {plan['name']}", flush=True)
        try:
            row = _cell(plan, ranker, features, calibrator)
        except Exception:
            row = {"status": "failed", "cohort": "pilot", "plan": plan["name"], "n": 20_000, "seed": PILOT_SEED, "error": traceback.format_exc()}
        with rows_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{plan['name']} {row.get('status')}", flush=True)
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": {name: _lib(name) for name in ("numpy", "pandas", "xgboost", "scikit-learn")},
        "model": {"active_version": described.get("active_version"), "predictions_are_validated": described.get("predictions_are_validated")},
        "configuration": {
            "max_accepted": MAX_ACCEPTED,
            "max_candidates_per_round": MAX_CANDIDATES_PER_ROUND,
            "max_drops": MAX_DROPS,
            "max_evaluated": MAX_EVALUATED,
            "time_limit_seconds": TIME_LIMIT_SECONDS,
            "seed": PILOT_SEED,
            "n": 20_000,
            "capacity_vb": CAPACITY_VB,
        },
        "summary": summarize(rows),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _lib(name: str) -> str | None:
    try:
        return version(name)
    except Exception:
        return None


if __name__ == "__main__":
    run()
