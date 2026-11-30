"""Paired evaluation of adaptive ML package exploration.

Writes only experiment_outputs/adaptive_ai_evaluation/.
Does not change the production selectors, models, or earlier experiment files.

The quality and budgeted configurations are fixed in adaptive_ai_selector.py.
This script does not search those values. Development seeds are 11001-11003.
Held-out seeds are 12001-12003 and must be passed explicitly.

tracemalloc stays off. A failed prototype check is not revenue.
Pool rows per second are not Bitcoin network TPS.
The 1,000,000 vB capacity is this project's experimental limit, not a
separate consensus rule. Bitcoin's block weight limit is 4,000,000 weight
units, which is the same 1,000,000 vB figure, but these pools are synthetic.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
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

from adaptive_ai_selector import (  # noqa: E402
    BUDGETED_MAX_CANDIDATES,
    QUALITY_SAFEGUARD_RATIO,
    QUALITY_WINDOW,
    select_adaptive_ai,
    select_fee_rate_window,
    select_unrestricted_fee_scan,
)
from block_builder import _score_pool_for_ai, build_miner_block  # noqa: E402
from candidate_validation import validate_candidate  # noqa: E402
from config import ACTIVE_MODEL_VERSION, BLOCK_SIZE_LIMIT, HYBRID_SCORE_COL  # noqa: E402
from dck_pathwidth import select_pathwidth_exact  # noqa: E402
from dependency_graph import build_dependency_graph  # noqa: E402
from dependency_selector import select_dependency_fee_rate, select_dependency_ml  # noqa: E402
from model_registry import describe_models, load_active_models  # noqa: E402
from synthetic_mempool import generate_synthetic_mempool  # noqa: E402

OUTPUT = ROOT / "experiment_outputs" / "adaptive_ai_evaluation"
PROTECTED = (
    ROOT / "experiment_outputs" / "hybrid_wallclock_scalability",
    ROOT / "experiment_outputs" / "hybrid_scalability",
    ROOT / "experiment_outputs" / "hybrid_seed_reuse_ablation",
    ROOT / "experiment_outputs" / "hybrid_repair_value_experiment",
    ROOT / "experiment_outputs" / "ancestor_ai_revenue_gap_diagnostic",
    ROOT / "experiment_outputs" / "scalability_primary",
    ROOT / "experiment_outputs" / "hybrid_stage_profile",
    ROOT / "experiment_outputs" / "hybrid_performance_optimization",
    ROOT / "experiment_outputs" / "full_dataset_dashboard_audit",
)
CAPACITY_VB = 1_000_000
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}
# Promote the experimental selector only if held-out cells meet both bars.
# These thresholds were chosen before the runs, not after seeing fees.
PROMOTION_FEE_RETENTION = 0.99
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)
DEVELOPMENT_SEEDS = (11001, 11002, 11003)
HELDOUT_SEEDS = (12001, 12002, 12003)


def refuse_protected(path: Path) -> None:
    resolved = path.resolve()
    for protected in PROTECTED:
        if resolved == protected.resolve():
            raise RuntimeError(f"Refusing to write the protected directory {protected}.")
    if resolved.name != "adaptive_ai_evaluation":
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
    """Post-call working set. This is not a peak-memory measurement."""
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
    scores: dict[str, float] = {}
    if "txid" in scored.columns and HYBRID_SCORE_COL in scored.columns:
        for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if txid and number == number:
                scores[txid] = number
    return scores, elapsed


def _checked(name: str, result: dict | None, error: str | None, frame, graph, call_seconds: float, rss_before: int | None, rss_after: int | None) -> dict:
    validation = None
    txids: list[str] = []
    if result is not None and not error:
        txids = [str(txid) for txid in result.get("txids") or []]
        if result.get("validation") and result.get("builder") != "miner":
            validation = result.get("validation")
        else:
            validation = validate_candidate(frame, txids, CAPACITY, graph)
    fee = reliable_fee(validation)
    valid = validation is not None and validation.get("status") in {"pass", "empty"}
    size = validation.get("total_size") if valid else None
    runtime = (result or {}).get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    digest = hashlib.sha256("\n".join(txids).encode("utf-8")).hexdigest() if valid else None
    return {
        "name": name,
        "error": error,
        "optimal": False if result is None else bool(result.get("optimal")),
        "validation_status": None if validation is None else validation.get("status"),
        "consensus_validation": False if validation is None else bool(validation.get("consensus_validation")),
        "order_violation_count": None if validation is None else len(validation.get("order_violations") or []),
        "conflict_count": None if validation is None else len(validation.get("conflicts") or []),
        "total_fee_satoshis": fee,
        "tx_count": len(txids) if valid else None,
        "total_size": size,
        "capacity_utilization": None if size is None else float(size) / CAPACITY_VB,
        "fee_per_vbyte": None if fee is None or not size else float(fee) / float(size),
        "block_hash": digest,
        "call_seconds": call_seconds,
        "selection_seconds": runtime.get("selection_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
        "final_order_seconds": runtime.get("final_order_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "candidates_examined": detail.get("candidates_examined"),
        "stop_reason": detail.get("stop_reason"),
        "ml_preferred_commits": detail.get("ml_preferred_commits"),
        "commits": detail.get("commits"),
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "rss_delta_bytes": None if rss_before is None or rss_after is None else rss_after - rss_before,
    }


def _call(name, function, frame, graph) -> dict:
    before = _rss()
    started = perf_counter()
    try:
        result = function()
        error = None
    except Exception as exc:
        result, error = None, f"{type(exc).__name__}: {exc}"
    elapsed = perf_counter() - started
    after = _rss()
    checked = _checked(name, result, error, frame, graph, elapsed, before, after)
    if name == "miner" and result is not None and error is None:
        checked["builder_note"] = "Miner ignores dependencies. A failed prototype check is not revenue."
    return checked


def _stat(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
    }


def _paired(rows: list[dict], left: str, right: str) -> dict:
    deltas = []
    percents = []
    wins = ties = losses = 0
    for row in rows:
        a = ((row.get("strategies") or {}).get(left) or {}).get("total_fee_satoshis")
        b = ((row.get("strategies") or {}).get(right) or {}).get("total_fee_satoshis")
        if a is None or b is None:
            continue
        delta = float(a) - float(b)
        deltas.append(delta)
        percents.append(percentage_change(a, b))
        if abs(delta) <= 1e-6:
            ties += 1
        elif delta > 0:
            wins += 1
        else:
            losses += 1
    return {
        "left": left,
        "right": right,
        "compared": len(deltas),
        "higher": wins,
        "tie": ties,
        "lower": losses,
        "fee_delta_satoshis": _stat(deltas),
        "fee_delta_percent": _stat([item for item in percents if item is not None]),
        "significance_test": "not_run",
        "significance_reason": "Three seeds per cell, and cells that share a generator family, are too few independent samples for a paired significance claim.",
    }


def summarize(rows: list[dict]) -> dict:
    completed = [row for row in rows if row.get("status") == "completed"]
    strategies = ("miner", "ancestor_fee_rate", "current_ai", "adaptive_quality", "adaptive_budgeted", "fee_rate_window", "unrestricted_fee_scan", "exact")
    by_strategy = {}
    for name in strategies:
        fees, calls, utils = [], [], []
        passed = failed = 0
        for row in completed:
            item = (row.get("strategies") or {}).get(name)
            if not item:
                continue
            if item.get("validation_status") in {"pass", "empty"} and item.get("total_fee_satoshis") is not None:
                passed += 1
                fees.append(float(item["total_fee_satoshis"]))
                if item.get("capacity_utilization") is not None:
                    utils.append(float(item["capacity_utilization"]))
            elif item.get("error") or item.get("validation_status") not in {None, "pass", "empty"}:
                failed += 1
            if item.get("call_seconds") is not None:
                calls.append(float(item["call_seconds"]))
        by_strategy[name] = {
            "validated": passed,
            "failed_or_invalid": failed,
            "fee_satoshis": _stat(fees),
            "call_seconds": _stat(calls),
            "capacity_utilization": _stat(utils),
        }
    groups = []
    seen = []
    for row in completed:
        key = (row.get("cohort"), row.get("plan"), row.get("n"))
        if key not in seen:
            seen.append(key)
    for cohort, plan, size in seen:
        group = [row for row in completed if row.get("cohort") == cohort and row.get("plan") == plan and row.get("n") == size]
        groups.append({
            "cohort": cohort,
            "plan": plan,
            "n": size,
            "cells": len(group),
            "adaptive_quality_vs_ancestor": _paired(group, "adaptive_quality", "ancestor_fee_rate"),
            "adaptive_quality_vs_current_ai": _paired(group, "adaptive_quality", "current_ai"),
            "adaptive_budgeted_vs_ancestor": _paired(group, "adaptive_budgeted", "ancestor_fee_rate"),
            "fee_window_vs_ancestor": _paired(group, "fee_rate_window", "ancestor_fee_rate"),
        })
    heldout = [row for row in completed if row.get("cohort") == "heldout"]
    promotion = _promotion(heldout)
    return {
        "completed": len(completed),
        "failed": sum(1 for row in rows if row.get("status") == "failed"),
        "skipped": sum(1 for row in rows if row.get("status") == "skipped"),
        "strategies": by_strategy,
        "groups": groups,
        "heldout_promotion": promotion,
        "questions": _questions(completed),
    }


def _promotion(heldout: list[dict]) -> dict:
    if not heldout:
        return {"promote_to_default_ai": False, "reason": "No held-out cells have been recorded."}
    retentions = []
    faster = 0
    compared = 0
    for row in heldout:
        adaptive = (row.get("strategies") or {}).get("adaptive_quality") or {}
        ancestor = (row.get("strategies") or {}).get("ancestor_fee_rate") or {}
        if adaptive.get("total_fee_satoshis") is None or ancestor.get("total_fee_satoshis") in {None, 0}:
            continue
        compared += 1
        retentions.append(float(adaptive["total_fee_satoshis"]) / float(ancestor["total_fee_satoshis"]))
        if adaptive.get("call_seconds") is not None and ancestor.get("call_seconds") is not None:
            if float(adaptive["call_seconds"]) < float(ancestor["call_seconds"]):
                faster += 1
    if compared == 0:
        return {"promote_to_default_ai": False, "reason": "Held-out cells had no paired valid fees."}
    median_retention = statistics.median(retentions)
    promote = median_retention >= PROMOTION_FEE_RETENTION and faster == compared and compared >= 6
    return {
        "promote_to_default_ai": promote,
        "compared_cells": compared,
        "median_fee_retention_vs_ancestor": median_retention,
        "cells_faster_than_ancestor_call": faster,
        "required_retention": PROMOTION_FEE_RETENTION,
        "reason": (
            "Held-out median fee retention and a faster selector call on every compared cell."
            if promote
            else "The prespecified bar is median fee retention of at least 99 percent of ancestor fee-rate and a faster selector call on every compared held-out cell."
        ),
    }


def _questions(completed: list[dict]) -> dict:
    def calls(name: str) -> list[float]:
        return [
            float(item["call_seconds"])
            for row in completed
            for item in [(row.get("strategies") or {}).get(name) or {}]
            if item.get("call_seconds") is not None
        ]
    return {
        "runtime_adaptive_vs_ancestor_call_seconds": {
            "adaptive_quality": _stat(calls("adaptive_quality")),
            "ancestor_fee_rate": _stat(calls("ancestor_fee_rate")),
            "unrestricted_fee_scan": _stat(calls("unrestricted_fee_scan")),
            "adaptive_budgeted": _stat(calls("adaptive_budgeted")),
        },
        "note": "Answer the research questions from these paired distributions. Do not treat a single cell as a result.",
    }


def _unrestricted_probe(ranker, calibrator, features, model) -> dict:
    """Full rescan at 2,000 transactions. A 20,000-row rescan did not finish in five minutes."""
    plan = PLANS[0]
    frame, _truth = generate_synthetic_mempool(
        2_000, 11001, capacity_vb=CAPACITY_VB,
        max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0,
    )
    graph = build_dependency_graph(frame)
    scores, _score_seconds = _scores(frame, ranker, features, calibrator)
    ancestor = _call("ancestor_fee_rate", lambda: select_dependency_fee_rate(frame, CAPACITY, graph=graph, trace_memory=False), frame, graph)
    scan = _call("unrestricted_fee_scan", lambda: select_unrestricted_fee_scan(frame, CAPACITY, graph=graph), frame, graph)
    adaptive = _call(
        "adaptive_quality",
        lambda: select_adaptive_ai(frame, CAPACITY, scores, model=model, graph=graph, window=QUALITY_WINDOW, safeguard_ratio=QUALITY_SAFEGUARD_RATIO),
        frame,
        graph,
    )
    return {
        "plan": plan["name"],
        "n": 2_000,
        "seed": 11001,
        "note": "The unrestricted scan is the naive each-round examination baseline. It was not run at 20K or 50K because one 20K attempt was still unfinished after five minutes.",
        "strategies": {"ancestor_fee_rate": ancestor, "unrestricted_fee_scan": scan, "adaptive_quality": adaptive},
    }


def _exact_probe() -> dict:
    """One supported tiny instance. A large pool is not passed to the exact solver."""
    frame, _truth = generate_synthetic_mempool(6, 7, capacity_vb=1_000, max_depth=1, fanout=2, independent_fraction=0.5, conflict_rate=0.0)
    graph = build_dependency_graph(frame)
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 1_000}
    solved = select_pathwidth_exact(frame, capacity, graph=graph, time_limit_seconds=5)
    fee = reliable_fee(solved.get("validation")) if solved.get("validation") else solved.get("total_fee_satoshis")
    if solved.get("status") != "success":
        fee = None
    return {
        "name": "exact",
        "n": 6,
        "seed": 7,
        "status": solved.get("status"),
        "optimal": bool(solved.get("optimal")),
        "total_fee_satoshis": fee if solved.get("optimal") else None,
        "reason": solved.get("error") or solved.get("reason"),
        "note": "Exact MaxDCK is reported only for this 6-transaction instance. It is not run on the 20K or 50K pools.",
    }


def _cell(plan, size, seed, cohort, ranker, calibrator, features, model, include_unrestricted: bool) -> dict:
    started = perf_counter()
    frame, _truth = generate_synthetic_mempool(
        size, seed, capacity_vb=CAPACITY_VB,
        max_depth=plan["max_depth"], fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"], conflict_rate=plan["conflict_rate"],
    )
    load_seconds = perf_counter() - started
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    scores, score_seconds = _scores(frame, ranker, features, calibrator)
    strategies = {}
    strategies["miner"] = _call(
        "miner",
        lambda: {"txids": build_miner_block(frame, fee_col="fee_rate", size_col="vsize_vb", block_size_limit=CAPACITY_VB)["txid"].astype(str).tolist(), "optimal": False, "validation": None, "builder": "miner", "runtime": {}},
        frame,
        graph,
    )
    strategies["ancestor_fee_rate"] = _call(
        "ancestor_fee_rate",
        lambda: select_dependency_fee_rate(frame, CAPACITY, graph=graph, trace_memory=False),
        frame,
        graph,
    )
    strategies["current_ai"] = _call(
        "current_ai",
        lambda: select_dependency_ml(frame, CAPACITY, scores, model=model, graph=graph, trace_memory=False),
        frame,
        graph,
    )
    strategies["adaptive_quality"] = _call(
        "adaptive_quality",
        lambda: select_adaptive_ai(
            frame, CAPACITY, scores, model=model, graph=graph,
            window=QUALITY_WINDOW, safeguard_ratio=QUALITY_SAFEGUARD_RATIO,
        ),
        frame,
        graph,
    )
    strategies["adaptive_budgeted"] = _call(
        "adaptive_budgeted",
        lambda: select_adaptive_ai(
            frame, CAPACITY, scores, model=model, graph=graph,
            window=QUALITY_WINDOW, safeguard_ratio=QUALITY_SAFEGUARD_RATIO,
            max_candidates=BUDGETED_MAX_CANDIDATES,
        ),
        frame,
        graph,
    )
    strategies["fee_rate_window"] = _call(
        "fee_rate_window",
        lambda: select_fee_rate_window(frame, CAPACITY, graph=graph, window=QUALITY_WINDOW),
        frame,
        graph,
    )
    if include_unrestricted:
        strategies["unrestricted_fee_scan"] = _call(
            "unrestricted_fee_scan",
            lambda: select_unrestricted_fee_scan(frame, CAPACITY, graph=graph),
            frame,
            graph,
        )
    workflow = load_seconds + graph_seconds
    for name, item in strategies.items():
        extra = score_seconds if name in {"current_ai", "adaptive_quality", "adaptive_budgeted"} else 0.0
        item["workflow_seconds"] = workflow + extra + float(item["call_seconds"])
        item["input_transactions_per_workflow_second"] = None if item["workflow_seconds"] <= 0 else size / item["workflow_seconds"]
        item["input_transactions_per_second_is_not_network_tps"] = True
    return {
        "status": "completed",
        "cohort": cohort,
        "plan": plan["name"],
        "n": size,
        "seed": seed,
        "capacity_vb": CAPACITY_VB,
        "capacity_note": "Project experimental virtual-size limit of 1,000,000 vB.",
        "load_seconds": load_seconds,
        "graph_seconds": graph_seconds,
        "feature_and_inference_seconds": score_seconds,
        "model_version": model.get("active_version"),
        "strategies": strategies,
        "block_size_limit_config": BLOCK_SIZE_LIMIT,
    }


def _done(path: Path) -> set[tuple]:
    found = set()
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") in {"completed", "failed", "skipped"}:
            found.add((row.get("cohort"), row.get("plan"), row.get("n"), row.get("seed")))
    return found


def _library_versions() -> dict:
    names = ("numpy", "pandas", "xgboost", "scikit-learn")
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except Exception:
            found[name] = None
    return found


def run(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--develop", action="store_true")
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args(argv)
    refuse_protected(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.pilot:
        for plan in PLANS:
            if plan["name"] not in {"independent", "conflicts"}:
                continue
            jobs.append((plan, 20_000, 11001, "pilot", False))
    if args.develop:
        for plan in PLANS:
            for size in (20_000, 50_000):
                for seed in DEVELOPMENT_SEEDS:
                    jobs.append((plan, size, seed, "development", False))
    if args.heldout:
        for plan in PLANS:
            for size in (20_000, 50_000):
                for seed in HELDOUT_SEEDS:
                    jobs.append((plan, size, seed, "heldout", False))
    if not jobs:
        raise SystemExit("Pass --pilot, --develop, and/or --heldout.")
    described = describe_models()
    _regressor, ranker, calibrator, features = load_active_models()
    model = described
    rows_path = OUTPUT / "rows.jsonl"
    done = _done(rows_path)
    exact_path = OUTPUT / "exact_probe.json"
    if args.pilot and not exact_path.exists():
        exact_path.write_text(json.dumps(_exact_probe(), indent=2), encoding="utf-8")
    unrestricted_path = OUTPUT / "unrestricted_probe.json"
    if args.pilot and not unrestricted_path.exists():
        print("unrestricted probe n=2000", flush=True)
        unrestricted_path.write_text(json.dumps(_unrestricted_probe(ranker, calibrator, features, model), indent=2), encoding="utf-8")
    for plan, size, seed, cohort, unrestricted in jobs:
        key = (cohort, plan["name"], size, seed)
        if key in done:
            continue
        print(f"start {cohort} {plan['name']} n={size} seed={seed}", flush=True)
        try:
            row = _cell(plan, size, seed, cohort, ranker, calibrator, features, model, unrestricted)
        except Exception:
            row = {
                "status": "failed",
                "cohort": cohort,
                "plan": plan["name"],
                "n": size,
                "seed": seed,
                "error": traceback.format_exc(),
            }
        with rows_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        done.add(key)
        print(f"{cohort} {plan['name']} n={size} seed={seed} {row.get('status')}", flush=True)
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": _library_versions(),
        "active_model_version": ACTIVE_MODEL_VERSION,
        "model_description": {
            "active_version": described.get("active_version"),
            "model_role": described.get("model_role"),
            "predictions_are_validated": described.get("predictions_are_validated"),
        },
        "configuration": {
            "window": QUALITY_WINDOW,
            "safeguard_ratio": QUALITY_SAFEGUARD_RATIO,
            "budgeted_max_candidates": BUDGETED_MAX_CANDIDATES,
            "capacity_vb": CAPACITY_VB,
            "promotion_fee_retention": PROMOTION_FEE_RETENTION,
            "development_seeds": list(DEVELOPMENT_SEEDS),
            "heldout_seeds": list(HELDOUT_SEEDS),
        },
        "memory_note": "rss_after_bytes is the process working set after the call, not a peak.",
        "summary": summarize(rows),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
