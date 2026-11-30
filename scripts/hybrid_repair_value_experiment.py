"""Fee value of hybrid repair versus its AI seed and ancestor fee-rate.

Writes only experiment_outputs/hybrid_repair_value_experiment/.
Does not modify selectors, models, the database, or earlier experiment directories.

tracemalloc is off. Capacity is the project's 1,000,000 vB experimental limit,
not Bitcoin's consensus weight limit. Validation is the prototype candidate
check. Hybrid optimal stays false. One row per seed is not a significance test.
Synthetic generation time is stored separately and is not part of workflow time.
"""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import _score_pool_for_ai
from candidate_validation import validate_candidate
from config import HYBRID_SCORE_COL
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate, select_dependency_ml
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_repair_value_experiment"
PROTECTED = (
    ROOT / "experiment_outputs" / "hybrid_wallclock_scalability",
    ROOT / "experiment_outputs" / "hybrid_scalability",
    ROOT / "experiment_outputs" / "hybrid_seed_reuse_ablation",
    ROOT / "experiment_outputs" / "scalability_primary",
    ROOT / "experiment_outputs" / "hybrid_stage_profile",
    ROOT / "experiment_outputs" / "hybrid_performance_optimization",
    ROOT / "experiment_outputs" / "full_dataset_dashboard_audit",
)
CAPACITY_VB = 1_000_000
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}
SEEDS = (11001, 11002, 11003)
GENERATION_LIMIT_SECONDS = 1200.0
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)
SIZES = (20_000, 100_000)


def refuse_protected(path: Path) -> None:
    resolved = path.resolve()
    for protected in PROTECTED:
        if resolved == protected.resolve():
            raise RuntimeError(f"Refusing to write the protected directory {protected}.")
    if resolved.name != "hybrid_repair_value_experiment":
        raise RuntimeError(f"Unexpected output directory {resolved}.")


def ordered_id_sha256(txids: list[str]) -> str:
    payload = "\n".join(str(txid) for txid in txids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def valid_fee(validation: dict | None) -> float | None:
    """Revenue only when the prototype check passes and the fee is reliable."""
    if not validation:
        return None
    if validation.get("status") not in {"pass", "empty"}:
        return None
    if not validation.get("total_fee_reliable"):
        return None
    fee = validation.get("total_fee_satoshis")
    if fee is None:
        return None
    return float(fee)


def percentage_change(new: float | None, base: float | None) -> float | None:
    if new is None or base is None or base == 0:
        return None
    return 100.0 * (new - base) / base


def _stat(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "count": len(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def summarize(rows: list[dict]) -> dict:
    completed = [row for row in rows if row.get("status") == "completed"]
    comparable = []
    for row in completed:
        ai = (row.get("candidates") or {}).get("ai_seed") or {}
        hybrid = (row.get("candidates") or {}).get("hybrid_repair") or {}
        fee_rate = (row.get("candidates") or {}).get("ancestor_fee_rate") or {}
        ai_fee = ai.get("total_fee_satoshis")
        hybrid_fee = hybrid.get("total_fee_satoshis")
        fee_rate_fee = fee_rate.get("total_fee_satoshis")
        gain = None if ai_fee is None or hybrid_fee is None else hybrid_fee - ai_fee
        comparable.append({
            "plan": row.get("plan"),
            "n": row.get("n"),
            "seed": row.get("seed"),
            "ai_fee": ai_fee,
            "hybrid_fee": hybrid_fee,
            "fee_rate_fee": fee_rate_fee,
            "gain": gain,
            "gain_pct": percentage_change(hybrid_fee, ai_fee),
            "versus_fee_rate": None if fee_rate_fee is None or hybrid_fee is None else hybrid_fee - fee_rate_fee,
            "versus_fee_rate_pct": percentage_change(hybrid_fee, fee_rate_fee),
            "repair_seconds": (row.get("hybrid") or {}).get("repair_seconds"),
            "accepted": (row.get("hybrid") or {}).get("accepted_repairs"),
            "ai_valid": ai.get("validation_status") in {"pass", "empty"},
            "hybrid_valid": hybrid.get("validation_status") in {"pass", "empty"},
            "fee_rate_valid": fee_rate.get("validation_status") in {"pass", "empty"},
        })
    both = [item for item in comparable if item["gain"] is not None]
    gains = [item["gain"] for item in both]
    gain_pcts = [item["gain_pct"] for item in both if item["gain_pct"] is not None]
    improved = sum(item["gain"] > 1e-6 for item in both)
    unchanged = sum(abs(item["gain"]) <= 1e-6 for item in both)
    decreased = sum(item["gain"] < -1e-6 for item in both)
    versus = [item for item in comparable if item["versus_fee_rate"] is not None]
    repair_times = [item["repair_seconds"] for item in comparable if item["repair_seconds"] is not None]
    per_accept = []
    for item in comparable:
        accepted = item["accepted"] or 0
        if accepted > 0 and item["repair_seconds"] is not None:
            per_accept.append(1000.0 * float(item["repair_seconds"]) / accepted)
    groups = []
    seen = []
    for item in comparable:
        key = (item["plan"], item["n"])
        if key not in seen:
            seen.append(key)
    for plan, size in seen:
        group = [item for item in comparable if item["plan"] == plan and item["n"] == size]
        group_both = [item for item in group if item["gain"] is not None]
        group_versus = [item for item in group if item["versus_fee_rate"] is not None]
        groups.append({
            "plan": plan,
            "n": size,
            "cells": len(group),
            "hybrid_higher_than_ai": sum(item["gain"] > 1e-6 for item in group_both),
            "hybrid_tied_ai": sum(abs(item["gain"]) <= 1e-6 for item in group_both),
            "hybrid_lower_than_ai": sum(item["gain"] < -1e-6 for item in group_both),
            "gain_satoshis": _stat([item["gain"] for item in group_both]),
            "gain_percent": None if not any(item["gain_pct"] is not None for item in group_both) else _stat([item["gain_pct"] for item in group_both if item["gain_pct"] is not None]),
            "hybrid_higher_than_fee_rate": sum(item["versus_fee_rate"] > 1e-6 for item in group_versus),
            "hybrid_tied_fee_rate": sum(abs(item["versus_fee_rate"]) <= 1e-6 for item in group_versus),
            "hybrid_lower_than_fee_rate": sum(item["versus_fee_rate"] < -1e-6 for item in group_versus),
            "repair_seconds": _stat([item["repair_seconds"] for item in group if item["repair_seconds"] is not None]),
        })
    both_count = len(both)
    return {
        "completed": len(completed),
        "failed": sum(row.get("status") == "failed" for row in rows),
        "skipped": sum(row.get("status") == "skipped" for row in rows),
        "rows": len(rows),
        "valid_ai_and_hybrid": sum(item["ai_valid"] and item["hybrid_valid"] for item in comparable),
        "valid_fee_rate": sum(item["fee_rate_valid"] for item in comparable),
        "fee_compared_with_ai": both_count,
        "hybrid_improves_on_ai": improved,
        "hybrid_unchanged_vs_ai": unchanged,
        "hybrid_decreases_vs_ai": decreased,
        "improve_percent_of_compared": None if both_count == 0 else 100.0 * improved / both_count,
        "unchanged_percent_of_compared": None if both_count == 0 else 100.0 * unchanged / both_count,
        "decrease_percent_of_compared": None if both_count == 0 else 100.0 * decreased / both_count,
        "absolute_gain_satoshis": _stat(gains),
        "percentage_gain": None if not gain_pcts else {
            **_stat(gain_pcts),
            "median": statistics.median(gain_pcts),
        },
        "repair_seconds": _stat(repair_times),
        "milliseconds_per_accepted_repair": _stat(per_accept),
        "compared_with_fee_rate": len(versus),
        "hybrid_higher_than_fee_rate": sum(item["versus_fee_rate"] > 1e-6 for item in versus),
        "hybrid_tied_fee_rate": sum(abs(item["versus_fee_rate"]) <= 1e-6 for item in versus),
        "hybrid_lower_than_fee_rate": sum(item["versus_fee_rate"] < -1e-6 for item in versus),
        "fee_rate_difference_satoshis": _stat([item["versus_fee_rate"] for item in versus]),
        "fee_rate_difference_percent": _stat([item["versus_fee_rate_pct"] for item in versus if item["versus_fee_rate_pct"] is not None]),
        "groups": groups,
    }


def _versions() -> dict[str, str]:
    found = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pandas", "xgboost", "scikit-learn"):
        try:
            found[name] = version(name)
        except Exception:
            found[name] = "unavailable"
    return found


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


def _checked(name: str, result: dict | None, error: str | None, frame, graph, call_seconds: float) -> dict:
    validation = None
    check_seconds = None
    txids: list[str] = []
    if result is not None and not error:
        txids = [str(txid) for txid in result.get("txids") or []]
        started = perf_counter()
        validation = validate_candidate(frame, txids, CAPACITY, graph)
        check_seconds = perf_counter() - started
    fee = valid_fee(validation)
    valid = validation is not None and validation.get("status") in {"pass", "empty"}
    size = validation.get("total_size") if valid else None
    runtime = (result or {}).get("runtime") or {}
    return {
        "name": name,
        "status": None if result is None else result.get("status"),
        "error": error,
        "optimal": False if result is None else result.get("optimal"),
        "validation_status": None if validation is None else validation.get("status"),
        "consensus_validation": None if validation is None else validation.get("consensus_validation"),
        "validation_label": None if validation is None else validation.get("label"),
        "order_violation_count": None if validation is None else len(validation.get("order_violations") or []),
        "conflict_count": None if validation is None else len(validation.get("conflicts") or []),
        "total_fee_satoshis": fee,
        "tx_count": len(txids) if valid else None,
        "total_size": size,
        "capacity_utilization": None if size is None else float(size) / CAPACITY_VB,
        "ordered_id_sha256": ordered_id_sha256(txids) if valid else None,
        "call_seconds": call_seconds,
        "independent_validation_seconds": check_seconds,
        "selection_seconds": runtime.get("selection_seconds"),
        "final_order_seconds": runtime.get("final_order_seconds"),
        "builder_validation_seconds": runtime.get("validation_seconds"),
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
            found.add((row.get("plan"), row.get("n"), row.get("seed")))
    return found


def _cell(plan, size, seed, ranker, calibrator, features, model) -> dict:
    load_started = perf_counter()
    frame, _truth = generate_synthetic_mempool(
        size, seed, capacity_vb=CAPACITY_VB,
        max_depth=plan["max_depth"], fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"], conflict_rate=plan["conflict_rate"],
    )
    load_seconds = perf_counter() - load_started
    if load_seconds > GENERATION_LIMIT_SECONDS:
        return {
            "plan": plan["name"], "n": size, "seed": seed, "status": "skipped",
            "skip_reason": f"Generation took {load_seconds:.1f}s, above {GENERATION_LIMIT_SECONDS:.0f}s.",
            "load_seconds": load_seconds,
        }
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    scores, score_seconds = _scores(frame, ranker, features, calibrator)

    fee_started = perf_counter()
    try:
        fee_result = select_dependency_fee_rate(frame, CAPACITY, graph=graph, trace_memory=False)
        fee_error = None
    except Exception as exc:
        fee_result = None
        fee_error = str(exc)
    fee_call = perf_counter() - fee_started

    ai_started = perf_counter()
    try:
        ai_result = select_dependency_ml(frame, CAPACITY, scores, model=model, graph=graph, trace_memory=False)
        ai_error = None
    except Exception as exc:
        ai_result = None
        ai_error = str(exc)
    ai_call = perf_counter() - ai_started
    ai_checked = _checked("ai_seed", ai_result, ai_error, frame, graph, ai_call)
    ai_ids = [str(txid) for txid in (ai_result or {}).get("txids") or []] if ai_checked["validation_status"] in {"pass", "empty"} else []

    hybrid_result = None
    hybrid_error = None
    hybrid_call = 0.0
    if not ai_ids:
        hybrid_error = "AI seed did not validate, so repair was not given a seed."
    else:
        hybrid_started = perf_counter()
        try:
            hybrid_result = select_hybrid_repair(
                frame, CAPACITY, scores, model=model, graph=graph,
                seed_txids=ai_ids, engine="cached", adaptive=size >= 20_000, trace_memory=False,
            )
        except Exception as exc:
            hybrid_error = str(exc)
        hybrid_call = perf_counter() - hybrid_started
    hybrid_checked = _checked("hybrid_repair", hybrid_result, hybrid_error, frame, graph, hybrid_call)
    fee_checked = _checked("ancestor_fee_rate", fee_result, fee_error, frame, graph, fee_call)
    repair = (hybrid_result or {}).get("repair") if isinstance((hybrid_result or {}).get("repair"), dict) else {}
    runtime = (hybrid_result or {}).get("runtime") or {}
    seed_source = None if hybrid_result is None else hybrid_result.get("seed_source")
    workflow = score_seconds + fee_call + ai_call + hybrid_call
    status = "completed"
    if fee_error or ai_error or hybrid_error:
        status = "failed"
    return {
        "plan": plan["name"],
        "n": size,
        "seed": seed,
        "capacity_vb": CAPACITY_VB,
        "capacity_note": "Project experimental vbyte limit. Not the Bitcoin consensus weight limit.",
        "status": status,
        "measurement": "wall_clock",
        "trace_memory": False,
        "validation_note": "prototype_candidate_check. consensus_validation is false.",
        "load_seconds": load_seconds,
        "graph_seconds": graph_seconds,
        "score_seconds": score_seconds,
        "workflow_seconds": workflow,
        "workflow_definition": "score_seconds + ancestor fee-rate call + AI selection call + seeded hybrid call. Excludes synthetic generation, graph construction, and the extra independent validation passes.",
        "candidates": {
            "ancestor_fee_rate": fee_checked,
            "ai_seed": ai_checked,
            "hybrid_repair": hybrid_checked,
        },
        "hybrid": {
            "seed_source": seed_source,
            "verified_seed_reused": seed_source == "provided_ai_selection",
            "seed_ids_sha256": ordered_id_sha256(ai_ids) if ai_ids else None,
            "final_matches_seed": bool(ai_ids) and hybrid_checked.get("ordered_id_sha256") == ordered_id_sha256(ai_ids),
            "reverted_to_seed": repair.get("reverted_to_seed"),
            "seed_check_seconds": runtime.get("seed_seconds"),
            "repair_seconds": runtime.get("repair_seconds"),
            "hybrid_call_seconds": runtime.get("total_seconds"),
            "repair_validation_seconds": repair.get("validation_seconds"),
            "repair_validations": repair.get("validations"),
            "candidates_considered": repair.get("candidates_considered"),
            "feasible_candidates": repair.get("feasible_candidates"),
            "accepted_repairs": repair.get("accepted"),
            "stopped_reason": repair.get("stopped_reason"),
            "best_fee_satoshis": repair.get("best_fee_satoshis") if hybrid_checked.get("total_fee_satoshis") is not None else None,
            "initial_fee_satoshis": repair.get("initial_fee_satoshis") if ai_checked.get("total_fee_satoshis") is not None else None,
            "fee_trajectory": repair.get("fee_trajectory"),
            "budget": {
                "max_iterations": repair.get("max_iterations"),
                "max_candidates": repair.get("max_candidates"),
                "max_drop_packages": repair.get("max_drop_packages"),
                "time_limit_seconds": repair.get("time_limit_seconds"),
                "patience": repair.get("patience"),
                "stagnation_attempts": repair.get("stagnation_attempts"),
                "budget_basis": repair.get("budget_basis"),
                "engine": repair.get("engine"),
                "adaptive": repair.get("adaptive"),
            },
            "fee_gain_satoshis": None if ai_checked.get("total_fee_satoshis") is None or hybrid_checked.get("total_fee_satoshis") is None else hybrid_checked["total_fee_satoshis"] - ai_checked["total_fee_satoshis"],
            "fee_gain_percent": percentage_change(hybrid_checked.get("total_fee_satoshis"), ai_checked.get("total_fee_satoshis")),
            "optimal": hybrid_checked.get("optimal"),
        },
    }


def _report(summary: dict, versions: dict) -> str:
    gain = summary.get("absolute_gain_satoshis") or {}
    pct = summary.get("percentage_gain") or {}
    repair = summary.get("repair_seconds") or {}
    diff = summary.get("fee_rate_difference_satoshis") or {}
    lines = [
        "# Hybrid repair value",
        "",
        "Prototype validation only. Capacity is 1,000,000 experimental vbytes, not Bitcoin consensus weight. Hybrid is not labeled optimal. Synthetic pools are not live Bitcoin traffic. Three seeds are not a significance test.",
        "",
        f"Python {versions.get('python')} on {versions.get('platform')}. NumPy {versions.get('numpy')}, pandas {versions.get('pandas')}, XGBoost {versions.get('xgboost')}, scikit-learn {versions.get('scikit-learn')}.",
        "",
        f"Completed {summary['completed']}, failed {summary['failed']}, skipped {summary['skipped']}, rows {summary['rows']}.",
        f"Valid AI and hybrid candidates: {summary['valid_ai_and_hybrid']}. Fee comparisons with the AI seed: {summary['fee_compared_with_ai']}.",
        "",
        "## AI seed versus hybrid repair",
        "",
        f"Higher fee: {summary['hybrid_improves_on_ai']} ({summary['improve_percent_of_compared']}%). Unchanged: {summary['hybrid_unchanged_vs_ai']} ({summary['unchanged_percent_of_compared']}%). Lower: {summary['hybrid_decreases_vs_ai']} ({summary['decrease_percent_of_compared']}%).",
        f"Absolute gain satoshis: median {gain.get('median')}, mean {gain.get('mean')}, min {gain.get('minimum')}, max {gain.get('maximum')}.",
        f"Percentage gain versus the AI seed: median {pct.get('median')}, mean {pct.get('mean')}, min {pct.get('minimum')}, max {pct.get('maximum')}. A missing percentage means the AI fee was zero or unavailable.",
        f"Repair-loop seconds: median {repair.get('median')}, mean {repair.get('mean')}, min {repair.get('minimum')}, max {repair.get('maximum')}.",
        f"Milliseconds per accepted repair, only where at least one repair was accepted: {summary.get('milliseconds_per_accepted_repair')}.",
        "",
        "## Ancestor fee-rate versus hybrid",
        "",
        f"Compared cells: {summary['compared_with_fee_rate']}. Hybrid higher: {summary['hybrid_higher_than_fee_rate']}. Tie: {summary['hybrid_tied_fee_rate']}. Hybrid lower: {summary['hybrid_lower_than_fee_rate']}.",
        f"Hybrid minus ancestor fee-rate satoshis: {diff}.",
        f"Percentage difference: {summary.get('fee_rate_difference_percent')}.",
        "",
        "## By structure and size",
        "",
    ]
    for group in summary.get("groups") or []:
        lines.append(
            f"- {group['plan']} n={group['n']}: cells {group['cells']}, "
            f"vs AI +/0/- {group['hybrid_higher_than_ai']}/{group['hybrid_tied_ai']}/{group['hybrid_lower_than_ai']}, "
            f"vs fee-rate +/0/- {group['hybrid_higher_than_fee_rate']}/{group['hybrid_tied_fee_rate']}/{group['hybrid_lower_than_fee_rate']}, "
            f"gain {group['gain_satoshis']}."
        )
    higher_than_fee = summary["hybrid_higher_than_fee_rate"]
    max_pct = pct.get("maximum")
    material = max_pct is not None and max_pct >= 1.0 and higher_than_fee > 0
    if material:
        recommendation = "A gain of at least 1% that also beat ancestor fee-rate appeared. Inspect those cells before any production change. This pilot alone is not that change."
    else:
        recommendation = "Keep hybrid experimental. Measured repair gains over the AI seed, where present, stay well below a 1% material bar or do not beat ancestor fee-rate. Do not change the production selector on this pilot."
    lines.extend(["", "## Recommendation", "", recommendation, ""])
    return "\n".join(lines)


def main() -> None:
    refuse_protected(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sink = OUTPUT / "rows.jsonl"
    done = _done(sink)
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    warmup, _truth = generate_synthetic_mempool(400, SEEDS[0], capacity_vb=CAPACITY_VB, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)
    select_dependency_fee_rate(warmup, CAPACITY, trace_memory=False)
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
                    row = {"plan": plan["name"], "n": size, "seed": seed, "status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
                with sink.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                hybrid = row.get("hybrid") or {}
                print(
                    f"  {row.get('status')} gain={hybrid.get('fee_gain_satoshis')} "
                    f"pct={hybrid.get('fee_gain_percent')} accepted={hybrid.get('accepted_repairs')} "
                    f"stop={hybrid.get('stopped_reason')} reuse={hybrid.get('verified_seed_reused')}",
                    flush=True,
                )
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]
    versions = _versions()
    summary = summarize(rows)
    summary.update({
        "experiment": "hybrid_repair_value_experiment",
        "versions": versions,
        "trace_memory": False,
        "capacity_vb": CAPACITY_VB,
        "seeds": list(SEEDS),
        "plans": [plan["name"] for plan in PLANS],
        "sizes": list(SIZES),
        "expected": len(PLANS) * len(SIZES) * len(SEEDS),
        "generation_limit_seconds": GENERATION_LIMIT_SECONDS,
        "not_consensus_validation": True,
        "not_bitcoin_network_traffic": True,
        "optimal_claimed": False,
    })
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT / "REPORT.md").write_text(_report(summary, versions), encoding="utf-8")
    print(f"completed {summary['completed']} failed {summary['failed']} skipped {summary['skipped']} / {summary['expected']}")


if __name__ == "__main__":
    main()
