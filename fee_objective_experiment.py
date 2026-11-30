"""Held-out comparison of fee-preserving AI variants.

Production hybrid weights are not changed. Variants were declared before this
run and are not retuned on these seeds.

Held-out seeds 11006, 11007, and 11008 were not used by the phase-2 grid
(11001–11005) or the earlier objective-alignment grid (16101–16102).
Plans: independent, shallow, fanout, conflicts. Pool sizes 400 and 1000.
Capacity 50,000 vB. Synthetic controlled workload, not the Sipa dump.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate, select_fee_rate_with_score_tiebreak
from ml_ablation import _fingerprint, _git, _metrics, _time_arm
from model_registry import describe_models, load_active_models
from synthetic_mempool import STRUCTURES, generate_synthetic_mempool
from block_builder import build_dependency_aware_ai_block

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "experiment_outputs" / "fee_objective_experiment"
CAPACITY_VB = 50_000
SIZES = (400, 1000)
HELD_OUT_SEEDS = (11006, 11007, 11008)
PLANS = ("independent", "shallow", "fanout", "conflicts")
TIMING_REPEATS = 1


def _percent(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline == 0:
        return None
    return (value - baseline) / baseline * 100.0


def run(output: Path = OUTPUT) -> dict[str, Any]:
    if output.resolve() == (ROOT / "experiment_outputs" / "ml_ablation").resolve():
        raise RuntimeError("Refusing to write into the ablation directory.")
    output.mkdir(parents=True, exist_ok=True)
    load_started = perf_counter()
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    model_load_seconds = perf_counter() - load_started
    rows: list[dict[str, Any]] = []
    for size in SIZES:
        for plan_name in PLANS:
            plan = STRUCTURES[plan_name]
            for seed in HELD_OUT_SEEDS:
                frame, _truth = generate_synthetic_mempool(
                    size,
                    seed,
                    capacity_vb=CAPACITY_VB,
                    max_depth=plan["max_depth"],
                    fanout=plan["fanout"],
                    independent_fraction=plan["independent_fraction"],
                    conflict_rate=plan["conflict_rate"],
                )
                graph = build_dependency_graph(frame)
                capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}

                def ancestor(trace: bool) -> dict[str, Any]:
                    return select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=trace)

                def full(trace: bool) -> dict[str, Any]:
                    return build_dependency_aware_ai_block(
                        frame, ranker, features, capacity, calibrator=calibrator, model=model,
                        graph=graph, trace_memory=trace, learned_ranking=True,
                    )

                def tiebreak(trace: bool) -> dict[str, Any]:
                    from block_builder import _score_pool_for_ai
                    from config import HYBRID_SCORE_COL
                    started = perf_counter()
                    pool = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
                    score_seconds = perf_counter() - started
                    scores = {
                        str(txid): float(value)
                        for txid, value in zip(pool["txid"].astype(str), pool[HYBRID_SCORE_COL])
                    }
                    result = select_fee_rate_with_score_tiebreak(frame, capacity, scores, graph=graph, trace_memory=trace)
                    runtime = dict(result.get("runtime") or {})
                    runtime["score_seconds"] = score_seconds
                    runtime["total_seconds"] = float(runtime.get("total_seconds") or 0) + score_seconds
                    result["runtime"] = runtime
                    return result

                def no_latency(trace: bool) -> dict[str, Any]:
                    return build_dependency_aware_ai_block(
                        frame, ranker, features, capacity, calibrator=calibrator, model=model,
                        graph=graph, trace_memory=trace, learned_ranking=True, latency_bonus_weight=0.0,
                    )

                calls: list[tuple[str, Callable[[bool], dict[str, Any]]]] = [
                    ("ancestor_fee_rate", ancestor),
                    ("ai_full", full),
                    ("ai_ml_tiebreak", tiebreak),
                    ("ai_no_latency_bonus", no_latency),
                ]
                arms = []
                for name, function in calls:
                    metrics, _timing = _time_arm(function, TIMING_REPEATS)
                    metrics["algorithm"] = name
                    arms.append(metrics)
                by_name = {item["algorithm"]: item for item in arms}
                baseline = by_name["ancestor_fee_rate"].get("valid_fee_satoshis") if by_name["ancestor_fee_rate"].get("fee_is_valid_revenue") else None
                comparisons = {}
                for name, item in by_name.items():
                    fee = item.get("valid_fee_satoshis") if item.get("fee_is_valid_revenue") else None
                    comparisons[name] = {
                        "valid_fee_satoshis": fee,
                        "versus_ancestor_fee_pct": None if name == "ancestor_fee_rate" else _percent(fee, baseline),
                        "validation_status": item.get("validation_status"),
                    }
                rows.append({
                    "plan": plan_name,
                    "n": size,
                    "seed": seed,
                    "held_out": True,
                    "capacity_vb": CAPACITY_VB,
                    "fingerprint": _fingerprint(frame),
                    "dataset_type": "synthetic_controlled",
                    "arms": arms,
                    "comparison": comparisons,
                })
                print(f"{plan_name} n={size} seed={seed} ancestor={baseline} full={comparisons['ai_full']['versus_ancestor_fee_pct']}", flush=True)
    summary = _summarize(rows, model, model_load_seconds)
    (output / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text(_report(summary), encoding="utf-8")
    return summary


def _summarize(rows: list[dict[str, Any]], model: dict[str, Any], model_load_seconds: float) -> dict[str, Any]:
    names = ("ai_full", "ai_ml_tiebreak", "ai_no_latency_bonus")
    counts = {name: {"above": 0, "below": 0, "tie": 0, "unavailable": 0} for name in names}
    for row in rows:
        for name in names:
            gap = (row.get("comparison") or {}).get(name, {}).get("versus_ancestor_fee_pct")
            if gap is None:
                counts[name]["unavailable"] += 1
            elif gap > 0:
                counts[name]["above"] += 1
            elif gap < 0:
                counts[name]["below"] += 1
            else:
                counts[name]["tie"] += 1
    promoted = None
    for name in ("ai_ml_tiebreak", "ai_no_latency_bonus"):
        tally = counts[name]
        if tally["above"] > 0 and tally["below"] == 0 and tally["unavailable"] == 0:
            promoted = name
    return {
        "experiment": "fee_objective_experiment",
        "promote_to_production": promoted is not None,
        "promoted_variant": promoted,
        "promotion_rule": "A variant is promotable only when every held-out cell has a valid fee strictly above Ancestor Fee-Rate, with no losses and no missing fees. Ties alone do not replace the baseline.",
        "reason": (
            "No experimental variant beat Ancestor Fee-Rate on every held-out cell."
            if promoted is None else
            f"{promoted} was higher on every held-out cell."
        ),
        "held_out_seeds": list(HELD_OUT_SEEDS),
        "plans": list(PLANS),
        "sizes": list(SIZES),
        "capacity_vb": CAPACITY_VB,
        "timing_repeats": TIMING_REPEATS,
        "cells": len(rows),
        "model_load_seconds": model_load_seconds,
        "model_version": (model or {}).get("active_version"),
        "counts_versus_ancestor": counts,
        "dataset_note": "Synthetic controlled workload. Not the 2021 log and not the Sipa dump. Weights were not tuned on these seeds.",
        "code": _git(),
        "objective": "Maximum valid fee revenue under the capacity, with dependency and conflict checks as hard constraints.",
    }


def _report(summary: dict[str, Any]) -> str:
    lines = [
        "# Fee-objective experiment",
        "",
        summary["dataset_note"],
        "",
        summary["objective"],
        "",
        f"Held-out seeds: {summary['held_out_seeds']}. Plans: {summary['plans']}. Sizes: {summary['sizes']}. Capacity {summary['capacity_vb']} vB. Cells: {summary['cells']}.",
        "",
        f"Promoted to production: {summary['promote_to_production']}. {summary['reason']}",
        "",
        "| Variant | Cells above ancestor | Below | Tie | Fee unavailable |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, tally in summary["counts_versus_ancestor"].items():
        lines.append(f"| {name} | {tally['above']} | {tally['below']} | {tally['tie']} | {tally['unavailable']} |")
    lines.extend([
        "",
        "Ancestor Fee-Rate remains the fee baseline unless a variant is promoted.",
        "Local construction time is recorded on each arm. It is not Bitcoin network TPS.",
        "Python-traced memory is the separate tracemalloc call, not process RSS.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    run()
