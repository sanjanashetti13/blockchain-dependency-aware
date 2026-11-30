"""Held-out pilot for oracle imitation of exact MaxDCK inclusion.

Fits only on development seeds 14001-14008. Scores held-out seeds 14101-14106
after the fit is frozen. Does not change the production AI block.

Success is defined in oracle_imitation and docs/RESEARCH_PROPOSAL.md:
median held-out regret at least 0.5 percentage points below ancestor fee-rate,
median call at most 5 times the ancestor call, and at least 8 optimal held-out
cells. A miss does not authorize a retune or a larger sweep.

Writes only experiment_outputs/oracle_imitation_pilot/.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block, build_miner_block  # noqa: E402
from candidate_validation import validate_candidate  # noqa: E402
from dck_pathwidth import select_pathwidth_exact  # noqa: E402
from dependency_graph import build_dependency_graph  # noqa: E402
from dependency_selector import select_dependency_fee_rate  # noqa: E402
from model_registry import load_active_models  # noqa: E402
from oracle_imitation import (  # noqa: E402
    DEVELOPMENT_SEEDS,
    FEATURE_NAMES,
    HELD_OUT_SEEDS,
    MAX_MEDIAN_SLOWDOWN,
    MIN_HELD_OUT_OPTIMAL,
    REGRET_GAIN_PERCENTAGE_POINTS,
    STRUCTURE_FEATURE_NAMES,
    STRUCTURES,
    fit_inclusion_model,
    inclusion_labels,
    make_trap,
    regret_ratio,
    select_oracle_imitation,
    transaction_features,
)
from synthetic_mempool import generate_synthetic_mempool  # noqa: E402

OUTPUT = ROOT / "experiment_outputs" / "oracle_imitation_pilot"
RANDOM_N = 6
RANDOM_CAPACITY = 80
EXACT_TIME_LIMIT_SECONDS = 5.0


def build_pool(structure: str, seed: int):
    if structure == "trap":
        frame, capacity = make_trap(seed)
        return frame, capacity, "constructed three-transaction greedy gap"
    plans = {
        "independent": dict(max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0),
        "chain": dict(max_depth=5, fanout=1, independent_fraction=0.0, conflict_rate=0.0),
        "conflict": dict(max_depth=2, fanout=2, independent_fraction=0.34, conflict_rate=1.0),
    }
    frame, _manifest = generate_synthetic_mempool(
        RANDOM_N,
        seed,
        capacity_vb=RANDOM_CAPACITY,
        fee_low=5,
        fee_high=40,
        vsize_low=8,
        vsize_high=16,
        **plans[structure],
    )
    return frame, {"column": "vsize_vb", "unit": "vB", "limit": RANDOM_CAPACITY}, "synthetic generator, n=6, capacity 80 vB"


def reliable_fee(result: dict) -> float | None:
    validation = result.get("validation") or {}
    if validation.get("status") not in {"pass", "empty"}:
        return None
    if result.get("total_fee_reliable") is False:
        return None
    fee = result.get("total_fee_satoshis")
    return None if fee is None else float(fee)


def arm_record(name: str, result: dict, optimal_fee: float | None) -> dict:
    validation = result.get("validation") or {}
    fee = reliable_fee(result)
    runtime = result.get("runtime") or {}
    return {
        "strategy": name,
        "status": result.get("status"),
        "optimal": bool(result.get("optimal")),
        "validation_status": validation.get("status"),
        "consensus_validation": False,
        "total_fee_satoshis": fee,
        "tx_count": None if fee is None else len(result.get("txids") or []),
        "total_size": None if fee is None else validation.get("total_size"),
        "capacity_utilization": _utilization(validation),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "within_capacity": validation.get("within_capacity"),
        "selector_seconds": runtime.get("total_seconds"),
        "score_seconds": runtime.get("score_seconds"),
        "peak_traced_bytes": runtime.get("peak_memory_bytes") if runtime.get("trace_memory") else None,
        "regret_vs_optimal": regret_ratio(optimal_fee, fee),
        "error": result.get("error"),
    }


def _utilization(validation: dict) -> float | None:
    if validation.get("status") not in {"pass", "empty"}:
        return None
    size = validation.get("total_size")
    limit = validation.get("capacity_limit")
    if size is None or not limit:
        return None
    return float(size) / float(limit)


def miner_arm(frame, capacity, graph) -> dict:
    block = build_miner_block(frame, size_col="vsize_vb")
    txids = block["txid"].astype(str).tolist() if "txid" in block.columns else []
    validation = validate_candidate(frame, txids, capacity, graph)
    fee = validation.get("total_fee_satoshis") if validation.get("status") in {"pass", "empty"} else None
    return {
        "status": "success" if validation.get("status") in {"pass", "empty"} else "failed",
        "optimal": False,
        "validation": validation,
        "total_fee_satoshis": fee,
        "total_fee_reliable": fee is not None,
        "txids": txids if fee is not None else [],
        "runtime": {},
        "error": None if fee is not None else "Miner prototype check did not pass. The fee is omitted.",
    }


def median(values: list[float]) -> float | None:
    return None if not values else float(statistics.median(values))


def main() -> None:
    if set(DEVELOPMENT_SEEDS) & set(HELD_OUT_SEEDS):
        raise SystemExit("Development and held-out seeds overlap.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _regressor, ranker, calibrator, features = load_active_models()
    cells = []
    training_full: list[tuple[dict, int]] = []
    training_structure: list[tuple[dict, int]] = []
    for split, seeds in (("development", DEVELOPMENT_SEEDS), ("held_out", HELD_OUT_SEEDS)):
        for structure in STRUCTURES:
            for seed in seeds:
                frame, capacity, pool_note = build_pool(structure, seed)
                graph = build_dependency_graph(frame)
                exact = select_pathwidth_exact(
                    frame,
                    capacity,
                    graph=graph,
                    time_limit_seconds=EXACT_TIME_LIMIT_SECONDS,
                )
                optimal = bool(exact.get("optimal")) and exact.get("status") == "success"
                if split == "development" and optimal:
                    built = transaction_features(frame, capacity, graph)
                    labeled = inclusion_labels(built, list(exact.get("txids") or []))
                    training_full.extend(labeled)
                    training_structure.extend(
                        ({name: row[name] for name in STRUCTURE_FEATURE_NAMES}, label)
                        for row, label in labeled
                    )
                cells.append({
                    "split": split,
                    "structure": structure,
                    "seed": int(seed),
                    "pool": pool_note,
                    "n": int(len(frame)),
                    "capacity_vb": int(capacity["limit"]),
                    "capacity_unit": "vB",
                    "exact_optimal": optimal,
                    "exact_status": exact.get("status"),
                    "exact_fee": exact.get("total_fee_satoshis") if optimal else None,
                    "exact_tx_count": len(exact.get("txids") or []) if optimal else None,
                    "exact_seconds": (exact.get("runtime") or {}).get("total_seconds"),
                    "frame": frame,
                    "capacity": capacity,
                    "graph": graph,
                })
    full_model = fit_inclusion_model(training_full, FEATURE_NAMES)
    structure_model = fit_inclusion_model(training_structure, STRUCTURE_FEATURE_NAMES)
    rows = []
    for cell in cells:
        frame = cell.pop("frame")
        capacity = cell.pop("capacity")
        graph = cell.pop("graph")
        optimal_fee = cell["exact_fee"]
        ancestor = select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=False)
        try:
            ai = build_dependency_aware_ai_block(
                frame,
                ranker,
                features,
                capacity,
                calibrator=calibrator,
                graph=graph,
                trace_memory=False,
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            ai = {"status": "failed", "error": str(exc), "optimal": False, "txids": [], "validation": {"status": "fail"}, "total_fee_satoshis": None}
        oracle = select_oracle_imitation(frame, capacity, full_model, graph=graph, trace_memory=False)
        ablated = select_oracle_imitation(frame, capacity, structure_model, graph=graph, trace_memory=False)
        miner = miner_arm(frame, capacity, graph)
        arms = [
            arm_record("miner", miner, optimal_fee),
            arm_record("current_ai", ai, optimal_fee),
            arm_record("ancestor_fee_rate", ancestor, optimal_fee),
            arm_record("oracle_imitation", oracle, optimal_fee),
            arm_record("oracle_structure_ablation", ablated, optimal_fee),
            arm_record("pathwidth_exact", exact_public(cell), optimal_fee),
        ]
        for arm in arms:
            if arm["strategy"] == "pathwidth_exact":
                arm["tx_count"] = cell["exact_tx_count"]
                arm["total_size"] = None
            if arm["strategy"] != "pathwidth_exact":
                arm["optimal"] = False
            rows.append({**cell, **arm})
            print(
                f"{cell['split']} {cell['structure']} seed={cell['seed']} {arm['strategy']} "
                f"fee={arm['total_fee_satoshis']} valid={arm['validation_status']}",
                flush=True,
            )
    summary = decide(rows, full_model, structure_model)
    (OUTPUT / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT / "REPORT.md").write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("hypothesis_supported", "reason", "held_out_optimal_cells")}, indent=2))


def exact_public(cell: dict) -> dict:
    fee = cell["exact_fee"] if cell["exact_optimal"] else None
    return {
        "status": "success" if cell["exact_optimal"] else cell["exact_status"],
        "optimal": bool(cell["exact_optimal"]),
        "validation": {
            "status": "pass" if cell["exact_optimal"] else "fail",
            "total_size": None,
            "capacity_limit": cell["capacity_vb"],
            "dependency_order_valid": True if cell["exact_optimal"] else None,
            "conflict_free": True if cell["exact_optimal"] else None,
            "within_capacity": True if cell["exact_optimal"] else None,
        },
        "total_fee_satoshis": fee,
        "total_fee_reliable": fee is not None,
        "txids": [],
        "runtime": {"total_seconds": cell["exact_seconds"], "trace_memory": False},
        "error": None if cell["exact_optimal"] else "Exact solve did not establish optimality. No fee is published.",
    }


def decide(rows: list[dict], full_model: dict, structure_model: dict) -> dict:
    held = [
        row for row in rows
        if row["split"] == "held_out" and row["exact_optimal"] and row["strategy"] in {"ancestor_fee_rate", "oracle_imitation"}
    ]
    by_key: dict[tuple, dict] = {}
    for row in rows:
        if row["split"] != "held_out" or not row["exact_optimal"]:
            continue
        by_key.setdefault((row["structure"], row["seed"]), {})[row["strategy"]] = row
    paired = []
    for key, arms in sorted(by_key.items()):
        ancestor = arms.get("ancestor_fee_rate")
        oracle = arms.get("oracle_imitation")
        if not ancestor or not oracle:
            continue
        if ancestor["regret_vs_optimal"] is None or oracle["regret_vs_optimal"] is None:
            continue
        paired.append({
            "structure": key[0],
            "seed": key[1],
            "ancestor_regret": ancestor["regret_vs_optimal"],
            "oracle_regret": oracle["regret_vs_optimal"],
            "ancestor_seconds": ancestor["selector_seconds"],
            "oracle_seconds": oracle["selector_seconds"],
            "ancestor_fee": ancestor["total_fee_satoshis"],
            "oracle_fee": oracle["total_fee_satoshis"],
        })
    ancestor_regret = [item["ancestor_regret"] for item in paired]
    oracle_regret = [item["oracle_regret"] for item in paired]
    ancestor_seconds = [item["ancestor_seconds"] for item in paired if item["ancestor_seconds"] is not None]
    oracle_seconds = [item["oracle_seconds"] for item in paired if item["oracle_seconds"] is not None]
    ancestor_median = median(ancestor_regret)
    oracle_median = median(oracle_regret)
    gain_pp = None if ancestor_median is None or oracle_median is None else (ancestor_median - oracle_median) * 100.0
    slowdown = None
    if median(ancestor_seconds) not in (None, 0) and median(oracle_seconds) is not None:
        slowdown = median(oracle_seconds) / median(ancestor_seconds)
    supported = (
        len(paired) >= MIN_HELD_OUT_OPTIMAL
        and gain_pp is not None
        and gain_pp >= REGRET_GAIN_PERCENTAGE_POINTS
        and slowdown is not None
        and slowdown <= MAX_MEDIAN_SLOWDOWN
        and full_model.get("status") == "fitted"
    )
    reason = "The registered held-out regret and runtime criteria passed." if supported else _failure_reason(
        len(paired), gain_pp, slowdown, full_model
    )
    return {
        "hypothesis_supported": supported,
        "promote_to_default_ai": False,
        "reason": reason,
        "held_out_optimal_cells": len(paired),
        "median_ancestor_regret": ancestor_median,
        "median_oracle_regret": oracle_median,
        "regret_improvement_percentage_points": gain_pp,
        "required_regret_improvement_percentage_points": REGRET_GAIN_PERCENTAGE_POINTS,
        "median_ancestor_seconds": median(ancestor_seconds),
        "median_oracle_seconds": median(oracle_seconds),
        "slowdown": slowdown,
        "max_slowdown": MAX_MEDIAN_SLOWDOWN,
        "regret_denominator": "optimal fee on that cell",
        "fee_change_denominator": "ancestor fee-rate fee on that cell, only when both fees are valid",
        "full_model": {key: full_model.get(key) for key in ("status", "train_rows", "train_positive", "reason", "hyperparameters", "feature_names")},
        "structure_ablation_model": {key: structure_model.get(key) for key in ("status", "train_rows", "train_positive", "reason", "feature_names")},
        "strata": strata(paired),
        "paired": paired,
        "libraries": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scikit-learn": version("scikit-learn"),
            "xgboost": version("xgboost"),
        },
        "timing": "selector total_seconds with a prebuilt graph and trace_memory false. AI total includes hybrid scoring. Exact solve time is exact_seconds and is not part of selector_seconds. Peak RSS was not measured.",
        "capacity_note": "Trap cells use their own small integer capacity. Random cells use 80 vB. Neither is the 1,000,000 vB dashboard cap or Bitcoin consensus weight.",
    }


def strata(paired: list[dict]) -> dict:
    out = {}
    for structure in STRUCTURES:
        group = [item for item in paired if item["structure"] == structure]
        out[structure] = {
            "cells": len(group),
            "median_ancestor_regret": median([item["ancestor_regret"] for item in group]),
            "median_oracle_regret": median([item["oracle_regret"] for item in group]),
            "median_fee_change_vs_ancestor": median([
                (item["oracle_fee"] - item["ancestor_fee"]) / item["ancestor_fee"]
                for item in group
                if item["ancestor_fee"]
            ]),
        }
    return out


def _failure_reason(count: int, gain_pp, slowdown, model: dict) -> str:
    if model.get("status") != "fitted":
        return f"The development fit failed: {model.get('reason')}"
    if count < MIN_HELD_OUT_OPTIMAL:
        return f"Only {count} held-out cells had an optimal fee and two valid heuristic fees. The minimum is {MIN_HELD_OUT_OPTIMAL}."
    if gain_pp is None or gain_pp < REGRET_GAIN_PERCENTAGE_POINTS:
        return (
            f"Median regret improved by {gain_pp} percentage points. "
            f"The registered bar is {REGRET_GAIN_PERCENTAGE_POINTS}."
        )
    return f"Median runtime slowdown was {slowdown}, above the registered limit of {MAX_MEDIAN_SLOWDOWN}."


def render_report(summary: dict) -> str:
    lines = [
        "# Oracle imitation pilot",
        "",
        "This run follows `docs/RESEARCH_PROPOSAL.md`. The production AI block was not changed.",
        "",
        f"Hypothesis supported: {summary['hypothesis_supported']}.",
        "",
        summary["reason"],
        "",
        "Regret is `(optimal fee - method fee) / optimal fee`. The improvement in percentage points is the ancestor median regret minus the oracle median regret, times 100.",
        "",
        f"- Held-out paired cells: {summary['held_out_optimal_cells']}",
        f"- Median ancestor regret: {summary['median_ancestor_regret']}",
        f"- Median oracle regret: {summary['median_oracle_regret']}",
        f"- Improvement (percentage points): {summary['regret_improvement_percentage_points']}",
        f"- Median ancestor call seconds: {summary['median_ancestor_seconds']}",
        f"- Median oracle call seconds: {summary['median_oracle_seconds']}",
        f"- Slowdown: {summary['slowdown']}",
        "",
        "Strata use the same regret denominator. `median_fee_change_vs_ancestor` uses the ancestor fee as the denominator.",
        "",
        "| Structure | Cells | Ancestor regret | Oracle regret | Fee change vs ancestor |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in summary["strata"].items():
        lines.append(
            f"| {name} | {item['cells']} | {item['median_ancestor_regret']} | {item['median_oracle_regret']} | {item['median_fee_change_vs_ancestor']} |"
        )
    lines.extend([
        "",
        f"Full model: {json.dumps(summary['full_model'])}",
        "",
        f"Structure ablation (fee features removed): {json.dumps(summary['structure_ablation_model'])}",
        "",
        summary["timing"],
        "",
        summary["capacity_note"],
        "",
        "Promotion to the dashboard AI block: false, whether or not this pilot's regret bar passed. A small-instance result is not a mempool result.",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
