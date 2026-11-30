"""Scalability grid for synthetic pools above 15,000 transactions.

Writes experiment_outputs/scalability_primary/ and does not append to
experiment_outputs/research_runs/runs.jsonl. These rows are not live-mempool
measurements and do not replace snapshot c5b4cf6c.
"""

from __future__ import annotations

import gc
import json
import platform
import statistics
import sys
import tracemalloc
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block
from comparison_cycle import resolve_capacity
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from model_registry import load_active_models
from synthetic_mempool import SYNTHETIC_NOTE, generate_synthetic_mempool, graph_disagreements


OUT = ROOT / "experiment_outputs" / "scalability_primary"
CAPACITY_VB = 1_000_000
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
MODEL = {"active_version": "legacy", "model_role": "legacy_unvalidated", "predictions_are_validated": False}


def _environment() -> dict:
    def pkg(name: str) -> str:
        try:
            return version(name)
        except Exception:
            return "unavailable"

    return {
        "operating_system": platform.platform(),
        "python": sys.version.split()[0],
        "pandas": pkg("pandas"),
        "numpy": pkg("numpy"),
        "xgboost": pkg("xgboost"),
        "capacity_vb": CAPACITY_VB,
        "sizes": list(SIZES),
        "seeds": list(SEEDS),
        "plans": list(PLANS),
        "note": SYNTHETIC_NOTE,
        "throughput_definition": "input transaction count divided by the named interval in seconds",
        "graph_policy": "One cold graph build per cell. Fee-rate and ML then share that graph. Cached times do not include the cold build.",
    }


def _done(path: Path) -> set[tuple]:
    found = set()
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found.add((row.get("plan"), row.get("n"), row.get("seed")))
    return found


def _stage(runtime: dict | None, key: str) -> float | None:
    if not isinstance(runtime, dict):
        return None
    value = runtime.get(key)
    return None if value is None else float(value)


def _cell(plan: dict, size: int, seed: int, ranker, calibrator, features) -> dict:
    dataset_id = f"synthetic-{plan['name']}-n{size}-seed{seed}-cap{CAPACITY_VB}"
    generated = perf_counter()
    frame, truth = generate_synthetic_mempool(
        size,
        seed,
        max_depth=plan["max_depth"],
        fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"],
        conflict_rate=plan["conflict_rate"],
        capacity_vb=CAPACITY_VB,
    )
    generate_seconds = perf_counter() - generated
    _resolved, capacity = resolve_capacity(frame, CAPACITY_VB)
    tracemalloc.start()
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    disagreements = graph_disagreements(graph, truth)
    fee = select_dependency_fee_rate(frame, capacity, graph=graph)
    ml = build_dependency_aware_ai_block(
        frame, ranker, features, capacity, calibrator=calibrator, model=MODEL, graph=graph,
    )
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    fee_runtime = fee.get("runtime") or {}
    ml_runtime = ml.get("runtime") or {}
    fee_total = float(fee_runtime.get("total_seconds") or 0)
    ml_total = float(ml_runtime.get("total_seconds") or 0)
    fee_cold = graph_seconds + fee_total
    ml_cold = graph_seconds + ml_total
    eligibility = fee.get("eligibility") or {}
    coverage = graph.get("coverage") or {}
    fee_value = float(fee.get("total_fee_satoshis") or 0)
    ml_value = float(ml.get("total_fee_satoshis") or 0)
    return {
        "source": "synthetic",
        "dataset_type": "synthetic",
        "dataset_id": dataset_id,
        "note": SYNTHETIC_NOTE,
        "plan": plan["name"],
        "plan_config": plan,
        "n": size,
        "seed": seed,
        "capacity_vb": CAPACITY_VB,
        "status": "completed",
        "graph_matches_ground_truth": disagreements == [],
        "graph_disagreement_count": len(disagreements),
        "generate_seconds": round(generate_seconds, 4),
        "graph_cold_seconds": round(graph_seconds, 4),
        "dependency_edges": coverage.get("dependency_edges"),
        "conflict_groups": coverage.get("conflict_groups"),
        "eligible_transactions": eligibility.get("eligible_transactions"),
        "excluded_transactions": eligibility.get("excluded_transactions"),
        "exclusion_reasons": eligibility.get("exclusion_reasons"),
        "fee_tx_count": len(fee.get("txids") or []),
        "fee_satoshis": fee_value,
        "fee_size_vb": fee.get("total_size"),
        "fee_fill_pct": None if not fee.get("total_size") else float(fee["total_size"]) / CAPACITY_VB * 100.0,
        "fee_validation": (fee.get("validation") or {}).get("status"),
        "fee_optimal": fee.get("optimal"),
        "fee_coverage_seconds": _stage(fee_runtime, "coverage_seconds"),
        "fee_normalization_seconds": _stage(fee_runtime, "normalization_seconds"),
        "fee_selection_seconds": _stage(fee_runtime, "selection_seconds"),
        "fee_validation_seconds": _stage(fee_runtime, "validation_seconds"),
        "fee_cached_seconds": round(fee_total, 4),
        "fee_cold_seconds": round(fee_cold, 4),
        "fee_input_per_cold_second": round(size / fee_cold, 4) if fee_cold else None,
        "ml_tx_count": len(ml.get("txids") or []),
        "ml_fee_satoshis": ml_value,
        "ml_size_vb": ml.get("total_size"),
        "ml_fill_pct": None if not ml.get("total_size") else float(ml["total_size"]) / CAPACITY_VB * 100.0,
        "ml_validation": (ml.get("validation") or {}).get("status"),
        "ml_optimal": ml.get("optimal"),
        "ml_score_seconds": _stage(ml_runtime, "score_seconds"),
        "ml_selection_seconds": _stage(ml_runtime, "selection_seconds"),
        "ml_validation_seconds": _stage(ml_runtime, "validation_seconds"),
        "ml_cached_seconds": round(ml_total, 4),
        "ml_cold_seconds": round(ml_cold, 4),
        "ml_input_per_cached_second": round(size / ml_total, 4) if ml_total else None,
        "ml_input_per_cold_second": round(size / ml_cold, 4) if ml_cold else None,
        "fee_gap_ml_minus_fee_rate": ml_value - fee_value,
        "peak_traced_bytes": peak,
        "exact_optimum_known": False,
    }


def _summarize(rows: list[dict]) -> list[dict]:
    summary = []
    plans = sorted({row["plan"] for row in rows if row.get("status") == "completed"})
    sizes = sorted({row["n"] for row in rows if row.get("status") == "completed"})
    for plan in plans:
        for size in sizes:
            group = [row for row in rows if row["plan"] == plan and row["n"] == size and row.get("status") == "completed"]
            if not group:
                continue
            gaps = [row["fee_gap_ml_minus_fee_rate"] for row in group]
            summary.append({
                "plan": plan,
                "n": size,
                "seeds": len(group),
                "mean_fee_satoshis": statistics.fmean(row["fee_satoshis"] for row in group),
                "mean_ml_fee_satoshis": statistics.fmean(row["ml_fee_satoshis"] for row in group),
                "mean_gap": statistics.fmean(gaps),
                "stdev_gap": statistics.stdev(gaps) if len(gaps) > 1 else 0.0,
                "ml_higher_fee": sum(1 for gap in gaps if gap > 0),
                "mean_graph_cold_seconds": statistics.fmean(row["graph_cold_seconds"] for row in group),
                "mean_fee_cold_seconds": statistics.fmean(row["fee_cold_seconds"] for row in group),
                "mean_ml_cached_seconds": statistics.fmean(row["ml_cached_seconds"] for row in group),
                "mean_ml_cold_seconds": statistics.fmean(row["ml_cold_seconds"] for row in group),
                "mean_peak_traced_bytes": statistics.fmean(row["peak_traced_bytes"] for row in group),
                "mean_fee_fill_pct": statistics.fmean(row["fee_fill_pct"] or 0 for row in group),
                "mean_ml_fill_pct": statistics.fmean(row["ml_fill_pct"] or 0 for row in group),
                "validations": sorted({(row["fee_validation"], row["ml_validation"]) for row in group}),
            })
    return summary


def _svg(summary: list[dict], key: str, title: str, path: Path) -> None:
    plans = []
    for row in summary:
        if row["plan"] not in plans:
            plans.append(row["plan"])
    sizes = sorted({row["n"] for row in summary})
    if not sizes or not plans:
        return
    width, height = 760, 420
    left, right, top, bottom = 70, 20, 40, 50
    values = [row[key] for row in summary if row.get(key) is not None]
    if not values:
        return
    lo, hi = 0.0, max(values) * 1.05 or 1.0
    colors = ["#38bdf8", "#a78bfa", "#fbbf24", "#86efac", "#fb7185", "#f97316", "#e7e5e4"]

    def x_of(size: int) -> float:
        index = sizes.index(size)
        span = width - left - right
        if len(sizes) == 1:
            return left + span / 2
        return left + index * span / (len(sizes) - 1)

    def y_of(value: float) -> float:
        return top + (1 - (value - lo) / (hi - lo)) * (height - top - bottom)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
        f'<rect width="100%" height="100%" fill="#1c1917"/>',
        f'<text x="{left}" y="24" fill="#e7e5e4" font-size="14">{title}</text>',
    ]
    for plan_index, plan in enumerate(plans):
        points = []
        for row in summary:
            if row["plan"] != plan or row.get(key) is None:
                continue
            points.append(f"{x_of(row['n']):.1f},{y_of(row[key]):.1f}")
        if len(points) >= 2:
            parts.append(f'<polyline fill="none" stroke="{colors[plan_index % len(colors)]}" stroke-width="2" points="{" ".join(points)}"/>')
        parts.append(
            f'<text x="{left + plan_index * 100}" y="{height - 12}" fill="{colors[plan_index % len(colors)]}" font-size="11">{plan}</text>'
        )
    for size in sizes:
        parts.append(f'<text x="{x_of(size):.1f}" y="{height - 28}" fill="#a8a29e" font-size="10" text-anchor="middle">{size // 1000}k</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _chain_probe(ranker, calibrator, features, sink) -> None:
    """One 2,000-transaction chain. Larger chains are skipped from this projection.

    Ancestor sets on a pure chain are quadratic. The historical isolated
    2,000-chain peak was about 645 MB. A 20,000-chain would be on the order of
    100 times that traced memory, which is past a safe limit on this machine.
    """
    plan = {"name": "chain", "max_depth": 2000, "fanout": 1, "independent_fraction": 0.0005, "conflict_rate": 0.0}
    key = ("chain", 2000, 11001)
    if key in _done(sink):
        measured = None
    else:
        row = _cell(plan, 2000, 11001, ranker, calibrator, features)
        with sink.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print("chain", 2000, "fee", int(row["fee_satoshis"]), "cold", row["fee_cold_seconds"], "peak", row["peak_traced_bytes"], flush=True)
        measured = row["peak_traced_bytes"]
        gc.collect()
    if measured is None:
        for line in sink.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item.get("plan") == "chain" and item.get("n") == 2000 and item.get("status") == "completed":
                measured = item.get("peak_traced_bytes")
    for size in (20_000, 50_000, 100_000):
        if ("chain", size, None) in {(item[0], item[1], None) for item in _done(sink) if item[2] is None}:
            continue
        if ("chain", size, 0) in _done(sink):
            continue
        projected = None if not measured else int(measured * (size / 2000) ** 2)
        skipped = {
            "source": "synthetic",
            "dataset_type": "synthetic",
            "dataset_id": f"synthetic-chain-n{size}-not-run",
            "plan": "chain",
            "n": size,
            "seed": None,
            "capacity_vb": CAPACITY_VB,
            "status": "skipped",
            "reason": (
                f"Not run. A completed 2,000-chain traced peak was {measured} bytes. "
                f"Quadratic ancestor storage projects about {projected} bytes at n={size}, "
                "above the 8 GB safety limit used for this benchmark."
            ),
            "projected_peak_traced_bytes": projected,
            "exact_optimum_known": False,
        }
        with sink.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(skipped) + "\n")
        print("chain", size, "skipped", projected, flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "environment.json").write_text(json.dumps(_environment(), indent=2), encoding="utf-8")
    sink = OUT / "rows.jsonl"
    finished = _done(sink)
    _regressor, ranker, calibrator, features = load_active_models()
    del _regressor
    for size in SIZES:
        for plan in PLANS:
            for seed in SEEDS:
                if (plan["name"], size, seed) in finished:
                    print("skip", plan["name"], size, seed, flush=True)
                    continue
                row = _cell(plan, size, seed, ranker, calibrator, features)
                with sink.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                finished.add((plan["name"], size, seed))
                print(
                    plan["name"], size, seed,
                    "fee", int(row["fee_satoshis"]),
                    "ml", int(row["ml_fee_satoshis"]),
                    "gap", int(row["fee_gap_ml_minus_fee_rate"]),
                    "cold", row["fee_cold_seconds"],
                    "ml_cached", row["ml_cached_seconds"],
                    flush=True,
                )
                gc.collect()
    _chain_probe(ranker, calibrator, features, sink)
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = _summarize(rows)
    (OUT / "summary.json").write_text(json.dumps({"source": "synthetic", "summary": summary}, indent=2), encoding="utf-8")
    _svg(summary, "mean_fee_cold_seconds", "Mean cold fee-rate seconds, including graph construction", OUT / "runtime.svg")
    _svg(summary, "mean_peak_traced_bytes", "Mean peak traced bytes while both selectors ran", OUT / "memory.svg")
    _svg(summary, "mean_ml_fee_satoshis", "Mean ML fee, satoshis", OUT / "ml_fee.svg")
    _svg(summary, "mean_fee_satoshis", "Mean ancestor fee-rate, satoshis", OUT / "fee_rate.svg")
    print("wrote", OUT, "cells", len(rows), flush=True)


if __name__ == "__main__":
    main()
