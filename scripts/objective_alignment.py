"""Objective-alignment check. Does not change the production AI Block.

Arms and seeds are fixed in docs/AI_BLOCK_ROOT_CAUSE_ANALYSIS.md.
Held-out seeds are not used to choose weights.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import _ensure_model_features  # noqa: E402
from config import (  # noqa: E402
    HYBRID_DENSITY_WEIGHT,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_BONUS_WEIGHT,
    HYBRID_RANK_WEIGHT,
    HYBRID_UTILIZATION_WEIGHT,
)
from dependency_graph import build_dependency_graph  # noqa: E402
from dependency_selector import select_dependency_fee_rate, select_dependency_ml  # noqa: E402
from dck_pathwidth import select_pathwidth_exact  # noqa: E402
from model_registry import load_active_models  # noqa: E402
from models import predict_rank  # noqa: E402
from scoring import compute_hybrid_score  # noqa: E402
from synthetic_mempool import simulate_mempool  # noqa: E402

OUTPUT = ROOT / "experiment_outputs" / "objective_alignment"
HELD_OUT_SEEDS = (16101, 16102)
EXACT_SEEDS = (16201, 16202)
STRUCTURES = ("independent", "deep_chain", "fanout", "conflicts", "mixed")
EXACT_STRUCTURES = ("independent", "deep_chain", "conflicts")
MEDIUM_N = 800
MEDIUM_CAPACITY = 50_000
EXACT_N = 6
EXACT_CAPACITY = 600
# Promotion is recorded, not applied. A match to ancestor fee-rate is baseline recovery.
MIN_GAIN_OVER_AI = 0.01
MIN_GAIN_OVER_ANCESTOR = 0.0


def _score_map(frame: pd.DataFrame, scored: pd.DataFrame) -> dict[str, float]:
    return {
        str(txid): float(score)
        for txid, score in zip(scored["txid"].astype(str), pd.to_numeric(scored["final_score"], errors="coerce"))
        if pd.notna(score)
    }


def _hybrid(frame, ranker, features, calibrator, *, rank_weight, latency_bonus_weight):
    prepared = _ensure_model_features(frame, features)
    prepared = prepared.copy()
    prepared["rank_score"] = predict_rank(ranker=ranker, df=prepared, features=features)
    scored = compute_hybrid_score(
        prepared,
        rank_weight=rank_weight,
        fee_weight=HYBRID_FEE_WEIGHT,
        efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
        density_weight=HYBRID_DENSITY_WEIGHT,
        utilization_weight=HYBRID_UTILIZATION_WEIGHT,
        latency_bonus_weight=latency_bonus_weight,
        latency_weight=0.0,
        calibrator=calibrator,
        economic_mode=True,
        pool_local_blend=0.55,
    )
    return _score_map(frame, scored)


def _fee(result) -> int | None:
    validation = result.get("validation") or {}
    if result.get("status") == "success" and validation.get("status") in {"pass", "empty"}:
        fee = result.get("total_fee_satoshis")
        return None if fee is None else int(round(float(fee)))
    return None


def _row(kind, seed, structure, name, result, seconds) -> dict:
    validation = result.get("validation") or {}
    fee = _fee(result)
    size = validation.get("total_size") if fee is not None else None
    limit = MEDIUM_CAPACITY if kind == "medium" else EXACT_CAPACITY
    return {
        "kind": kind,
        "seed": seed,
        "structure": structure,
        "strategy": name,
        "status": result.get("status"),
        "validation_status": validation.get("status"),
        "valid_fee_satoshis": fee,
        "optimal": bool(result.get("optimal")),
        "tx_count": None if fee is None else len(result.get("txids") or []),
        "capacity_utilization": None if size is None else float(size) / float(limit),
        "selection_seconds": seconds,
        "consensus_validation": False,
    }


def _run_pool(frame, graph, capacity, ranker, features, calibrator, model_meta, *, with_exact: bool):
    started = perf_counter()
    ancestor = select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=False)
    ancestor_seconds = perf_counter() - started
    current_scores = _hybrid(
        frame, ranker, features, calibrator,
        rank_weight=HYBRID_RANK_WEIGHT,
        latency_bonus_weight=HYBRID_LATENCY_BONUS_WEIGHT,
    )
    started = perf_counter()
    current = select_dependency_ml(frame, capacity, current_scores, model=model_meta, graph=graph, trace_memory=False)
    current_seconds = perf_counter() - started
    fee_only_scores = _hybrid(
        frame, ranker, features, calibrator,
        rank_weight=0.0,
        latency_bonus_weight=0.0,
    )
    started = perf_counter()
    fee_terms = select_dependency_ml(frame, capacity, fee_only_scores, model=model_meta, graph=graph, trace_memory=False)
    fee_terms_seconds = perf_counter() - started
    satoshi_scores = {str(txid): float(fee) for txid, fee in zip(frame["txid"].astype(str), frame["fee"])}
    started = perf_counter()
    satoshi = select_dependency_ml(frame, capacity, satoshi_scores, model=model_meta, graph=graph, trace_memory=False)
    satoshi_seconds = perf_counter() - started
    out = {
        "ancestor_fee_rate": (ancestor, ancestor_seconds),
        "current_ai": (current, current_seconds),
        "hybrid_without_rank_or_latency": (fee_terms, fee_terms_seconds),
        "satoshi_numerator": (satoshi, satoshi_seconds),
    }
    if with_exact:
        started = perf_counter()
        exact = select_pathwidth_exact(frame, capacity, graph=graph)
        out["pathwidth_exact"] = (exact, perf_counter() - started)
    return out


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _regressor, ranker, calibrator, features = load_active_models()
    model_meta = {"active_version": "legacy", "model_role": "legacy_unvalidated", "warning": "objective alignment check"}
    rows = []
    for seed in HELD_OUT_SEEDS:
        for structure in STRUCTURES:
            frame, _ground, _truth = simulate_mempool(MEDIUM_N, seed, structure=structure, capacity_vb=MEDIUM_CAPACITY)
            graph = build_dependency_graph(frame)
            capacity = {"column": "vsize_vb", "unit": "vB", "limit": MEDIUM_CAPACITY}
            results = _run_pool(frame, graph, capacity, ranker, features, calibrator, model_meta, with_exact=False)
            for name, (result, seconds) in results.items():
                rows.append(_row("medium", seed, structure, name, result, seconds))
            print("medium", seed, structure, flush=True)
    for seed in EXACT_SEEDS:
        for structure in EXACT_STRUCTURES:
            frame, _ground, _truth = simulate_mempool(EXACT_N, seed, structure=structure, capacity_vb=EXACT_CAPACITY)
            graph = build_dependency_graph(frame)
            capacity = {"column": "vsize_vb", "unit": "vB", "limit": EXACT_CAPACITY}
            results = _run_pool(frame, graph, capacity, ranker, features, calibrator, model_meta, with_exact=True)
            for name, (result, seconds) in results.items():
                rows.append(_row("exact", seed, structure, name, result, seconds))
            print("exact", seed, structure, flush=True)
    medium = [row for row in rows if row["kind"] == "medium" and row["valid_fee_satoshis"] is not None]
    by_cell: dict[tuple, dict] = {}
    for row in medium:
        by_cell.setdefault((row["seed"], row["structure"]), {})[row["strategy"]] = row
    gains = []
    recoveries = 0
    for cell, arms in by_cell.items():
        ancestor = arms["ancestor_fee_rate"]["valid_fee_satoshis"]
        current = arms["current_ai"]["valid_fee_satoshis"]
        satoshi = arms["satoshi_numerator"]["valid_fee_satoshis"]
        if satoshi == ancestor:
            recoveries += 1
        for name in ("hybrid_without_rank_or_latency", "satoshi_numerator"):
            fee = arms[name]["valid_fee_satoshis"]
            gains.append({
                "seed": cell[0],
                "structure": cell[1],
                "strategy": name,
                "versus_ai": (fee - current) / current if current else None,
                "versus_ancestor": (fee - ancestor) / ancestor if ancestor else None,
                "matches_ancestor": fee == ancestor,
            })
    non_recovery = [item for item in gains if item["strategy"] == "hybrid_without_rank_or_latency"]
    median_vs_ai = statistics.median(item["versus_ai"] for item in non_recovery)
    median_vs_ancestor = statistics.median(item["versus_ancestor"] for item in non_recovery)
    beats_both = median_vs_ai >= MIN_GAIN_OVER_AI and median_vs_ancestor > MIN_GAIN_OVER_ANCESTOR
    summary = {
        "promote_to_default_ai": False,
        "reason": (
            "Satoshi numerator matches ancestor fee-rate, which is baseline recovery. "
            "The rank-and-latency ablation is not promoted unless it beats both the current AI and ancestor fee-rate."
        ),
        "held_out_seeds": list(HELD_OUT_SEEDS),
        "medium_n": MEDIUM_N,
        "medium_capacity_vb": MEDIUM_CAPACITY,
        "satoshi_numerator_matches_ancestor_cells": recoveries,
        "medium_cells": len(by_cell),
        "hybrid_without_rank_or_latency_median_versus_ai": median_vs_ai,
        "hybrid_without_rank_or_latency_median_versus_ancestor": median_vs_ancestor,
        "ablation_beats_ai_and_ancestor": beats_both,
        "gains": gains,
        "rows": rows,
    }
    summary["promote_to_default_ai"] = bool(
        beats_both and not all(item["matches_ancestor"] for item in non_recovery)
    )
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print("matches", recoveries, "of", len(by_cell), "ablation_vs_ai", round(median_vs_ai, 4), "vs_ancestor", round(median_vs_ancestor, 4), flush=True)


if __name__ == "__main__":
    main()
