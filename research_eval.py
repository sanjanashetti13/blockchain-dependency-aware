"""Labeled synthetic comparison of the five builders.

Every row written here has source synthetic. These are not Bitcoin network
mempool observations, and the averages are not a general performance claim.
"""

from __future__ import annotations

import json
import os
import tracemalloc
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np
import pandas as pd

from block_builder import build_ai_block, build_miner_block
from candidate_validation import validate_candidate
from data_contract import GRAPH_VERSION, dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from experiment_store import ExperimentStore
from model_registry import describe_models, load_active_models
from optimizer import optimize_miner_with_ranker
from research_metrics import fee_per_capacity, percent_change, summarize


def synthetic_frame(n: int, seed: int, congestion: str, incomplete_fraction: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    high = {"low": 80, "medium": 400, "high": 2000}[congestion]
    rows = []
    for index in range(n):
        fee = int(rng.integers(20, high))
        vsize = int(rng.integers(80, 180))
        incomplete = index > 0 and float(rng.random()) < incomplete_fraction
        if incomplete:
            refs = None
        elif index == 0 or float(rng.random()) > 0.5:
            refs = [{"kind": "coinbase"}]
        else:
            parent = int(rng.integers(0, index))
            refs = [{"kind": "parent", "txid": f"s{parent}", "vout": int(index % 2), "confirmed": False}]
        row = {
            "txid": f"s{index}",
            "fee": fee,
            "fee_rate": fee / vsize,
            "size": vsize,
            "vsize": vsize,
            "vsize_vb": float(vsize),
            "vsize_reliable": True,
            "weight": vsize * 4,
            "weight_from_api": True,
            "found_at": "2026-01-01T00:00:00+00:00",
        }
        if refs is not None:
            row["input_refs"] = refs
        rows.append(row)
    return pd.DataFrame(rows)


def _summary(experiment_id: str, congestion: str, snapshot_n: int, builder: str, payload: dict) -> dict:
    fee = payload.get("total_fee_satoshis")
    size = payload.get("total_size")
    validation = payload.get("validation") or {}
    coverage = payload.get("coverage") or {}
    runtime = payload.get("runtime") or {}
    return {
        "experiment_id": experiment_id,
        "source": "synthetic",
        "congestion": congestion,
        "snapshot_id": experiment_id,
        "captured_at": "2026-01-01T00:00:00+00:00",
        "snapshot_transactions": snapshot_n,
        "builder": builder,
        "builder_version": payload.get("builder_version"),
        "model_version": (payload.get("model") or {}).get("active_version"),
        "model_role": (payload.get("model") or {}).get("model_role"),
        "predictions_are_validated": False,
        "capacity_limit": payload.get("capacity_limit"),
        "capacity_unit": payload.get("capacity_unit"),
        "graph_version": payload.get("graph_version") or GRAPH_VERSION,
        "status": payload.get("status"),
        "tx_count": payload.get("tx_count"),
        "total_fee_satoshis": fee,
        "total_fee_reliable": payload.get("total_fee_reliable"),
        "total_size": size,
        "fill_pct": payload.get("fill_pct"),
        "fee_per_capacity": fee_per_capacity(fee, size),
        "validation_status": validation.get("status"),
        "ancestor_inclusion_rate": validation.get("ancestor_inclusion_rate"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "duplicate_count": validation.get("duplicate_count"),
        "duration_seconds": payload.get("duration_seconds"),
        "graph_seconds": runtime.get("graph_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "peak_memory_bytes": runtime.get("peak_memory_bytes"),
        "complete_inputs": coverage.get("transactions_with_complete_inputs"),
        "partial_inputs": coverage.get("transactions_with_partial_inputs"),
        "unavailable_inputs": coverage.get("transactions_with_unavailable_inputs"),
    }


def _from_block(frame, capacity, graph, block, name: str, started: float) -> dict:
    txids = [str(item) for item in block["txid"].tolist()] if "txid" in block.columns else []
    validation = validate_candidate(frame, txids, capacity, graph)
    size = validation["total_size"]
    limit = float(capacity["limit"])
    return {
        "builder_version": "existing-baseline",
        "status": "success",
        "tx_count": len(txids),
        "txids": txids,
        "total_fee_satoshis": validation["total_fee_satoshis"],
        "total_fee_reliable": validation["total_fee_reliable"],
        "total_size": size,
        "fill_pct": None if size is None or not limit else size / limit * 100.0,
        "capacity_limit": capacity["limit"],
        "capacity_unit": capacity["unit"],
        "validation": validation,
        "coverage": dependency_data_coverage(frame, graph),
        "duration_seconds": perf_counter() - started,
        "runtime": {},
        "model": None,
    }


def _synthetic_capacity(frame: pd.DataFrame, fraction: float) -> dict:
    """Capacity is a documented fraction of this synthetic pool, not a live block.

    The prototype live budget is 1,000,000 units. These pools are much smaller, so
    the full budget would let every builder take every transaction. The fraction
    makes selection capacity-constrained. It is a synthetic assumption.
    """
    total = float(pd.to_numeric(frame["vsize_vb"], errors="coerce").fillna(0).sum()) if "vsize_vb" in frame.columns else 0.0
    limit = int(min(1_000_000, max(200, round(total * fraction))))
    return {"column": "vsize_vb", "unit": "vB", "limit": limit, "pool_vsize_vb": total, "fraction": fraction}


def _record_existing(store, experiment_id, congestion, count, builder, frame, capacity, graph, build, model=None) -> Optional[str]:
    started = perf_counter()
    tracing = not tracemalloc.is_tracing()
    if tracing:
        tracemalloc.start()
    try:
        block = build()
        peak = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else None
        payload = _from_block(frame, capacity, graph, block, builder, started)
        payload["runtime"] = {"graph_seconds": None, "selection_seconds": None, "peak_memory_bytes": int(peak) if peak is not None else None}
        if model is not None:
            payload["model"] = {"active_version": model.get("active_version"), "model_role": model.get("model_role")}
        return store.append(_summary(experiment_id, congestion, count, builder, payload), {"txids": payload["txids"]})
    except Exception as exc:
        return store.append(_summary(experiment_id, congestion, count, builder, {
            "status": "failed",
            "error": str(exc),
            "tx_count": None,
            "total_fee_satoshis": None,
            "total_fee_reliable": False,
            "total_size": None,
            "capacity_limit": capacity["limit"],
            "capacity_unit": capacity["unit"],
            "validation": {"status": "fail"},
            "duration_seconds": perf_counter() - started,
            "runtime": {},
        }), {"error": str(exc)})
    finally:
        if tracing:
            tracemalloc.stop()


def _record_selector(store, experiment_id, congestion, count, builder, capacity, build) -> Optional[str]:
    try:
        result = build()
        result["tx_count"] = len(result.get("txids") or [])
        size = result.get("total_size")
        result["fill_pct"] = None if size is None else float(size) / float(capacity["limit"]) * 100.0
        result["duration_seconds"] = (result.get("runtime") or {}).get("total_seconds")
        return store.append(
            _summary(experiment_id, congestion, count, builder, result),
            {"txids": result.get("txids") or [], "decisions": result.get("decisions") or [], "error": result.get("error")},
        )
    except Exception as exc:
        return store.append(_summary(experiment_id, congestion, count, builder, {
            "status": "failed",
            "error": str(exc),
            "tx_count": None,
            "total_fee_satoshis": None,
            "total_fee_reliable": False,
            "total_size": None,
            "capacity_limit": capacity["limit"],
            "capacity_unit": capacity["unit"],
            "validation": {"status": "fail"},
            "duration_seconds": None,
            "runtime": {},
        }), {"error": str(exc)})


def _builder_stats(rows: list[dict], baseline_mean: Optional[float]) -> dict:
    stats = {}
    for builder in ("miner", "ai", "optimize", "dependency_fee", "dependency_ml"):
        own = [row for row in rows if row.get("builder") == builder]
        fees = [row.get("total_fee_satoshis") for row in own if row.get("total_fee_reliable")]
        times = [row.get("duration_seconds") for row in own if row.get("status") == "success"]
        memory = [row.get("peak_memory_bytes") for row in own if row.get("status") == "success"]
        fee_summary = summarize(fees)
        stats[builder] = {
            "runs": len(own),
            "successes": sum(1 for row in own if row.get("status") == "success"),
            "failures": sum(1 for row in own if row.get("status") != "success"),
            "validation_pass": sum(1 for row in own if row.get("validation_status") == "pass"),
            "fee_satoshis": fee_summary,
            "duration_seconds": summarize(times),
            "peak_memory_bytes": summarize(memory),
            "fee_change_vs_miner_percent": None if builder == "miner" else percent_change(fee_summary["mean"], baseline_mean),
        }
    return stats


def run_suite(root: Path, repeats: int = 3) -> dict:
    regressor, ranker, calibrator, features = load_active_models()
    _ = regressor
    model = describe_models()
    store = ExperimentStore(root)
    # Congestion changes both the fee range and how much of the pool fits.
    # incomplete uses the medium fee range plus missing input lists.
    plans = [
        ("low", 25, 0.0, 0.70),
        ("medium", 50, 0.0, 0.40),
        ("high", 120, 0.0, 0.20),
        ("incomplete", 40, 0.5, 0.40),
    ]
    run_ids: list[str] = []
    for congestion, count, incomplete, fraction in plans:
        for repeat in range(repeats):
            experiment_id = f"synthetic-{congestion}-{count}-r{repeat}"
            frame = synthetic_frame(
                count,
                seed=1000 + repeat * 17 + count,
                congestion="medium" if congestion == "incomplete" else congestion,
                incomplete_fraction=incomplete,
            )
            capacity = _synthetic_capacity(frame, fraction)
            graph = build_dependency_graph(frame)
            recorded = [
                _record_existing(store, experiment_id, congestion, count, "miner", frame, capacity, graph, lambda limit=capacity["limit"], pool=frame: build_miner_block(pool, size_col="vsize_vb", block_size_limit=limit)),
            ]
            ai_holder: dict = {}

            def _ai(pool=frame, limit=capacity["limit"]):
                built = build_ai_block(pool, ranker, features, size_col="vsize_vb", block_size_limit=limit, calibrator=calibrator)
                ai_holder["block"] = built
                return built

            recorded.append(_record_existing(store, experiment_id, congestion, count, "ai", frame, capacity, graph, _ai, model))
            ai_block = ai_holder.get("block", frame.iloc[0:0])

            def _optimized(pool=frame, limit=capacity["limit"], current=ai_block):
                scored = current.attrs.get("scored_pool", pool) if hasattr(current, "attrs") else pool
                return optimize_miner_with_ranker(
                    current,
                    scored if isinstance(scored, pd.DataFrame) and "rank_score" in scored.columns else pool,
                    ranker,
                    features,
                    block_size_limit=limit,
                    size_col="vsize_vb",
                    removal_rate=0.1,
                    calibrator=calibrator,
                    reuse_existing_scores=isinstance(current, pd.DataFrame) and "rank_score" in current.columns,
                )

            recorded.append(_record_existing(store, experiment_id, congestion, count, "optimize", frame, capacity, graph, _optimized))
            recorded.append(_record_selector(
                store, experiment_id, congestion, count, "dependency_fee", capacity,
                lambda pool=frame, budget=capacity, current_graph=graph: select_dependency_fee_rate(pool, budget, current_graph),
            ))

            def _ml(pool=frame, budget=capacity, current_graph=graph):
                from block_builder import build_dependency_aware_ai_block

                return build_dependency_aware_ai_block(
                    pool,
                    ranker,
                    features,
                    budget,
                    calibrator=calibrator,
                    model=model,
                    graph=current_graph,
                )

            recorded.append(_record_selector(store, experiment_id, congestion, count, "dependency_ml", capacity, _ml))
            run_ids.extend(item for item in recorded if item)
    runs = [row for row in store.runs() if row.get("run_id") in set(run_ids)]
    miner_mean = summarize([
        row.get("total_fee_satoshis") for row in runs if row.get("builder") == "miner" and row.get("total_fee_reliable")
    ])["mean"]
    by_congestion = {}
    for congestion, count, _incomplete, fraction in plans:
        subset = [row for row in runs if row.get("congestion") == congestion and row.get("snapshot_transactions") == count]
        by_congestion[f"{congestion}_n{count}_capacity_fraction_{fraction}"] = _builder_stats(subset, summarize([
            row.get("total_fee_satoshis") for row in subset if row.get("builder") == "miner" and row.get("total_fee_reliable")
        ])["mean"])
    report = {
        "source": "synthetic",
        "assumption": (
            "Synthetic transactions with coinbase or in-pool parents, random fees, and virtual sizes from 80 to 180 vB. "
            "Low, medium, and high change the fee ceiling (80, 400, 2000 satoshis) and the capacity fraction of pool virtual size (0.70, 0.40, 0.20). "
            "The incomplete plan removes input lists from about half the transactions and uses the medium fee ceiling with a 0.40 capacity fraction. "
            "These are not Bitcoin network observations. Pooled means mix different sizes and are descriptive only."
        ),
        "repeats": repeats,
        "runs": len(runs),
        "builders": _builder_stats(runs, miner_mean),
        "by_congestion": by_congestion,
        "conclusion": "Inconclusive as a general claim. The sample is a small labeled synthetic suite, not repeated live mempool snapshots.",
    }
    root.mkdir(parents=True, exist_ok=True)
    summary_name = os.path.basename(os.environ.get("BLOCKCHAIN_AI_SUMMARY_NAME", "summary.json"))
    if not summary_name.endswith(".json"):
        summary_name = "summary.json"
    (root / summary_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    destination = Path(__file__).resolve().parent / "experiment_outputs" / "research_runs"
    print(json.dumps(run_suite(destination), indent=2))
