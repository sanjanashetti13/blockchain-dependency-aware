"""Pilot: standalone hybrid versus hybrid that reuses a validated AI seed.

Writes only experiment_outputs/hybrid_seed_reuse_ablation/. Does not modify
other experiment directories, the selector, or the repair algorithm.

tracemalloc is off. Input transactions per second are pool size divided by
the named workflow interval. That is not Bitcoin network TPS. One seed is
not a distribution.

The shared score is computed once per cell. select_dependency_ml is the
selection call inside build_dependency_aware_ai_block after that score.
The API scores again inside hybrid; this pilot does not, so these workflow
times are not dashboard wall times.

Seed reuse is taken from seed_source == "provided_ai_selection".
runtime.seed_reused is only bool(seed_txids) and is not that proof.
"""

from __future__ import annotations

import json
import platform
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import _score_pool_for_ai
from config import HYBRID_SCORE_COL
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate, select_dependency_ml
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_seed_reuse_ablation"
PROTECTED = (
    ROOT / "experiment_outputs" / "hybrid_wallclock_scalability",
    ROOT / "experiment_outputs" / "hybrid_scalability",
    ROOT / "experiment_outputs" / "scalability_primary",
    ROOT / "experiment_outputs" / "hybrid_stage_profile",
    ROOT / "experiment_outputs" / "hybrid_performance_optimization",
    ROOT / "experiment_outputs" / "full_dataset_dashboard_audit",
)
CAPACITY_VB = 1_000_000
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}
SEED = 11001
GENERATION_LIMIT_SECONDS = 1200.0
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)
SIZES = (20_000, 100_000)


def refuse_protected(path: Path) -> None:
    resolved = path.resolve()
    for protected in PROTECTED:
        if resolved == protected.resolve():
            raise RuntimeError(f"Refusing to write the protected directory {protected}.")
    if resolved.name != "hybrid_seed_reuse_ablation":
        raise RuntimeError(f"Unexpected output directory {resolved}.")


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


def _valid_fee(result: dict) -> float | None:
    validation = result.get("validation") or {}
    if validation.get("status") not in {"pass", "empty"}:
        return None
    if not result.get("total_fee_reliable"):
        return None
    fee = result.get("total_fee_satoshis")
    return None if fee is None else float(fee)


def _pack(name: str, result: dict | None, error: str | None, workflow_seconds: float, n: int) -> dict:
    if result is None:
        return {
            "mode": name,
            "status": "failed",
            "error": error,
            "optimal": False,
            "validation_status": None,
            "total_fee_satoshis": None,
            "workflow_seconds": workflow_seconds,
            "input_per_second": None if workflow_seconds <= 0 else n / workflow_seconds,
        }
    validation = result.get("validation") or {}
    runtime = result.get("runtime") or {}
    repair = result.get("repair") if isinstance(result.get("repair"), dict) else {}
    valid = validation.get("status") in {"pass", "empty"}
    fee = _valid_fee(result)
    size = result.get("total_size") if valid else None
    seed_source = result.get("seed_source")
    return {
        "mode": name,
        "status": result.get("status"),
        "error": error or result.get("error"),
        "optimal": result.get("optimal"),
        "seed_source": seed_source,
        "seed_reused_flag": runtime.get("seed_reused"),
        "verified_seed_reused": seed_source == "provided_ai_selection",
        "validation_status": validation.get("status"),
        "consensus_validation": validation.get("consensus_validation"),
        "tx_count": len(result.get("txids") or []) if valid else None,
        "txids": list(result.get("txids") or []) if valid else [],
        "total_fee_satoshis": fee,
        "total_size": size,
        "capacity_utilization": None if size is None else float(size) / CAPACITY_VB,
        "seed_seconds": runtime.get("seed_seconds"),
        "repair_seconds": runtime.get("repair_seconds"),
        "hybrid_call_seconds": runtime.get("total_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "repair_validation_seconds": repair.get("validation_seconds"),
        "repair_validations": repair.get("validations"),
        "candidates_considered": repair.get("candidates_considered"),
        "feasible_candidates": repair.get("feasible_candidates"),
        "accepted_repairs": repair.get("accepted"),
        "stopped_reason": repair.get("stopped_reason"),
        "best_fee_satoshis": repair.get("best_fee_satoshis") if valid else None,
        "initial_fee_satoshis": repair.get("initial_fee_satoshis") if valid else None,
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
        "workflow_seconds": workflow_seconds,
        "input_per_second": None if workflow_seconds <= 0 else n / workflow_seconds,
        "timing_scope": runtime.get("timing_scope"),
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


def _cell(plan, size, ranker, calibrator, features, model) -> dict:
    load_started = perf_counter()
    frame, _truth = generate_synthetic_mempool(
        size,
        SEED,
        capacity_vb=CAPACITY_VB,
        max_depth=plan["max_depth"],
        fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"],
        conflict_rate=plan["conflict_rate"],
    )
    load_seconds = perf_counter() - load_started
    generation_exceeded_limit = load_seconds > GENERATION_LIMIT_SECONDS
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    scores, score_seconds = _scores(frame, ranker, features, calibrator)
    limits = None
    adaptive = size >= 20_000

    ai_started = perf_counter()
    ai = select_dependency_ml(frame, CAPACITY, scores, model=model, graph=graph, trace_memory=False)
    ai_seconds = perf_counter() - ai_started
    ai_validation = (ai.get("validation") or {}).get("status")
    ai_fee = _valid_fee(ai)
    ai_ids = [str(txid) for txid in ai.get("txids") or []] if ai_validation in {"pass", "empty"} else []

    standalone_started = perf_counter()
    try:
        standalone_result = select_hybrid_repair(
            frame, CAPACITY, scores, model=model, graph=graph,
            seed_txids=None, engine="cached", adaptive=adaptive, trace_memory=False,
        )
        standalone_error = None
    except Exception as exc:
        standalone_result = None
        standalone_error = str(exc)
    standalone_call = perf_counter() - standalone_started
    standalone_workflow = score_seconds + float((standalone_result or {}).get("runtime", {}).get("total_seconds") or standalone_call)

    seeded_error = None
    seeded_result = None
    seeded_call = None
    if not ai_ids:
        seeded_error = "AI selection did not validate, so no seed was supplied."
    else:
        seeded_started = perf_counter()
        try:
            seeded_result = select_hybrid_repair(
                frame, CAPACITY, scores, model=model, graph=graph,
                seed_txids=ai_ids, engine="cached", adaptive=adaptive, trace_memory=False,
            )
        except Exception as exc:
            seeded_error = str(exc)
        seeded_call = perf_counter() - seeded_started
    seeded_hybrid_total = float((seeded_result or {}).get("runtime", {}).get("total_seconds") or seeded_call or 0.0)
    seeded_workflow = score_seconds + ai_seconds + seeded_hybrid_total
    standalone = _pack("standalone", standalone_result, standalone_error, standalone_workflow, size)
    seeded = _pack("seeded", seeded_result, seeded_error, seeded_workflow, size)
    repair_only = None if seeded_result is None else (seeded_result.get("runtime") or {}).get("repair_seconds")
    standalone_txids = standalone.pop("txids", None) or []
    seeded_txids = seeded.pop("txids", None) or []
    status = "completed"
    if standalone.get("status") == "failed" or seeded.get("status") == "failed" or seeded_error:
        status = "failed"
    return {
        "plan": plan["name"],
        "n": size,
        "seed": SEED,
        "capacity_vb": CAPACITY_VB,
        "status": status,
        "measurement": "wall_clock",
        "trace_memory": False,
        "warmup": "One untimed 400-transaction fee-rate call before the first cell.",
        "call_order": "shared score, AI select_dependency_ml, standalone hybrid, seeded hybrid",
        "load_seconds": load_seconds,
        "generation_exceeded_limit": generation_exceeded_limit,
        "graph_seconds": graph_seconds,
        "score_seconds": score_seconds,
        "ai_selection_seconds": ai_seconds,
        "ai_validation_status": ai_validation,
        "ai_fee_satoshis": ai_fee,
        "ai_tx_count": len(ai_ids) if ai_fee is not None else None,
        "standalone": standalone,
        "seeded": seeded,
        "incremental_repair_seconds": repair_only,
        "supplied_seed_check_seconds": None if seeded_result is None else (seeded_result.get("runtime") or {}).get("seed_seconds"),
        "seed_fees_match": (
            standalone.get("initial_fee_satoshis") is not None
            and ai_fee is not None
            and abs(float(standalone["initial_fee_satoshis"]) - float(ai_fee)) <= 1e-6
            and seeded.get("initial_fee_satoshis") is not None
            and abs(float(seeded["initial_fee_satoshis"]) - float(ai_fee)) <= 1e-6
        ),
        "final_fees_match": (
            standalone.get("total_fee_satoshis") is not None
            and seeded.get("total_fee_satoshis") is not None
            and abs(float(standalone["total_fee_satoshis"]) - float(seeded["total_fee_satoshis"])) <= 1e-6
        ),
        "final_txids_match": standalone_txids == seeded_txids and bool(standalone_txids or seeded_txids),
        "timing_note": (
            "workflow_seconds sums non-overlapping intervals: one shared score, "
            "and for the seeded mode the AI selection plus the hybrid call. "
            "incremental_repair_seconds is the repair loop only and is not a workflow time. "
            "hybrid total_seconds excludes the shared score and the supplied graph."
        ),
        "limits_unused": limits,
    }


def main() -> None:
    refuse_protected(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sink = OUTPUT / "rows.jsonl"
    done = _done(sink)
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    warmup_frame, _truth = generate_synthetic_mempool(400, SEED, capacity_vb=CAPACITY_VB, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)
    select_dependency_fee_rate(warmup_frame, CAPACITY, trace_memory=False)
    for size in SIZES:
        for plan in PLANS:
            key = (plan["name"], size, SEED)
            if key in done:
                continue
            print(f"cell {plan['name']} n={size}", flush=True)
            try:
                row = _cell(plan, size, ranker, calibrator, features, model)
            except Exception as exc:
                row = {
                    "plan": plan["name"],
                    "n": size,
                    "seed": SEED,
                    "status": "failed",
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            with sink.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            seeded = row.get("seeded") or {}
            print(
                f"  {row.get('status')} reuse={seeded.get('verified_seed_reused')} "
                f"fees_match={row.get('final_fees_match')} "
                f"standalone={seeded and row.get('standalone', {}).get('workflow_seconds')} "
                f"seeded_workflow={seeded.get('workflow_seconds')} "
                f"repair={row.get('incremental_repair_seconds')}",
                flush=True,
            )
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = {
        "experiment": "hybrid_seed_reuse_ablation",
        "versions": _versions(),
        "trace_memory": False,
        "capacity_vb": CAPACITY_VB,
        "seed": SEED,
        "generation_limit_seconds": GENERATION_LIMIT_SECONDS,
        "plans": [plan["name"] for plan in PLANS],
        "sizes": list(SIZES),
        "completed": sum(1 for row in rows if row.get("status") == "completed"),
        "failed": sum(1 for row in rows if row.get("status") == "failed"),
        "skipped": sum(1 for row in rows if row.get("status") == "skipped"),
        "expected": len(PLANS) * len(SIZES),
        "throughput": "input_per_second uses that mode's workflow_seconds. incremental_repair_seconds is not a workflow.",
        "not_bitcoin_consensus": True,
        "optimal_expected": False,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"completed {summary['completed']} failed {summary['failed']} skipped {summary['skipped']} / {summary['expected']}")


if __name__ == "__main__":
    main()
