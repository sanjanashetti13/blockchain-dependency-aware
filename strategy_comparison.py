"""Offline comparison of selection strategies on frozen synthetic snapshots.

Heuristic builders, the pathwidth solver, and the experimental guidance
classifier stay distinct. A classifier score is not a block fee, and an
unsupported exact solve is not given an optimal fee. This module does not
change those implementations.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import pandas as pd

from block_builder import build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from config import MODEL_FEATURES
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate, select_dependency_ml
from dck_pathwidth import select_pathwidth_exact
from exact_label_dataset import FEATURE_COLUMNS, _coinbase, _features, _parent, _row
from experiments.ml_guidance.guidance import ARTIFACT_DIR, load_bundle, predict_guidance
from feature_engineering import generate_live_features
from model_registry import load_active_models
from synthetic_mempool import generate_synthetic_mempool
from controlled_benchmark import CAPACITY_VB, SEED, generate_controlled_benchmark

OUTPUT_PATH = Path(__file__).resolve().parent / "experiment_outputs" / "strategy_comparison" / "summary.json"
REFERENCE_TIME = pd.Timestamp("2026-01-01T00:00:00+00:00")
REPETITIONS = 3


def _fingerprint(frame: pd.DataFrame) -> str:
    payload = frame.to_dict(orient="records")
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _capacity(limit: int) -> dict[str, Any]:
    return {"column": "vsize_vb", "unit": "vB", "limit": int(limit)}


def _synthetic(name: str, n: int, seed: int, capacity: int, **kwargs: Any) -> dict[str, Any]:
    options = {"fee_low": 3, "fee_high": 30, "vsize_low": 2, "vsize_high": 4}
    options.update(kwargs)
    frame, truth = generate_synthetic_mempool(n, seed, capacity_vb=capacity, **options)
    return {
        "name": name,
        "frame": frame,
        "capacity_vb": capacity,
        "fingerprint": _fingerprint(frame),
        "role": "prior_workload" if name in {"A", "B", "C"} else "new_bounded_case",
        "generator": {"seed": seed, "n": n, **options},
        "edges": len(truth["edges"]),
        "conflict_groups": len(truth["conflicts"]),
    }


def _hand(name: str, rows: list[dict[str, Any]], capacity: int, note: str) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    return {
        "name": name,
        "frame": frame,
        "capacity_vb": capacity,
        "fingerprint": _fingerprint(frame),
        "role": "new_bounded_case",
        "generator": {"note": note},
        "edges": None,
        "conflict_groups": None,
    }


def snapshots() -> list[dict[str, Any]]:
    """Frozen pools. A, B, and C repeat the earlier workload definitions."""
    controlled, truth = generate_controlled_benchmark(SEED)
    pools = [{
        "name": "A",
        "frame": controlled,
        "capacity_vb": CAPACITY_VB,
        "fingerprint": truth["fingerprint"],
        "role": "prior_workload",
        "generator": {"dataset": "controlled-dependency-benchmark", "seed": SEED},
        "edges": len(truth["edges"]),
        "conflict_groups": len(truth["conflicts"]),
    }]
    pools.append(_synthetic(
        "B", 8, 51001, 12,
        max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0,
    ))
    pools.append(_synthetic(
        "C", 8, 61007, 16,
        max_depth=4, fanout=2, independent_fraction=0.25, conflict_rate=0.5,
    ))
    pools.append(_synthetic(
        "chain", 6, 72005, 14,
        max_depth=20, fanout=1, independent_fraction=0.0, conflict_rate=0.0,
        fee_low=3, fee_high=20,
    ))
    pools.append(_synthetic(
        "conflicts", 6, 73005, 12,
        max_depth=2, fanout=2, independent_fraction=0.3, conflict_rate=0.7,
    ))
    pools.append(_synthetic(
        "disconnected", 6, 74011, 12,
        max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0,
    ))
    pools.append(_synthetic(
        "tight", 6, 74001, 6,
        max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0,
    ))
    tie_rows = [_row(f"equal-{index}", 8, 2, _coinbase()) for index in range(6)]
    pools.append(_hand("equal-fee", tie_rows, 4, "six equal fee and size coinbase transactions; several two-transaction optima"))
    wide = [_row("hub", 4, 2, _coinbase())]
    wide.extend(_row(f"leaf-{index}", 6, 2, [_parent("hub", 0)]) for index in range(9))
    pools.append(_hand("unsupported-star", wide, 8, "ten-vertex conflict star above the pathwidth layout cutoff"))
    return pools


def valid_revenue(validation: Optional[dict[str, Any]], *, optimal: Optional[bool] = None, exactness: Optional[str] = None) -> Optional[float]:
    """Credit a fee only for a passing prototype check.

    Exact revenue is credited only when that check also follows a completed
    exact solve. An empty or failed candidate contributes no revenue.
    """
    if not validation or validation.get("status") != "pass":
        return None
    if exactness is not None and not (optimal is True and exactness == "exact"):
        return None
    if not validation.get("total_fee_reliable"):
        return None
    return float(validation["total_fee_satoshis"])


def _raw_fee(frame: pd.DataFrame, txids: list[str]) -> Optional[float]:
    if not txids:
        return None
    fees = frame.set_index(frame["txid"].astype(str))["fee"]
    try:
        return float(sum(float(fees.loc[txid]) for txid in txids))
    except (KeyError, TypeError, ValueError):
        return None


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2)


def _record(
    name: str,
    kind: str,
    txids: list[str],
    validation: Optional[dict[str, Any]],
    wall_seconds: list[float],
    *,
    optimal: Optional[bool] = None,
    exactness: Optional[str] = None,
    raw_fee: Optional[float] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    revenue = valid_revenue(validation, optimal=optimal, exactness=exactness)
    size = None if not validation else validation.get("total_size")
    limit = None if not validation else validation.get("capacity_limit")
    item = {
        "method": name,
        "kind": kind,
        "valid_fee_satoshis": revenue,
        "raw_fee_satoshis": raw_fee,
        "selected_transactions": len(txids),
        "txids": list(txids),
        "total_size": size,
        "capacity_utilization": None if size is None or not limit else float(size) / float(limit),
        "dependency_order_valid": None if not validation else bool(validation.get("dependency_order_valid")),
        "conflict_free": None if not validation else bool(validation.get("conflict_free")),
        "within_capacity": None if not validation else bool(validation.get("within_capacity")),
        "validation_status": None if not validation else validation.get("status"),
        "wall_seconds_median": _median(wall_seconds) if wall_seconds else None,
        "wall_seconds_repetitions": len(wall_seconds),
        "optimal": optimal,
        "exactness": exactness,
    }
    if extra:
        item.update(extra)
    return item


def _prepare_legacy_features(frame: pd.DataFrame) -> pd.DataFrame:
    engineered = generate_live_features(frame, reference_time=REFERENCE_TIME)
    deduped = engineered.drop_duplicates("txid", keep="last")
    indexed = deduped.set_index(deduped["txid"].astype(str))
    work = frame.copy()
    for column in MODEL_FEATURES:
        work[column] = work["txid"].astype(str).map(indexed[column])
    return work


def _training_bounds() -> dict[str, tuple[float, float]]:
    from experiments.ml_guidance.guidance import load_verified_rows

    frame, _manifest = load_verified_rows()
    train = frame[frame["split"] == "train"]
    return {
        column: (float(train[column].min()), float(train[column].max()))
        for column in FEATURE_COLUMNS
    }


def _support_reason(feature_rows: list[dict[str, Any]], bounds: dict[str, tuple[float, float]]) -> Optional[str]:
    for row in feature_rows:
        for column, (low, high) in bounds.items():
            value = float(row[column])
            if value < low or value > high:
                return f"{column}={value} is outside the training range [{low}, {high}]"
    return None


def _mean_rank(order: list[str], targets: set[str]) -> Optional[float]:
    if not targets:
        return None
    places = {txid: index + 1 for index, txid in enumerate(order)}
    return float(sum(places[txid] for txid in targets) / len(targets))


def evaluate_snapshot(
    snapshot: dict[str, Any],
    *,
    repetitions: int,
    legacy_models: Optional[tuple[Any, ...]],
    guidance: Optional[dict[str, Any]],
    bounds: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    frame = snapshot["frame"]
    capacity = _capacity(snapshot["capacity_vb"])
    graph = build_dependency_graph(frame)
    prepared = _prepare_legacy_features(frame)
    methods = []

    def time_calls(function, count: int) -> tuple[list[float], Any]:
        last = None
        walls = []
        for _ in range(count):
            started = perf_counter()
            last = function()
            walls.append(perf_counter() - started)
        return walls, last

    miner_walls, miner_block = time_calls(
        lambda: build_miner_block(frame, fee_col="fee_rate", size_col="vsize_vb", block_size_limit=snapshot["capacity_vb"]),
        repetitions,
    )
    miner_ids = [] if miner_block is None else miner_block["txid"].astype(str).tolist()
    miner_validation = validate_candidate(frame, miner_ids, capacity, graph)
    methods.append(_record(
        "miner_fee_rate",
        "heuristic",
        miner_ids,
        miner_validation,
        miner_walls,
        raw_fee=_raw_fee(frame, miner_ids),
        extra={"objective": "greedy fee rate; no dependency closure or conflict exclusion"},
    ))

    ancestor_walls, ancestor = time_calls(
        lambda: select_dependency_fee_rate(frame, capacity, graph),
        repetitions,
    )
    methods.append(_record(
        "ancestor_fee_rate",
        "heuristic",
        list(ancestor.get("txids") or []),
        ancestor.get("validation"),
        ancestor_walls,
        optimal=False,
        raw_fee=_raw_fee(frame, list(ancestor.get("txids") or [])),
        extra={
            "objective": "ancestor package fee per size",
            "builder_version": ancestor.get("builder_version"),
            "eligible_transactions": (ancestor.get("eligibility") or {}).get("eligible_transactions"),
        },
    ))

    if legacy_models is None:
        methods.append(_record(
            "dependency_aware_ai",
            "heuristic",
            [],
            None,
            [],
            extra={"status": "not_run", "reason": "Legacy models were not loaded."},
        ))
    else:
        _regressor, ranker, calibrator, features = legacy_models
        model = {"active_version": "legacy", "model_role": "legacy_unvalidated"}

        def _ai():
            return build_dependency_aware_ai_block(
                prepared, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph,
            )

        ai_walls, ai = time_calls(_ai, repetitions)
        methods.append(_record(
            "dependency_aware_ai",
            "heuristic",
            list(ai.get("txids") or []),
            ai.get("validation"),
            ai_walls,
            optimal=False,
            raw_fee=_raw_fee(frame, list(ai.get("txids") or [])),
            extra={
                "objective": "legacy hybrid final_score per incremental size",
                "builder_version": ai.get("builder_version"),
                "reference_time": str(REFERENCE_TIME),
                "distinct_from_guidance_classifier": True,
            },
        ))

    exact_walls, exact = time_calls(lambda: select_pathwidth_exact(frame, capacity, graph), repetitions)
    exact_ids = list(exact.get("txids") or [])
    eligibility = exact.get("eligibility") or {}
    exact_fee = valid_revenue(exact.get("validation"), optimal=exact.get("optimal"), exactness=exact.get("exactness"))
    methods.append(_record(
        "pathwidth_exact",
        "exact",
        exact_ids,
        exact.get("validation"),
        exact_walls,
        optimal=bool(exact.get("optimal")),
        exactness=exact.get("exactness"),
        raw_fee=None,
        extra={
            "objective": "maximum sum of transaction fees",
            "solver_status": exact.get("status"),
            "reason": exact.get("reason"),
            "eligible_transactions": eligibility.get("eligible_transactions"),
            "snapshot_transactions": len(frame),
            "optimum_covers_full_snapshot": (
                exact.get("optimal") is True
                and exact.get("exactness") == "exact"
                and eligibility.get("eligible_transactions") == len(frame)
            ),
            "decomposition": exact.get("decomposition"),
            "state_count": (exact.get("runtime") or {}).get("state_count"),
        },
    ))

    feature_rows = _features(frame)
    support_reason = _support_reason(feature_rows, bounds)
    guidance_record: dict[str, Any]
    if guidance is None or support_reason:
        guidance_record = _record(
            "experimental_ml_guidance",
            "experimental",
            [],
            None,
            [],
            extra={
                "status": "not_applied",
                "reason": support_reason or "The guidance bundle was not loaded.",
                "objective": "classifier probability is not a fee",
            },
        )
    else:
        scored = predict_guidance(guidance, pd.DataFrame(feature_rows))
        scores = {
            txid: float(probability)
            for txid, probability in zip(scored["txid"].astype(str), scored["in_every_optimum_probability"])
        }
        model = {
            "active_version": "exact-dck-labels-1",
            "model_role": "experimental_in_every_optimum_classifier",
            "warning": "Probabilities are ordering scores, not satoshi fees.",
        }

        def _guided():
            return select_dependency_ml(frame, capacity, scores, model=model, graph=graph)

        guided_walls, guided = time_calls(_guided, repetitions)
        probability_order = sorted(scores, key=lambda txid: (-scores[txid], txid))
        fee_order = frame.sort_values(["fee_rate", "txid"], ascending=[False, True])["txid"].astype(str).tolist()
        targets = set(exact_ids) if exact_fee is not None else set()
        model_rank = _mean_rank(probability_order, targets)
        fee_rank = _mean_rank(fee_order, targets)
        guidance_record = _record(
            "experimental_ml_guidance",
            "experimental",
            list(guided.get("txids") or []),
            guided.get("validation"),
            guided_walls,
            optimal=False,
            raw_fee=_raw_fee(frame, list(guided.get("txids") or [])),
            extra={
                "status": "applied",
                "objective": "existing ancestor selector ordered by guidance probability; threshold was not changed",
                "ordering_against_fee_rate": {
                    "reference": "transactions in the validated exact set, when that set exists",
                    "model_mean_rank": model_rank,
                    "fee_rate_mean_rank": fee_rank,
                    "improves_on_fee_rate_order": (
                        None if model_rank is None or fee_rank is None else bool(model_rank < fee_rank)
                    ),
                },
                "search_was_not_pruned": True,
            },
        )
    methods.append(guidance_record)
    exact_method = next(item for item in methods if item["method"] == "pathwidth_exact")
    for item in methods:
        if item["method"] == "pathwidth_exact":
            item["fee_gap_to_exact"] = 0.0 if exact_fee is not None and exact_method.get("optimum_covers_full_snapshot") else None
            continue
        if exact_fee is None or not exact_method.get("optimum_covers_full_snapshot") or item.get("valid_fee_satoshis") is None:
            item["fee_gap_to_exact"] = None
        else:
            item["fee_gap_to_exact"] = float(exact_fee - item["valid_fee_satoshis"])
    return {
        "name": snapshot["name"],
        "role": snapshot["role"],
        "fingerprint": snapshot["fingerprint"],
        "capacity_vb": snapshot["capacity_vb"],
        "transactions": int(len(frame)),
        "edges": len(graph.get("edges") or []) if snapshot["edges"] is None else snapshot["edges"],
        "conflict_groups": len(graph.get("conflicts") or []) if snapshot["conflict_groups"] is None else snapshot["conflict_groups"],
        "generator": snapshot["generator"],
        "eligibility_rule": (
            "Every method sees the same frozen rows and capacity. "
            "The exact solver can drop repeated-outpoint transactions before search and then reports that eligible count."
        ),
        "methods": methods,
    }


def run_benchmark(repetitions: int = REPETITIONS, output_path: Optional[Path] = None) -> dict[str, Any]:
    started = perf_counter()
    loaded = perf_counter()
    legacy = load_active_models()
    model_load_seconds = perf_counter() - loaded
    guidance = load_bundle(ARTIFACT_DIR / "model.joblib")
    bounds = _training_bounds()
    rows = [
        evaluate_snapshot(snapshot, repetitions=repetitions, legacy_models=legacy, guidance=guidance, bounds=bounds)
        for snapshot in snapshots()
    ]
    applied = []
    for row in rows:
        guidance_row = next(item for item in row["methods"] if item["method"] == "experimental_ml_guidance")
        ordering = guidance_row.get("ordering_against_fee_rate") or {}
        if guidance_row.get("status") == "applied" and ordering.get("improves_on_fee_rate_order") is not None:
            applied.append(ordering["improves_on_fee_rate_order"])
    summary = {
        "measurement": "newly_executed",
        "historical_results_reused": False,
        "historical_note": (
            "Earlier A/B/C timings were not stored as a provenance-complete artifact, "
            "so they are not copied into this table. This run repeats those snapshot definitions."
        ),
        "repetitions": repetitions,
        "legacy_model_load_seconds": model_load_seconds,
        "reference_time": str(REFERENCE_TIME),
        "guidance_artifact": str(ARTIFACT_DIR / "model.joblib"),
        "training_feature_bounds": {key: list(value) for key, value in bounds.items()},
        "ml_ordering_improvements": int(sum(bool(item) for item in applied)),
        "ml_ordering_comparisons": len(applied),
        "snapshots": rows,
        "total_seconds": perf_counter() - started,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = run_benchmark(output_path=OUTPUT_PATH)
    brief = []
    for snapshot in summary["snapshots"]:
        for method in snapshot["methods"]:
            brief.append({
                "snapshot": snapshot["name"],
                "method": method["method"],
                "valid_fee": method["valid_fee_satoshis"],
                "raw_fee": method["raw_fee_satoshis"],
                "validation": method["validation_status"],
                "exactness": method["exactness"],
                "wall": method["wall_seconds_median"],
                "status": method.get("status"),
            })
    print(json.dumps({
        "output": str(OUTPUT_PATH),
        "ml_ordering_improvements": summary["ml_ordering_improvements"],
        "ml_ordering_comparisons": summary["ml_ordering_comparisons"],
        "rows": brief,
    }, indent=2))


if __name__ == "__main__":
    main()
