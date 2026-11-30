"""Held-out effort comparison. Model weights are the existing artifacts.

Adoption requires at least eight untouched instances where one fee-rate
evaluation misses a completed exact fee, the exact set is in the candidate
list, XGBoost reaches that fee in fewer evaluations than stored-fee order,
and its median time to that fee is not higher. This file does not retrain.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candidate_validation import validate_candidate
from dck_pathwidth import select_pathwidth_exact
from dependency_graph import build_dependency_graph
from dependency_selector import _topological
from experiments.ml_local_search.xgb_rank import load_ranker
from extension_generation import EXTENSION_FEATURES, enumerate_extension_actions
from fee_local_search import enumerate_baseline_moves
from search_effort import (
    BASELINE_EVALUATIONS,
    MIN_GAP_INSTANCES,
    evaluations_until_fee,
    order_by_ranker,
    order_by_stored_fee,
    stored_accounting_fee,
)
from synthetic_mempool import generate_synthetic_mempool

OUT = ROOT / "experiment_outputs" / "search_effort"
MOVE_ARTIFACT = ROOT / "experiments" / "ml_local_search" / "artifacts" / "xgb_fee_delta.joblib"
EXTENSION_ARTIFACT = ROOT / "experiments" / "ml_local_search" / "artifacts" / "xgb_extension_actions.joblib"
TEST_SEEDS = tuple(range(74011, 74027))
SPECS = (
    ("conflicts", dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.5)),
    ("mixed", dict(max_depth=3, fanout=2, independent_fraction=0.4, conflict_rate=0.3)),
    ("chain", dict(max_depth=20, fanout=1, independent_fraction=0.0, conflict_rate=0.0)),
    ("branch", dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.0)),
    ("independent", dict(max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)),
)


def _instance(seed: int) -> dict:
    structure, spec = SPECS[seed % len(SPECS)]
    capacity = 12 if seed % 2 else 18
    frame, _truth = generate_synthetic_mempool(
        9, seed, capacity_vb=capacity, fee_low=3, fee_high=40, vsize_low=2, vsize_high=6, **spec,
    )
    return {"seed": seed, "structure": structure, "capacity": capacity, "frame": frame}


def _selected() -> list[dict]:
    """The first sixteen seeds from 74011. Move count is not a filter."""
    found = []
    for seed in TEST_SEEDS:
        item = _instance(seed)
        cap = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
        item["moves"] = enumerate_baseline_moves(item["frame"], cap)
        found.append(item)
    return found


def _validated_fee(frame, txids, capacity, graph) -> tuple[float | None, float]:
    ordered, error = _topological(list(txids), graph)
    started = perf_counter()
    if error:
        return None, perf_counter() - started
    checked = validate_candidate(frame, ordered, capacity, graph)
    elapsed = perf_counter() - started
    reliable = checked.get("status") == "pass" and checked.get("total_fee_reliable") and checked.get("total_fee_satoshis") is not None
    if not reliable:
        return None, elapsed
    return float(checked["total_fee_satoshis"]), elapsed


def _walk(frame, capacity, graph, ordered, exact_fee) -> dict:
    fees = []
    validation_seconds = 0.0
    reached = None
    for move in ordered:
        fee, elapsed = _validated_fee(frame, move["txids"], capacity, graph)
        fees.append(fee)
        validation_seconds += elapsed
        if fee is not None and abs(fee - exact_fee) <= 1e-6:
            reached = len(fees)
            break
    return {
        "evaluations_to_exact": reached,
        "reached": reached is not None,
        "validation_seconds": validation_seconds,
        "evaluated": len(fees),
    }


def _median(values: list[float]) -> float | None:
    return None if not values else float(statistics.median(values))


def _extension_ranker():
    import joblib
    import pandas as pd

    bundle = joblib.load(EXTENSION_ARTIFACT)
    columns = list(bundle["feature_columns"])
    if columns != list(EXTENSION_FEATURES):
        raise ValueError("Extension artifact features do not match EXTENSION_FEATURES.")

    def rank(action):
        row = pd.DataFrame([{column: float(action["features"][column]) for column in columns}])
        return float(bundle["model"].predict(row)[0])

    return rank


def _summarize(rows: list[dict], prefix: str) -> dict:
    comparable = [row for row in rows if row["gap"] and row[f"{prefix}_exact_in_candidates"]]
    xgb_evals = [row[f"{prefix}_xgb_evaluations"] for row in comparable if row[f"{prefix}_xgb_evaluations"] is not None]
    fee_evals = [row[f"{prefix}_stored_evaluations"] for row in comparable if row[f"{prefix}_stored_evaluations"] is not None]
    fewer = sum(
        1 for row in comparable
        if row[f"{prefix}_xgb_evaluations"] is not None
        and row[f"{prefix}_stored_evaluations"] is not None
        and row[f"{prefix}_xgb_evaluations"] < row[f"{prefix}_stored_evaluations"]
    )
    more = sum(
        1 for row in comparable
        if row[f"{prefix}_xgb_evaluations"] is not None
        and row[f"{prefix}_stored_evaluations"] is not None
        and row[f"{prefix}_xgb_evaluations"] > row[f"{prefix}_stored_evaluations"]
    )
    equal = sum(
        1 for row in comparable
        if row[f"{prefix}_xgb_evaluations"] is not None
        and row[f"{prefix}_stored_evaluations"] is not None
        and row[f"{prefix}_xgb_evaluations"] == row[f"{prefix}_stored_evaluations"]
    )
    xgb_time = [row[f"{prefix}_xgb_seconds"] for row in comparable if row[f"{prefix}_xgb_reached"]]
    stored_time = [row[f"{prefix}_stored_seconds"] for row in comparable if row[f"{prefix}_stored_reached"]]
    median_xgb_evals = _median(xgb_evals)
    median_stored_evals = _median(fee_evals)
    median_xgb_time = _median(xgb_time)
    median_stored_time = _median(stored_time)
    adopt = bool(
        len(comparable) >= MIN_GAP_INSTANCES
        and all(row[f"{prefix}_xgb_reached"] for row in comparable)
        and median_xgb_evals is not None
        and median_stored_evals is not None
        and median_xgb_evals < median_stored_evals
        and median_xgb_time is not None
        and median_stored_time is not None
        and median_xgb_time <= median_stored_time
    )
    return {
        "gap_instances_with_exact_candidate": len(comparable),
        "xgb_fewer_evaluations": fewer,
        "xgb_equal_evaluations": equal,
        "xgb_more_evaluations": more,
        "median_xgb_evaluations": median_xgb_evals,
        "median_stored_evaluations": median_stored_evals,
        "median_xgb_seconds_when_reached": median_xgb_time,
        "median_stored_seconds_when_reached": median_stored_time,
        "adopt": adopt,
        "significance_claimed": False,
    }


def main() -> None:
    ranker = load_ranker(MOVE_ARTIFACT)
    extension_ranker = _extension_ranker()
    rows = []
    for item in _selected():
        cap = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
        frame = item["frame"]
        graph = build_dependency_graph(frame)
        exact = select_pathwidth_exact(frame, cap, graph=graph)
        exact_ok = (
            exact.get("optimal") is True
            and exact.get("exactness") == "exact"
            and (exact.get("validation") or {}).get("status") == "pass"
            and exact.get("total_fee_satoshis") is not None
        )
        exact_fee = float(exact["total_fee_satoshis"]) if exact_ok else None
        moves = item["moves"].get("moves") or []
        raw_fee = item["moves"].get("baseline_fee")
        if raw_fee is None:
            rows.append({
                "seed": item["seed"],
                "structure": item["structure"],
                "capacity": item["capacity"],
                "ancestor_fee": None,
                "exact_fee": None,
                "exactness": None,
                "gap": False,
                "move_count": 0,
                "move_exact_in_candidates": False,
                "move_ranker_error": None,
                "move_stored_evaluations": None,
                "move_xgb_evaluations": None,
                "move_stored_reached": False,
                "move_xgb_reached": False,
                "move_stored_seconds": None,
                "move_xgb_seconds": None,
                "move_xgb_scoring_seconds": None,
                "extension_count": 0,
                "extension_exact_in_candidates": False,
                "extension_ranker_error": None,
                "extension_stored_evaluations": None,
                "extension_xgb_evaluations": None,
                "extension_stored_reached": False,
                "extension_xgb_reached": False,
                "extension_stored_seconds": None,
                "extension_xgb_seconds": None,
                "first_stored_fee": None,
            })
            continue
        baseline_fee = float(raw_fee)
        generation_fees = []
        for move in moves:
            fee, _elapsed = _validated_fee(frame, move["txids"], cap, graph)
            generation_fees.append(fee)
            if len(generation_fees) >= BASELINE_EVALUATIONS:
                break
        baseline_hit = exact_fee is not None and evaluations_until_fee(generation_fees, exact_fee) is not None
        exact_ids = tuple(sorted(str(txid) for txid in exact.get("txids") or [])) if exact_ok else None
        move_ids = {tuple(move["txids"]) for move in moves}
        stored = order_by_stored_fee(moves, baseline_fee)
        guided, error, score_seconds = order_by_ranker(moves, baseline_fee, ranker)
        stored_walk = _walk(frame, cap, graph, stored, exact_fee) if exact_fee is not None else None
        guided_walk = _walk(frame, cap, graph, guided, exact_fee) if exact_fee is not None else None
        listed = enumerate_extension_actions(frame, cap, graph)
        actions = listed.get("actions") or []
        ext_stored = sorted(actions, key=lambda action: (-action["features"]["accounting_delta"], tuple(action["txids"])))
        ext_guided, ext_error, ext_score_seconds = order_by_ranker(actions, baseline_fee, extension_ranker)
        ext_stored_walk = _walk(frame, cap, graph, ext_stored, exact_fee) if exact_fee is not None else None
        ext_guided_walk = _walk(frame, cap, graph, ext_guided, exact_fee) if exact_fee is not None else None
        row = {
            "seed": item["seed"],
            "structure": item["structure"],
            "capacity": item["capacity"],
            "ancestor_fee": baseline_fee,
            "exact_fee": exact_fee,
            "exactness": exact.get("exactness"),
            "gap": bool(exact_fee is not None and not baseline_hit and exact_fee > baseline_fee + 1e-9),
            "move_count": len(moves),
            "move_exact_in_candidates": bool(exact_ids is not None and exact_ids in move_ids),
            "move_ranker_error": error,
            "move_stored_evaluations": None if stored_walk is None else stored_walk["evaluations_to_exact"],
            "move_xgb_evaluations": None if guided_walk is None else guided_walk["evaluations_to_exact"],
            "move_stored_reached": bool(stored_walk and stored_walk["reached"]),
            "move_xgb_reached": bool(guided_walk and guided_walk["reached"]),
            "move_stored_seconds": None if stored_walk is None else stored_walk["validation_seconds"],
            "move_xgb_seconds": None if guided_walk is None else score_seconds + guided_walk["validation_seconds"],
            "move_xgb_scoring_seconds": score_seconds,
            "extension_count": len(actions),
            "extension_exact_in_candidates": bool(exact_ids is not None and exact_ids in {tuple(action["txids"]) for action in actions}),
            "extension_ranker_error": ext_error,
            "extension_stored_evaluations": None if ext_stored_walk is None else ext_stored_walk["evaluations_to_exact"],
            "extension_xgb_evaluations": None if ext_guided_walk is None else ext_guided_walk["evaluations_to_exact"],
            "extension_stored_reached": bool(ext_stored_walk and ext_stored_walk["reached"]),
            "extension_xgb_reached": bool(ext_guided_walk and ext_guided_walk["reached"]),
            "extension_stored_seconds": None if ext_stored_walk is None else ext_stored_walk["validation_seconds"],
            "extension_xgb_seconds": None if ext_guided_walk is None else ext_score_seconds + ext_guided_walk["validation_seconds"],
            "first_stored_fee": None if not moves else stored_accounting_fee(stored[0], baseline_fee),
        }
        rows.append(row)
    move_summary = _summarize(rows, "move")
    extension_summary = _summarize(rows, "extension")
    summary = {
        "question": "evaluations_and_runtime_to_exact_fee",
        "synthetic": True,
        "model_retrained": False,
        "baseline_evaluations": BASELINE_EVALUATIONS,
        "minimum_gap_instances_for_adoption": MIN_GAP_INSTANCES,
        "test_seeds": [row["seed"] for row in rows],
        "excluded_from_this_split": [16014, 72011, 72211, 73011, 73101],
        "rows": rows,
        "one_root_moves": move_summary,
        "extension_actions": extension_summary,
        "adopt": False,
        "significance_claimed": False,
        "enable_by_default": False,
    }
    summary["adopt"] = bool(move_summary["adopt"] or extension_summary["adopt"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "seeds": summary["test_seeds"],
        "gaps": sum(1 for row in rows if row["gap"]),
        "one_root": move_summary,
        "extension": extension_summary,
        "adopt": summary["adopt"],
    }, indent=2))


if __name__ == "__main__":
    main()
