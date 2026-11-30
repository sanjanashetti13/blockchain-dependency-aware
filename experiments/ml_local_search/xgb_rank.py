"""XGBoost ranking of fee-improving local-search moves.

The saved Ridge file ``move_ranker.joblib`` is not this model and is not overwritten.
Acceptance still requires a strictly higher validated fee. The model only orders proposals.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from dck_pathwidth import select_pathwidth_exact
from fee_local_search import MOVE_FEATURE_COLUMNS, enumerate_baseline_moves, select_fee_improving_local_search
from strategy_comparison import _fingerprint
from synthetic_mempool import generate_synthetic_mempool

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
XGB_PATH = ARTIFACT_DIR / "xgb_fee_delta.joblib"
RF_PATH = ARTIFACT_DIR / "rf_fee_delta.joblib"
OUTPUT_DIR = ROOT / "experiment_outputs" / "xgb_move_ranking"
SEED = 11
# Pre-registered before the held-out run. Not adjusted after seeing test fees.
PRACTICAL_RELATIVE_BAR = 0.001
BUDGET_EVALUATED = 4
TARGET = "training_target_satoshis"
TARGET_UNITS = "satoshis"

# Instance identity decides the split. Rows from one instance never cross splits.
_TRAIN_SEEDS = tuple(range(51011, 51023))
_VALIDATION_SEEDS = tuple(range(51031, 51037))
_TEST_SEEDS = tuple(range(51041, 51051))


def training_target(move: dict[str, Any]) -> float:
    """Satoshis of validated fee change. An invalid proposal credits nothing."""
    if move.get("valid") and move.get("validated_fee_delta") is not None:
        return float(move["validated_fee_delta"])
    return 0.0


def feature_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return frame.loc[:, list(MOVE_FEATURE_COLUMNS)].astype("float64")


def assigned_splits() -> dict[int, str]:
    splits = {seed: "train" for seed in _TRAIN_SEEDS}
    splits.update({seed: "validation" for seed in _VALIDATION_SEEDS})
    splits.update({seed: "test" for seed in _TEST_SEEDS})
    overlap = set(_TRAIN_SEEDS) & set(_VALIDATION_SEEDS) | set(_TRAIN_SEEDS) & set(_TEST_SEEDS) | set(_VALIDATION_SEEDS) & set(_TEST_SEEDS)
    if overlap:
        raise RuntimeError(f"A seed is in more than one split: {sorted(overlap)}")
    return splits


def _candidate_count(seed: int, capacity: int) -> tuple[pd.DataFrame, str, int]:
    frame, _truth = generate_synthetic_mempool(
        6, seed, capacity_vb=capacity, max_depth=3, fanout=2, independent_fraction=0.4,
        conflict_rate=0.3, fee_low=3, fee_high=40, vsize_low=2, vsize_high=8,
    )
    labeled = enumerate_baseline_moves(frame, {"column": "vsize_vb", "unit": "vB", "limit": capacity})
    return frame, _fingerprint(frame), len(labeled.get("moves") or [])


def _first_seeds(start: int, count: int) -> list[tuple[int, int, pd.DataFrame, str]]:
    """First seeds whose ancestor block emits at least two accounting proposals.

    Selection uses proposal count only. It does not look at model scores or test fees.
    """
    found = []
    seed = start
    while len(found) < count:
        if seed > start + 400:
            raise RuntimeError(f"Not enough instances with two proposals after seed {start}.")
        capacity = (16, 20, 24)[seed % 3]
        frame, fingerprint, moves = _candidate_count(seed, capacity)
        if moves >= 2:
            found.append((seed, capacity, frame, fingerprint))
        seed += 1
    return found


def study_instances() -> list[dict[str, Any]]:
    grouped = (
        ("train", 51011, 12),
        ("validation", 52011, 6),
        ("test", 53011, 10),
    )
    instances = []
    for split, start, count in grouped:
        for seed, capacity, frame, fingerprint in _first_seeds(start, count):
            instances.append({
                "instance_id": f"mixed-{seed}-cap{capacity}",
                "seed": seed,
                "split": split,
                "plan": "mixed",
                "frame": frame,
                "capacity": capacity,
                "fingerprint": fingerprint,
                "synthetic": True,
            })
    return instances


def build_rows(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in instances:
        labeled = enumerate_baseline_moves(
            item["frame"],
            {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]},
            include_non_improving=True,
        )
        for index, move in enumerate(labeled.get("moves") or []):
            rows.append({
                "instance_id": item["instance_id"],
                "seed": item["seed"],
                "split": item["split"],
                "plan": item["plan"],
                "fingerprint": item["fingerprint"],
                "move_index": index,
                "move": move["move"],
                "valid": bool(move["valid"]),
                "beneficial": bool(move["beneficial"]) if move["valid"] else False,
                "validated_fee_delta": move["validated_fee_delta"],
                TARGET: training_target(move),
                **move["features"],
            })
    return rows


def _pairwise(frame: pd.DataFrame, scores: np.ndarray) -> Optional[float]:
    correct = 0
    total = 0
    aligned = frame.reset_index(drop=True)
    for _instance, group in aligned.groupby("instance_id"):
        deltas = group[TARGET].to_numpy(dtype=float)
        local = scores[group.index.to_numpy()]
        for left in range(len(group)):
            for right in range(left + 1, len(group)):
                if deltas[left] == deltas[right]:
                    continue
                total += 1
                higher = left if deltas[left] > deltas[right] else right
                lower = right if higher == left else left
                if local[higher] > local[lower]:
                    correct += 1
    if total == 0:
        return None
    return float(correct / total)


def _fit_xgb(train: pd.DataFrame, params: dict[str, Any]):
    from xgboost import XGBRegressor

    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=1,
        **params,
    )
    model.fit(feature_frame(train.to_dict("records")), train[TARGET].to_numpy(dtype=float))
    return model


def _fit_forest(train: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=80,
        max_depth=4,
        random_state=SEED,
        n_jobs=1,
    )
    model.fit(feature_frame(train.to_dict("records")), train[TARGET].to_numpy(dtype=float))
    return model


def train_models(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    train = frame[frame["split"] == "train"]
    validation = frame[frame["split"] == "validation"]
    report: dict[str, Any] = {
        "rows": int(len(frame)),
        "invalid_rows": int((frame["valid"] == False).sum()) if len(frame) else 0,  # noqa: E712
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "trained": False,
        "target": TARGET,
        "target_units": TARGET_UNITS,
        "target_definition": "Validated fee after the move minus the ancestor fee, in satoshis. An invalid proposal has training target 0 and keeps a null validated_fee_delta.",
    }
    if len(train) < 8 or validation.empty or float(train[TARGET].nunique()) < 2:
        report["reason"] = "Not enough target variation to fit the rankers."
        return report
    chosen = None
    chosen_score = None
    grid = []
    for depth, trees in ((2, 40), (3, 80)):
        params = {"max_depth": depth, "n_estimators": trees, "learning_rate": 0.1}
        model = _fit_xgb(train, params)
        score = _pairwise(validation, np.asarray(model.predict(feature_frame(validation.to_dict("records"))), dtype=float))
        grid.append({"max_depth": depth, "n_estimators": trees, "validation_pairwise": score})
        if score is not None and (chosen_score is None or score > chosen_score):
            chosen_score = score
            chosen = model
            report["xgb_params"] = params
    if chosen is None:
        report["reason"] = "Validation pairwise accuracy was undefined."
        report["xgb_grid"] = grid
        return report
    report["trained"] = True
    report["xgb_grid"] = grid
    report["validation_pairwise"] = chosen_score
    report["xgb"] = chosen
    report["forest"] = _fit_forest(train)
    report["feature_columns"] = list(MOVE_FEATURE_COLUMNS)
    return report


def save_bundle(path: Path, model: Any, name: str, params: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model_name": name,
        "model": model,
        "feature_columns": list(MOVE_FEATURE_COLUMNS),
        "feature_dtype": "float64",
        "target": TARGET,
        "target_units": TARGET_UNITS,
        "seed": SEED,
        "params": params,
    }, path)


def load_ranker(path: Path):
    bundle = joblib.load(path)
    columns = list(bundle["feature_columns"])
    if columns != list(MOVE_FEATURE_COLUMNS):
        raise ValueError("The artifact feature order does not match MOVE_FEATURE_COLUMNS.")

    def rank(item: dict[str, Any]) -> float:
        features = item.get("features") or {}
        missing = [column for column in columns if column not in features]
        if missing:
            raise KeyError(",".join(missing))
        row = pd.DataFrame([{column: float(features[column]) for column in columns}], columns=columns)
        predicted = bundle["model"].predict(row)
        return float(predicted[0])

    rank.bundle = bundle  # type: ignore[attr-defined]
    return rank


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_policy(item: dict[str, Any], ranker, *, max_evaluated: int) -> dict[str, Any]:
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
    result = select_fee_improving_local_search(
        item["frame"],
        capacity,
        proposal="fee_rate",
        move_ranker=ranker,
        max_candidates_per_round=10_000,
        max_evaluated=max_evaluated,
        runtime_budget_seconds=5.0,
        order_full_batch=True,
        pair_removal=False,
    )
    validation = result.get("validation") or {}
    reliable = validation.get("status") == "pass" and bool(result.get("total_fee_reliable"))
    return {
        "fee": float(result["total_fee_satoshis"]) if reliable and result.get("total_fee_satoshis") is not None else None,
        "validation": validation.get("status"),
        "generated": result["search"]["candidates_generated"],
        "evaluated": result["search"]["candidates_evaluated"],
        "invalid": result["search"]["invalid_moves"],
        "accepted": result["search"]["accepted_improvements"],
        "guidance_applied": result["search"].get("ml_guidance_applied"),
        "guidance_error": result["search"].get("guidance_error"),
        "guidance_seconds": result["search"].get("guidance_seconds"),
        "total_seconds": result["runtime"]["total_seconds"],
        "evaluation_seconds": result["runtime"].get("evaluation_seconds"),
        "ancestor_fee": result.get("baseline", {}).get("total_fee_satoshis"),
    }


def paired_summary(rows: list[dict[str, Any]], guided_key: str) -> dict[str, Any]:
    relatives = []
    improved = tied = degraded = skipped = 0
    for row in rows:
        baseline = row.get("fee_rate_fee")
        guided = row.get(guided_key)
        if baseline is None or guided is None or float(baseline) <= 0:
            skipped += 1
            continue
        relative = (float(guided) - float(baseline)) / float(baseline)
        relatives.append(relative)
        if relative > 1e-12:
            improved += 1
        elif relative < -1e-12:
            degraded += 1
        else:
            tied += 1
    median = None if not relatives else float(statistics.median(relatives))
    return {
        "compared": len(relatives),
        "skipped": skipped,
        "improved": improved,
        "tied": tied,
        "degraded": degraded,
        "median_relative_fee_change": median,
        "practical_bar": PRACTICAL_RELATIVE_BAR,
        "fee_advantage": bool(median is not None and median >= PRACTICAL_RELATIVE_BAR and degraded == 0 and len(relatives) >= 8),
    }


def candidate_throughput(evaluated: int | None, seconds: float | None) -> float | None:
    if evaluated is None or seconds is None or seconds <= 0:
        return None
    return float(evaluated) / float(seconds)


def main() -> None:
    instances = study_instances()
    rows = build_rows(instances)
    trained = train_models(rows)
    xgb = trained.pop("xgb", None)
    forest = trained.pop("forest", None)
    if xgb is not None and forest is not None:
        save_bundle(XGB_PATH, xgb, "xgboost", trained.get("xgb_params") or {})
        save_bundle(RF_PATH, forest, "random_forest", {"n_estimators": 80, "max_depth": 4, "random_state": SEED})
    test_items = [item for item in instances if item["split"] == "test"]
    comparisons = []
    exact_rows = []
    if XGB_PATH.exists() and RF_PATH.exists():
        xgb_rank = load_ranker(XGB_PATH)
        rf_rank = load_ranker(RF_PATH)
        for item in test_items:
            plain = evaluate_policy(item, None, max_evaluated=BUDGET_EVALUATED)
            guided = evaluate_policy(item, xgb_rank, max_evaluated=BUDGET_EVALUATED)
            forest_row = evaluate_policy(item, rf_rank, max_evaluated=BUDGET_EVALUATED)
            full = evaluate_policy(item, xgb_rank, max_evaluated=48)
            full_plain = evaluate_policy(item, None, max_evaluated=48)
            row = {
                "instance_id": item["instance_id"],
                "seed": item["seed"],
                "plan": item["plan"],
                "fingerprint": item["fingerprint"],
                "capacity_vb": item["capacity"],
                "synthetic": True,
                "max_evaluated": BUDGET_EVALUATED,
                "ancestor_fee": plain["ancestor_fee"],
                "fee_rate_fee": plain["fee"],
                "xgb_fee": guided["fee"],
                "forest_fee": forest_row["fee"],
                "fee_rate_evaluated": plain["evaluated"],
                "xgb_evaluated": guided["evaluated"],
                "forest_evaluated": forest_row["evaluated"],
                "fee_rate_generated": plain["generated"],
                "xgb_generated": guided["generated"],
                "xgb_invalid": guided["invalid"],
                "xgb_guidance_applied": guided["guidance_applied"],
                "xgb_guidance_error": guided["guidance_error"],
                "xgb_guidance_seconds": guided["guidance_seconds"],
                "fee_rate_seconds": plain["total_seconds"],
                "xgb_seconds": guided["total_seconds"],
                "forest_seconds": forest_row["total_seconds"],
                "xgb_evaluation_seconds": guided["evaluation_seconds"],
                "full_budget_fee_rate": full_plain["fee"],
                "full_budget_xgb": full["fee"],
                "xgb_validation": guided["validation"],
            }
            exact = select_pathwidth_exact(item["frame"], {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]})
            exact_fee = None
            if exact.get("optimal") is True and exact.get("exactness") == "exact" and (exact.get("validation") or {}).get("status") == "pass":
                exact_fee = exact.get("total_fee_satoshis")
            row["exactness"] = exact.get("exactness")
            row["exact_optimal"] = exact.get("optimal")
            row["exact_fee"] = exact_fee
            row["xgb_exact_gap"] = None if exact_fee is None or row["xgb_fee"] is None else float(exact_fee) - float(row["xgb_fee"])
            comparisons.append(row)
            exact_rows.append({"instance_id": item["instance_id"], "exactness": row["exactness"], "exact_fee": exact_fee, "xgb_exact_gap": row["xgb_exact_gap"]})
    test_frame = pd.DataFrame([row for row in rows if row["split"] == "test"])
    xgb_test_pairwise = None
    forest_test_pairwise = None
    if XGB_PATH.exists() and not test_frame.empty:
        xgb_rank = load_ranker(XGB_PATH)
        rf_rank = load_ranker(RF_PATH)
        xgb_scores = np.asarray([xgb_rank({"features": row}) for row in test_frame.to_dict("records")], dtype=float)
        rf_scores = np.asarray([rf_rank({"features": row}) for row in test_frame.to_dict("records")], dtype=float)
        xgb_test_pairwise = _pairwise(test_frame, xgb_scores)
        forest_test_pairwise = _pairwise(test_frame, rf_scores)
    decision = paired_summary(comparisons, "xgb_fee")
    forest_decision = paired_summary(comparisons, "forest_fee")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels_path = OUTPUT_DIR / "rows.jsonl"
    labels_path.write_text("".join(json.dumps({key: value for key, value in row.items()}, sort_keys=True, default=str) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "synthetic": True,
        "not_a_real_mempool": True,
        "target": TARGET,
        "target_units": TARGET_UNITS,
        "target_definition": trained.get("target_definition"),
        "feature_columns": list(MOVE_FEATURE_COLUMNS),
        "not_features": ["validated_fee_delta", "beneficial", "valid", "split", "exact_fee", "solver_txids"],
        "practical_bar": PRACTICAL_RELATIVE_BAR,
        "budget_evaluated": BUDGET_EVALUATED,
        "training": {key: value for key, value in trained.items() if key not in {"xgb", "forest"}},
        "xgb_artifact": str(XGB_PATH) if XGB_PATH.exists() else None,
        "xgb_sha256": _sha256(XGB_PATH) if XGB_PATH.exists() else None,
        "forest_artifact": str(RF_PATH) if RF_PATH.exists() else None,
        "forest_sha256": _sha256(RF_PATH) if RF_PATH.exists() else None,
        "preserved_ridge_ranker": str(ARTIFACT_DIR / "move_ranker.joblib"),
        "labels_sha256": _sha256(labels_path),
        "label_rows": len(rows),
        "invalid_rows": sum(1 for row in rows if not row["valid"]),
        "beneficial_rows": sum(1 for row in rows if row["beneficial"]),
        "splits": {
            split: [item["seed"] for item in instances if item["split"] == split]
            for split in ("train", "validation", "test")
        },
        "seed_rule": "Within each split, seeds are the first integers at or above the split start (51011, 52011, 53011) whose ancestor block emits at least two accounting proposals. Proposal count is the only filter.",
        "test_pairwise_accuracy": {"xgboost": xgb_test_pairwise, "random_forest": forest_test_pairwise},
        "budgeted_comparison": comparisons,
        "xgboost_versus_fee_rate": decision,
        "random_forest_versus_fee_rate": forest_decision,
        "exact_reference": exact_rows,
        "enable_by_default": False if not decision.get("fee_advantage") else False,
        "default_reason": "The dashboard builders stay on their existing paths. This ranker is opt-in even if a fee advantage is recorded.",
        "feedback_rate": None,
        "feedback_rate_reason": "No feedback event or interface is defined for a ranked move. A rate was not invented.",
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "xgboost": __import__("xgboost").__version__,
            "joblib": joblib.__version__,
        },
        "seed": SEED,
    }
    # Default stays off regardless of the fee result. The flag records the evaluation call separately.
    summary["fee_advantage_call"] = "FEE_ADVANTAGE" if decision.get("fee_advantage") else "NO_FEE_ADVANTAGE"
    summary["enable_by_default"] = False
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    report = "\n".join([
        "# XGBoost move ranking",
        "",
        "Synthetic instances only. These fees are not a historical or Sipa mempool result.",
        "",
        f"Target: `{TARGET}`, in {TARGET_UNITS}. An invalid proposal is stored with a null validated fee delta and a training target of 0.",
        f"Features: {', '.join(MOVE_FEATURE_COLUMNS)}. The same columns are used for training and for `load_ranker`.",
        f"Held-out call under a budget of {BUDGET_EVALUATED} evaluations: {summary['fee_advantage_call']}.",
        f"Practical bar: median relative valid-fee change of at least {PRACTICAL_RELATIVE_BAR:.1%}, with no degraded test instance, and at least 8 compared instances.",
        f"XGBoost versus fee-rate order: {json.dumps(decision, sort_keys=True)}.",
        f"Random forest versus fee-rate order: {json.dumps(forest_decision, sort_keys=True)}.",
        f"Test pairwise accuracy: {json.dumps(summary['test_pairwise_accuracy'], sort_keys=True)}.",
        "Feedback rate: not defined. This search has no feedback event.",
        "Default dashboard builders are unchanged. The ranker is used only by POST /api/blocks/ml-ranked-search.",
        f"XGBoost fingerprint: {summary['xgb_sha256']}.",
        f"Random forest fingerprint: {summary['forest_sha256']}.",
        f"Label file fingerprint: {summary['labels_sha256']}.",
        "",
    ])
    (OUTPUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "rows": len(rows),
        "trained": trained.get("trained"),
        "xgb_sha256": summary["xgb_sha256"],
        "call": summary["fee_advantage_call"],
        "xgboost": decision,
        "forest": forest_decision,
        "pairwise": summary["test_pairwise_accuracy"],
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
