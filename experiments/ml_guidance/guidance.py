"""Train a small classifier for the exact-label target in_every_optimum.

The saved rows already contain the eight approved features. This module
selects those columns, scales them with a scaler fit on the training split,
and writes artifacts outside saved_models. It does not call the DCK solver
and it does not treat a prediction as an optimal block.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from exact_label_dataset import FEATURE_COLUMNS, LABEL_COLUMN, OUTPUT_DIR

RANDOM_SEED = 11
C_GRID = (0.1, 1.0, 10.0)
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_ROW_FIELDS = {
    "mined_at",
    "target",
    "waittime",
    "exactness",
    "optimal",
    "solver_txids",
    "optimal_fee_satoshis",
    "transactions_in_every_optimum",
    "transactions_in_some_optimum",
}
ALLOWED_ROW_FIELDS = set(FEATURE_COLUMNS) | {LABEL_COLUMN, "instance_id", "txid", "split"}


class DatasetAuditError(ValueError):
    """The saved label file does not match the Task 11 contract."""


class FeatureSchemaError(ValueError):
    """Inference columns do not match the columns used in training."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    return value


def assert_output_is_separate(output_dir: Path) -> Path:
    output = Path(output_dir).resolve()
    models = (REPO_ROOT / "saved_models").resolve()
    if output == models or models in output.parents:
        raise RuntimeError("Refusing to write guidance artifacts into saved_models.")
    return output


def load_verified_rows(dataset_dir: Path = OUTPUT_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    dataset_dir = Path(dataset_dir)
    raw = (dataset_dir / "rows.jsonl").read_bytes()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != manifest.get("rows_sha256"):
        raise DatasetAuditError("rows.jsonl does not match the manifest hash.")
    if manifest.get("target") != LABEL_COLUMN:
        raise DatasetAuditError("The manifest target is not in_every_optimum.")
    if list(manifest.get("feature_columns") or []) != list(FEATURE_COLUMNS):
        raise DatasetAuditError("The manifest feature list does not match the approved columns.")
    frame = pd.DataFrame([json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()])
    _audit(frame, manifest)
    frame = frame.sort_values(["instance_id", "txid"], kind="mergesort").reset_index(drop=True)
    return frame, manifest


def _audit(frame: pd.DataFrame, manifest: dict[str, Any]) -> None:
    if len(frame) != 90 or manifest.get("row_count") != 90:
        raise DatasetAuditError("The label file does not contain 90 rows.")
    if manifest.get("accepted_instances") != 16 or manifest.get("excluded_instances") != 4:
        raise DatasetAuditError("Accepted or excluded instance counts do not match Task 11.")
    extra = set(frame.columns) - ALLOWED_ROW_FIELDS
    leaked = extra & FORBIDDEN_ROW_FIELDS
    if leaked or extra:
        raise DatasetAuditError(f"Saved rows contain fields that are not features or row keys: {sorted(extra)}.")
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing or LABEL_COLUMN not in frame.columns:
        raise DatasetAuditError(f"Saved rows are missing required columns: {missing or [LABEL_COLUMN]}.")
    excluded = {item["instance_id"] for item in manifest.get("excluded") or []}
    if excluded & set(frame["instance_id"]):
        raise DatasetAuditError("An excluded control appears in the saved rows.")
    accepted = {item["instance_id"]: item["split"] for item in manifest.get("accepted") or []}
    if set(frame["instance_id"]) != set(accepted):
        raise DatasetAuditError("Saved rows do not cover exactly the accepted instances.")
    split_ids = {"train": set(), "validation": set(), "test": set()}
    for instance_id, split in frame.groupby("instance_id")["split"].agg(lambda values: set(values)).items():
        if split != {accepted[instance_id]}:
            raise DatasetAuditError(f"{instance_id} does not stay in its manifest split.")
        split_ids[accepted[instance_id]].add(instance_id)
        txids = frame.loc[frame["instance_id"] == instance_id, "txid"]
        if txids.duplicated().any():
            raise DatasetAuditError(f"{instance_id} has a duplicate transaction id.")
    if [len(split_ids[name]) for name in ("train", "validation", "test")] != [11, 2, 3]:
        raise DatasetAuditError("Instance split sizes are not 11, 2, and 3.")
    if split_ids["train"] & split_ids["validation"] or split_ids["train"] & split_ids["test"] or split_ids["validation"] & split_ids["test"]:
        raise DatasetAuditError("An instance appears in more than one split.")
    labels = set(frame[LABEL_COLUMN].unique())
    if not labels <= {0, 1}:
        raise DatasetAuditError("The target contains values other than 0 and 1.")


def class_distribution(frame: pd.DataFrame) -> dict[str, Any]:
    report = {}
    for split, group in frame.groupby("split", sort=False):
        counts = group[LABEL_COLUMN].value_counts().to_dict()
        by_instance = group.groupby("instance_id")[LABEL_COLUMN].agg(lambda values: set(int(v) for v in values))
        report[str(split)] = {
            "rows": int(len(group)),
            "instances": int(group["instance_id"].nunique()),
            "label_counts": {str(int(label)): int(counts.get(label, 0)) for label in (0, 1)},
            "instances_containing_0": int(sum(0 in labels for labels in by_instance)),
            "instances_containing_1": int(sum(1 in labels for labels in by_instance)),
            "instances_with_only_0": sorted(instance for instance, labels in by_instance.items() if labels == {0}),
            "instances_with_only_1": sorted(instance for instance, labels in by_instance.items() if labels == {1}),
        }
    return report


def _matrix(frame: pd.DataFrame, columns: tuple[str, ...] = FEATURE_COLUMNS) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise FeatureSchemaError(f"Missing features: {missing}.")
    matrix = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    if matrix.isna().any().any():
        raise FeatureSchemaError("Approved features contain missing or non-numeric values.")
    return matrix.astype(float)


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": {"labels": [0, 1], "rows_are_true": matrix},
        "support": {"0": int(np.sum(y_true == 0)), "1": int(np.sum(y_true == 1))},
    }


def _fit_majority(y_train: np.ndarray) -> int:
    positives = int(np.sum(y_train == 1))
    negatives = int(np.sum(y_train == 0))
    if positives == negatives:
        return 0
    return 1 if positives > negatives else 0


def _fit_fee_rank_rule(train: pd.DataFrame) -> dict[str, Any]:
    y_true = train[LABEL_COLUMN].to_numpy(dtype=int)
    ranks = train["fee_rank"].to_numpy(dtype=float)
    best: Optional[tuple[tuple[float, int, float], float]] = None
    for threshold in sorted(set(float(rank) for rank in ranks)):
        predicted = (ranks <= threshold).astype(int)
        balanced = float(balanced_accuracy_score(y_true, predicted))
        key = (balanced, -int(predicted.sum()), -threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    assert best is not None
    return {
        "rule": "predict 1 when fee_rank <= threshold",
        "threshold": best[1],
        "train_balanced_accuracy": best[0][0],
    }


def _predict_rule(frame: pd.DataFrame, threshold: float) -> np.ndarray:
    return (frame["fee_rank"].to_numpy(dtype=float) <= threshold).astype(int)


def _candidate(class_weight: Optional[str], C: float) -> Pipeline:
    classifier = LogisticRegression(
        C=C,
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_SEED,
    )
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", classifier),
    ])


def _selection_key(metrics: dict[str, Any], class_weight: Optional[str], C: float) -> tuple[float, float, int, float]:
    return (
        float(metrics["balanced_accuracy"]),
        float(metrics["f1"]),
        1 if class_weight == "balanced" else 0,
        -float(C),
    )


def _instance_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Score one instance, including an instance whose rows all have the same label."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    true_negative, false_positive = (int(matrix[0, 0]), int(matrix[0, 1]))
    false_negative, true_positive = (int(matrix[1, 0]), int(matrix[1, 1]))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    recalls = []
    if true_negative + false_positive:
        recalls.append(true_negative / (true_negative + false_positive))
    if true_positive + false_negative:
        recalls.append(recall)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(sum(recalls) / len(recalls)) if recalls else 0.0,
        "confusion_matrix": {"labels": [0, 1], "rows_are_true": matrix.tolist()},
        "support": {"0": int(np.sum(y_true == 0)), "1": int(np.sum(y_true == 1))},
    }


def _per_instance(frame: pd.DataFrame, predicted: np.ndarray, probability: Optional[np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    work = frame.reset_index(drop=True)
    for instance_id, group in work.groupby("instance_id", sort=True):
        positions = group.index.to_numpy()
        truth = group[LABEL_COLUMN].to_numpy(dtype=int)
        guess = predicted[positions]
        true_positive = sorted(group.loc[truth == 1, "txid"].astype(str))
        predicted_positive = sorted(group.loc[guess == 1, "txid"].astype(str))
        item = {
            "instance_id": str(instance_id),
            "split": str(group["split"].iloc[0]),
            "rows": int(len(group)),
            **_instance_scores(truth, guess),
            "true_positive_txids": true_positive,
            "predicted_positive_txids": predicted_positive,
        }
        if probability is not None:
            item["mean_positive_class_probability"] = float(np.mean(probability[positions]))
        rows.append(item)
    return rows


def _ordering(frame: pd.DataFrame, probability: np.ndarray) -> list[dict[str, Any]]:
    """Rank held-out rows without calling the solver."""
    work = frame.reset_index(drop=True)
    report = []
    for instance_id, group in work.groupby("instance_id", sort=True):
        positions = group.index.to_numpy()
        truth = set(group.loc[group[LABEL_COLUMN].to_numpy(dtype=int) == 1, "txid"].astype(str))
        model_order = _order(group, probability[positions], "probability")
        fee_order = _order(group, group["fee_rate"].to_numpy(dtype=float), "fee_rate")
        report.append({
            "instance_id": str(instance_id),
            "positives": len(truth),
            "model_mean_positive_rank": _mean_rank(model_order, truth),
            "fee_rate_mean_positive_rank": _mean_rank(fee_order, truth),
            "model_positives_in_top_m": _top_hits(model_order, truth),
            "fee_rate_positives_in_top_m": _top_hits(fee_order, truth),
        })
    return report


def _order(group: pd.DataFrame, scores: np.ndarray, kind: str) -> list[str]:
    ranked = sorted(
        zip(group["txid"].astype(str), scores),
        key=lambda item: (-float(item[1]), item[0]),
    )
    del kind
    return [txid for txid, _score in ranked]


def _mean_rank(order: list[str], positives: set[str]) -> Optional[float]:
    if not positives:
        return None
    places = {txid: place for place, txid in enumerate(order, start=1)}
    return float(sum(places[txid] for txid in positives) / len(positives))


def _top_hits(order: list[str], positives: set[str]) -> Optional[int]:
    if not positives:
        return None
    return int(sum(txid in positives for txid in order[: len(positives)]))


def _capacity_screen(frame: pd.DataFrame, predicted: np.ndarray, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    capacity = {item["instance_id"]: int(item["capacity_vb"]) for item in manifest["accepted"]}
    work = frame.reset_index(drop=True)
    report = []
    for instance_id, group in work.groupby("instance_id", sort=True):
        guess = predicted[group.index.to_numpy()] == 1
        size_sum = int(group.loc[guess, "size"].sum()) if guess.any() else 0
        limit = capacity[str(instance_id)]
        report.append({
            "instance_id": str(instance_id),
            "predicted_transactions": int(guess.sum()),
            "predicted_size": size_sum,
            "capacity_vb": limit,
            "within_recorded_capacity": size_sum <= limit,
            "note": "Size versus recorded capacity is not a dependency or conflict check.",
        })
    return report


def train_guidance(output_dir: Path = ARTIFACT_DIR, dataset_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    output_dir = assert_output_is_separate(Path(output_dir))
    frame, manifest = load_verified_rows(dataset_dir)
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "validation"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    y_train = train[LABEL_COLUMN].to_numpy(dtype=int)
    majority = _fit_majority(y_train)
    rule = _fit_fee_rank_rule(train)
    candidates = []
    chosen_pipeline = None
    chosen_key = None
    chosen_spec: Optional[dict[str, Any]] = None
    for class_weight in (None, "balanced"):
        for C in C_GRID:
            pipeline = _candidate(class_weight, C)
            pipeline.fit(_matrix(train), y_train)
            validation_metrics = _scores(
                validation[LABEL_COLUMN].to_numpy(dtype=int),
                pipeline.predict(_matrix(validation)),
            )
            spec = {
                "C": C,
                "class_weight": class_weight or "none",
                "validation": validation_metrics,
            }
            candidates.append(spec)
            key = _selection_key(validation_metrics, class_weight, C)
            if chosen_key is None or key > chosen_key:
                chosen_key = key
                chosen_pipeline = pipeline
                chosen_spec = spec
    assert chosen_pipeline is not None and chosen_spec is not None
    bundle = {
        "pipeline": chosen_pipeline,
        "feature_columns": list(FEATURE_COLUMNS),
        "target": LABEL_COLUMN,
        "seed": RANDOM_SEED,
        "C": chosen_spec["C"],
        "class_weight": None if chosen_spec["class_weight"] == "none" else chosen_spec["class_weight"],
        "preprocess": "select the eight approved columns in manifest order, then StandardScaler fit on the training split",
        "decision_threshold": 0.5,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    joblib.dump(bundle, model_path)
    report = _report(
        frame,
        manifest,
        train,
        validation,
        test,
        majority,
        rule,
        candidates,
        chosen_spec,
        chosen_pipeline,
        _sha256(model_path),
    )
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(_json_ready(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hashes = {"metrics.json": _sha256(metrics_path), "model.joblib": report["artifact_sha256"]["model.joblib"]}
    (output_dir / "hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report["artifact_sha256"] = hashes
    return report


def _report(
    frame: pd.DataFrame,
    manifest: dict[str, Any],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    majority: int,
    rule: dict[str, Any],
    candidates: list[dict[str, Any]],
    chosen_spec: dict[str, Any],
    pipeline: Pipeline,
    model_hash: str,
) -> dict[str, Any]:
    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }
    baseline_predictions = {}
    model_predictions = {}
    model_probability = {}
    for name, group in splits.items():
        baseline_predictions[name] = {
            "majority": np.full(len(group), majority, dtype=int),
            "fee_rank_rule": _predict_rule(group, float(rule["threshold"])),
        }
        matrix = _matrix(group)
        model_predictions[name] = pipeline.predict(matrix).astype(int)
        model_probability[name] = pipeline.predict_proba(matrix)[:, 1]
    positive_rate = float(np.mean(train[LABEL_COLUMN].to_numpy(dtype=int) == 1))
    constant_on_train = [
        column for column in FEATURE_COLUMNS
        if float(train[column].nunique(dropna=False)) == 1.0
    ]
    redundant = []
    if np.allclose(train["weight"].to_numpy(dtype=float), 4.0 * train["size"].to_numpy(dtype=float)):
        redundant.append("weight equals 4 * size on the training rows")
    if np.allclose(
        train["fee_per_weight"].to_numpy(dtype=float),
        train["fee_rate"].to_numpy(dtype=float) / train["weight"].to_numpy(dtype=float),
    ):
        redundant.append("fee_per_weight equals fee_rate / weight on the training rows")
    if np.allclose(
        train["higher_fee_competitor_count"].to_numpy(dtype=float),
        train["fee_rank"].to_numpy(dtype=float) - 1.0,
    ):
        redundant.append("higher_fee_competitor_count equals fee_rank - 1 on the training rows")
    classifier = pipeline.named_steps["classifier"]
    return {
        "dataset_version": manifest["dataset_version"],
        "rows_sha256": manifest["rows_sha256"],
        "target": LABEL_COLUMN,
        "feature_columns": list(FEATURE_COLUMNS),
        "not_used": sorted(FORBIDDEN_ROW_FIELDS),
        "seed": RANDOM_SEED,
        "split_instance_ids": {
            name: sorted(group["instance_id"].unique())
            for name, group in splits.items()
        },
        "audit": class_distribution(frame),
        "train_positive_rate": positive_rate,
        "constant_training_features": constant_on_train,
        "redundant_training_relations": redundant,
        "class_weight_decision": (
            "Training has more label 1 than label 0. "
            "Validation balanced accuracy chooses between no class weight and class_weight='balanced'. "
            "A tie keeps the balanced weight, which up-weights the scarcer negative class."
        ),
        "majority_class": majority,
        "fee_rank_rule": rule,
        "validation_candidates": candidates,
        "chosen_model": {
            "estimator": "StandardScaler + LogisticRegression(solver='lbfgs')",
            "C": chosen_spec["C"],
            "class_weight": chosen_spec["class_weight"],
            "decision_threshold": 0.5,
            "coefficients_in_scaled_feature_order": [float(value) for value in classifier.coef_[0]],
            "intercept": float(classifier.intercept_[0]),
        },
        "metrics": {
            name: {
                "majority": _scores(group[LABEL_COLUMN].to_numpy(dtype=int), baseline_predictions[name]["majority"]),
                "fee_rank_rule": _scores(group[LABEL_COLUMN].to_numpy(dtype=int), baseline_predictions[name]["fee_rank_rule"]),
                "logistic": _scores(group[LABEL_COLUMN].to_numpy(dtype=int), model_predictions[name]),
            }
            for name, group in splits.items()
        },
        "per_instance": {
            name: _per_instance(group, model_predictions[name], model_probability[name])
            for name, group in splits.items()
        },
        "test_ordering": _ordering(test, model_probability["test"]),
        "test_predicted_set_capacity_screen": _capacity_screen(test, model_predictions["test"], manifest),
        "calibration": {
            "evaluated": False,
            "reason": "The test split has 12 rows and 3 instances. A reliability curve would not be meaningful.",
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "joblib": joblib.__version__,
        },
        "artifact_sha256": {"model.joblib": model_hash},
        "prediction_scope": (
            "A positive prediction is not an exact inclusion decision. "
            "A low score must not delete a transaction from an exact search. "
            "The score does not replace the fee objective and does not make an unsupported solve exact."
        ),
    }


def load_bundle(model_path: Path) -> dict[str, Any]:
    bundle = joblib.load(model_path)
    if list(bundle.get("feature_columns") or []) != list(FEATURE_COLUMNS):
        raise FeatureSchemaError("The saved bundle does not list the eight approved features.")
    if bundle.get("target") != LABEL_COLUMN:
        raise FeatureSchemaError("The saved bundle target is not in_every_optimum.")
    return bundle


def predict_guidance(bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Score rows with the trained column order and the training scaler."""
    columns = tuple(bundle["feature_columns"])
    if columns != FEATURE_COLUMNS:
        raise FeatureSchemaError("Prediction refused because the bundle feature list changed.")
    matrix = _matrix(frame, columns)
    probability = bundle["pipeline"].predict_proba(matrix)[:, 1]
    predicted = bundle["pipeline"].predict(matrix).astype(int)
    result = pd.DataFrame({
        "in_every_optimum_probability": probability,
        "in_every_optimum_prediction": predicted,
    })
    if "txid" in frame.columns:
        result.insert(0, "txid", frame["txid"].astype(str).to_numpy())
    if "instance_id" in frame.columns:
        result.insert(0, "instance_id", frame["instance_id"].astype(str).to_numpy())
    return result


def main() -> None:
    report = train_guidance()
    print(json.dumps({
        "chosen": report["chosen_model"],
        "test": report["metrics"]["test"],
        "ordering": report["test_ordering"],
        "sha256": report["artifact_sha256"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
