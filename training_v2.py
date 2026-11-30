"""Train leakage-safe models into saved_models/v2 without touching legacy artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from config import CORRECTED_MODEL_DIR, GROUP_TIME_WINDOW_SECONDS, MODELS_DIR, RANDOM_STATE
from leakage_safe import SAFE_MODEL_FEATURES, TARGET_DEFINITION, arrival_features, chronological_split, epoch_window_ids
from models import train_ranker, train_regressor
from scoring import HybridScoreCalibrator

RAW_COLUMNS = ["txid", "found_at", "mined_at", "fee_rate", "size", "weight"]
LEGACY_FILES = ("regressor.pkl", "ranker.pkl", "hybrid_calibrator.pkl", "model_metadata.json")


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def legacy_artifact_hashes() -> dict[str, str | None]:
    return {name: _sha256(MODELS_DIR / name) for name in LEGACY_FILES}


def assert_output_is_not_legacy(output_dir: Path) -> Path:
    output = Path(output_dir).resolve()
    if output == MODELS_DIR.resolve():
        raise RuntimeError("Refusing to write corrected models over saved_models/.")
    return output


def assert_rank_groups(groups: list[int], row_count: int) -> None:
    """Ranking groups must be positive and cover every training row once."""
    if any(size <= 0 for size in groups):
        raise RuntimeError(f"Ranking groups must be positive. Received {groups[:8]}.")
    if sum(groups) != row_count:
        raise RuntimeError(
            f"Ranking groups cover {sum(groups)} rows, but the training frame has {row_count}."
        )


def _contiguous_groups(found_at: pd.Series, window_seconds: int) -> list[int]:
    buckets = epoch_window_ids(found_at, window_seconds)
    buckets = np.nan_to_num(buckets, nan=-1).astype(np.int64)
    if len(buckets) == 0:
        return []
    changes = np.flatnonzero(np.diff(buckets)) + 1
    edges = np.concatenate(([0], changes, [len(buckets)]))
    return np.diff(edges).astype(int).tolist()


def _seconds_report(y_true_log: np.ndarray, y_pred_log: np.ndarray, baseline_log: float) -> dict:
    true_seconds = np.expm1(y_true_log)
    pred_seconds = np.expm1(y_pred_log)
    base_seconds = np.expm1(baseline_log)
    error = true_seconds - pred_seconds
    base_error = true_seconds - base_seconds
    return {
        "rows": int(len(y_true_log)),
        "mae_seconds": float(np.mean(np.abs(error))),
        "rmse_seconds": float(np.sqrt(np.mean(error**2))),
        "median_abs_seconds": float(np.median(np.abs(error))),
        "r2_log_target": float(r2_score(y_true_log, y_pred_log)),
        "baseline_train_median_mae_seconds": float(np.mean(np.abs(base_error))),
        "baseline_definition": (
            "Predict expm1 of the training-set median log1p(confirmation delay) for every row "
            "in this evaluation partition. MAE, RMSE, and median absolute error are in seconds. "
            "R² is on the log target."
        ),
    }


def _ndcg_at_k(relevance: np.ndarray, scores: np.ndarray, k: int = 10) -> float:
    if len(relevance) == 0:
        return 0.0
    order = np.argsort(-scores)[:k]
    gains = relevance[order]
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum(gains * discounts))
    ideal = np.sort(relevance)[::-1][:k]
    idcg = float(np.sum(ideal * discounts[: len(ideal)]))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def _grouped_ranking(frame: pd.DataFrame, scores: np.ndarray, k: int = 10) -> dict:
    groups = _contiguous_groups(frame["found_at"], GROUP_TIME_WINDOW_SECONDS)
    relevance = 1.0 / (1.0 + frame["confirmation_delay_seconds"].to_numpy(dtype=float))
    fees = frame["fee_rate"].to_numpy(dtype=float)
    cursor = 0
    model_scores = []
    fee_scores = []
    group_sizes = []
    for size in groups:
        if size < 2:
            cursor += size
            continue
        sl = slice(cursor, cursor + size)
        model_scores.append(_ndcg_at_k(relevance[sl], scores[sl], k=k))
        fee_scores.append(_ndcg_at_k(relevance[sl], fees[sl], k=k))
        group_sizes.append(size)
        cursor += size
    return {
        "ndcg_at_10": None if not model_scores else float(np.mean(model_scores)),
        "ndcg_at_10_weighted_by_group_size": None if not model_scores else float(np.average(model_scores, weights=group_sizes)),
        "fee_rate_baseline_ndcg_at_10": None if not fee_scores else float(np.mean(fee_scores)),
        "fee_rate_baseline_ndcg_at_10_weighted_by_group_size": None if not fee_scores else float(np.average(fee_scores, weights=group_sizes)),
        "groups_scored": int(len(model_scores)),
        "aggregation": (
            "ndcg_at_10 is the unweighted mean of 300-second groups with at least two rows. "
            "ndcg_at_10_weighted_by_group_size weights each group by its row count."
        ),
        "relevance": "1 / (1 + confirmation_delay_seconds). Higher means a shorter observed delay.",
        "ranker_training_label": "-log1p(confirmation delay). Higher means a shorter delay. This is not the NDCG gain.",
    }


def run_corrected_training(
    dataset_path: Path | str,
    output_dir: Path | str = CORRECTED_MODEL_DIR,
    *,
    n_estimators: int = 60,
    max_depth: int = 4,
) -> dict:
    """Train on raw found_at, mined_at, fee, size, and weight columns only."""
    output = assert_output_is_not_legacy(Path(output_dir))
    before = legacy_artifact_hashes()
    source = Path(dataset_path)
    if not source.exists():
        raise FileNotFoundError(
            f"Corrected training data was not found at {source}. "
            "The original 11,109,873-row parquet is not in this repository."
        )

    raw = pd.read_parquet(source, columns=RAW_COLUMNS)
    featured = arrival_features(raw)
    featured = featured.dropna(subset=SAFE_MODEL_FEATURES + ["target"]).reset_index(drop=True)
    train, validation, test, boundaries = chronological_split(featured)
    train = train.sort_values("found_at", kind="mergesort").reset_index(drop=True)
    validation = validation.sort_values("found_at", kind="mergesort").reset_index(drop=True)
    test = test.sort_values("found_at", kind="mergesort").reset_index(drop=True)

    from feature_schema import V2_FEATURE_SCHEMA, require_model_inputs

    for part in (train, validation, test):
        require_model_inputs(part, list(SAFE_MODEL_FEATURES), V2_FEATURE_SCHEMA)
    regressor = train_regressor(
        train[SAFE_MODEL_FEATURES],
        train["target"],
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
    )
    rank_groups = _contiguous_groups(train["found_at"], GROUP_TIME_WINDOW_SECONDS)
    assert_rank_groups(rank_groups, len(train))
    ranker = train_ranker(
        train[SAFE_MODEL_FEATURES],
        -train["target"].to_numpy(),
        group=rank_groups,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.1,
    )
    calibrator = HybridScoreCalibrator.fit(
        train,
        ranker=ranker,
        regressor=regressor,
        features=SAFE_MODEL_FEATURES,
    )

    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(regressor, output / "regressor.pkl")
    joblib.dump(ranker, output / "ranker.pkl")
    calibrator.save(output / "hybrid_calibrator.pkl")

    baseline = float(train["target"].median())
    reports = {}
    ranking = {}
    for name, part in (("validation", validation), ("test", test)):
        pred = regressor.predict(part[SAFE_MODEL_FEATURES])
        reports[name] = _seconds_report(part["target"].to_numpy(dtype=float), pred, baseline)
        rank_scores = ranker.predict(part[SAFE_MODEL_FEATURES])
        ranking[name] = _grouped_ranking(part, rank_scores)

    metadata = {
        "artifact_version": "v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(source.resolve()),
        "dataset_rows_loaded": int(len(raw)),
        "rows_after_point_in_time_features": int(len(featured)),
        "target_definition": TARGET_DEFINITION,
        "prediction_timestamp": "found_at",
        "feature_list": list(SAFE_MODEL_FEATURES),
        "excluded_legacy_features": [
            "arrival_rank",
            "mempool_density",
            "tx_age_seconds",
            "urgency_score",
            "relative_age_percentile",
        ],
        "right_censoring": (
            "Rows without a mined_at after found_at are dropped. This seed extract contains "
            "only observed confirmations, so unconfirmed and evicted transactions are not in the label."
        ),
        "split": boundaries,
        "hyperparameters": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": 0.1,
            "random_state": RANDOM_STATE,
            "selected_on_test": False,
            "validation_used_for_selection": False,
        },
        "regression": reports,
        "ranking": ranking,
        "live_inference_ready": False,
        "live_inference_reason": (
            "Held-out metrics are for this seed extract only. The original full training parquet "
            "is absent. Live snapshots are scored after arrival, while these labels are delay from "
            "first observation. This version stays out of the default live path."
        ),
    }
    (output / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    after = legacy_artifact_hashes()
    if after != before:
        raise RuntimeError("Corrected training changed a legacy artifact. This is not allowed.")
    metadata["legacy_artifacts_unchanged"] = True
    return metadata


if __name__ == "__main__":
    from config import DATASETS_DIR

    result = run_corrected_training(DATASETS_DIR / "seed_mempool_1m.parquet")
    print(json.dumps({key: result[key] for key in ("artifact_version", "split", "regression", "ranking", "live_inference_ready")}, indent=2))
