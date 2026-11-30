"""Choose one consistent model version. Legacy artifacts stay the default."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from config import ACTIVE_MODEL_VERSION, CORRECTED_MODEL_DIR, MODEL_FEATURES, MODELS_DIR
from feature_schema import V2_FEATURE_SCHEMA, assert_feature_list
from leakage_safe import SAFE_MODEL_FEATURES, live_prediction_contract
from live_pipeline import load_inference_models
from scoring import HybridScoreCalibrator


def describe_models() -> dict:
    version = ACTIVE_MODEL_VERSION
    v2_meta_path = CORRECTED_MODEL_DIR / "model_metadata.json"
    v2_meta = None
    if v2_meta_path.exists():
        v2_meta = json.loads(v2_meta_path.read_text(encoding="utf-8"))
    if version == "legacy":
        status = "legacy_leakage_confirmed"
        warning = (
            "The active models are the legacy artifacts. Their training features include "
            "confirmation delay. Rank and predicted wait on the dashboard are legacy outputs, "
            "not validated estimates of confirmation time."
        )
        features = list(MODEL_FEATURES)
        validated = False
    elif version == "v2":
        status = "held_out_on_seed_extract_not_a_live_claim"
        warning = (
            "v2 was trained without confirmation-delay inputs on the local seed extract. "
            "That is not a claim that it predicts live confirmation time."
        )
        features = list(SAFE_MODEL_FEATURES)
        validated = False
        try:
            assert_feature_list(features, V2_FEATURE_SCHEMA)
        except Exception as exc:
            status = "schema_rejected"
            warning = str(exc)
            validated = False
    else:
        status = "unknown_version"
        warning = f"Unknown model version {version}."
        features = []
        validated = False
    summary = None
    if v2_meta is not None:
        summary = {
            "created_at_utc": v2_meta.get("created_at_utc"),
            "dataset_path": v2_meta.get("dataset_path"),
            "rows_after_point_in_time_features": v2_meta.get("rows_after_point_in_time_features"),
            "split": v2_meta.get("split"),
            "test_regression": (v2_meta.get("regression") or {}).get("test"),
            "test_ranking": (v2_meta.get("ranking") or {}).get("test"),
            "live_inference_ready": v2_meta.get("live_inference_ready"),
            "live_inference_reason": v2_meta.get("live_inference_reason"),
        }
    return {
        "active_version": version,
        "predictions_are_validated": validated,
        "evaluation_status": status,
        "warning": warning,
        "feature_schema": features,
        "model_role": (
            "legacy_unvalidated"
            if version == "legacy"
            else "research_only_not_live"
            if version == "v2"
            else "unknown"
        ),
        "feature_schema_version": None if version == "legacy" else V2_FEATURE_SCHEMA.version,
        "live_horizon_model": None,
        "horizon_task_status": live_prediction_contract()["reason"],
        "v2_available": v2_meta is not None,
        "v2": summary,
    }


def load_active_models() -> tuple[object, object, HybridScoreCalibrator | None, list[str]]:
    version = ACTIVE_MODEL_VERSION
    if version == "legacy":
        regressor, ranker = load_inference_models()
        return regressor, ranker, HybridScoreCalibrator.load_or_none(), list(MODEL_FEATURES)
    if version != "v2":
        raise RuntimeError(f"Unknown model version '{version}'. Refusing to substitute another artifact.")
    meta_path = CORRECTED_MODEL_DIR / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"v2 metadata is missing at {meta_path}. Legacy models were not substituted."
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    try:
        assert_feature_list(list(metadata.get("feature_list") or []), V2_FEATURE_SCHEMA)
    except Exception as exc:
        raise RuntimeError(f"v2 artifact schema was rejected: {exc}") from exc
    regressor_path = CORRECTED_MODEL_DIR / "regressor.pkl"
    ranker_path = CORRECTED_MODEL_DIR / "ranker.pkl"
    calibrator_path = CORRECTED_MODEL_DIR / "hybrid_calibrator.pkl"
    for path in (regressor_path, ranker_path, calibrator_path):
        if not path.exists():
            raise FileNotFoundError(f"v2 artifact is missing: {path}. Legacy models were not substituted.")
    if regressor_path.resolve().parent == MODELS_DIR.resolve():
        raise RuntimeError("v2 loader resolved to the legacy model directory.")
    return (
        joblib.load(regressor_path),
        joblib.load(ranker_path),
        HybridScoreCalibrator.load(calibrator_path),
        list(SAFE_MODEL_FEATURES),
    )


def corrected_metadata_path() -> Path:
    return CORRECTED_MODEL_DIR / "model_metadata.json"
