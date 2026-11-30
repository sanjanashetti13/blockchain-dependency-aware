"""The guidance model stays on the approved columns and predicts deterministically."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.ml_guidance.guidance import (
    FEATURE_COLUMNS,
    FeatureSchemaError,
    load_bundle,
    predict_guidance,
    train_guidance,
)
from exact_label_dataset import OUTPUT_DIR


def test_guidance_training_is_deterministic_and_stays_outside_production_models(tmp_path):
    first = train_guidance(tmp_path / "run-a")
    second = train_guidance(tmp_path / "run-b")
    comparable_first = {key: value for key, value in first.items() if key != "artifact_sha256"}
    comparable_second = {key: value for key, value in second.items() if key != "artifact_sha256"}
    assert comparable_first == comparable_second
    assert first["artifact_sha256"]["model.joblib"] == second["artifact_sha256"]["model.joblib"]
    saved = json.loads((tmp_path / "run-a" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["feature_columns"] == list(FEATURE_COLUMNS)
    assert saved["target"] == "in_every_optimum"
    assert saved["split_instance_ids"]["train"]
    assert set(saved["split_instance_ids"]["train"]).isdisjoint(saved["split_instance_ids"]["test"])
    bundle = load_bundle(tmp_path / "run-a" / "model.joblib")
    rows = pd.DataFrame([
        record
        for record in (
            json.loads(line) for line in (OUTPUT_DIR / "rows.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if record["split"] == "test"
    ])
    assert len(rows) == 12
    reordered = rows[list(reversed(rows.columns))]
    with_extra = rows.copy()
    with_extra["mined_at"] = "2099-01-01T00:00:00+00:00"
    with_extra["optimal_fee_satoshis"] = 999
    assert predict_guidance(bundle, rows).to_dict("list") == predict_guidance(bundle, reordered).to_dict("list")
    assert predict_guidance(bundle, rows).to_dict("list") == predict_guidance(bundle, with_extra).to_dict("list")
    with pytest.raises(RuntimeError):
        train_guidance(Path("saved_models") / "guidance-should-not-exist")


def test_prediction_rejects_a_missing_approved_feature(tmp_path):
    train_guidance(tmp_path)
    bundle = load_bundle(tmp_path / "model.joblib")
    frame = pd.DataFrame([{column: 1.0 for column in FEATURE_COLUMNS}])
    scored = predict_guidance(bundle, frame)
    assert list(scored["in_every_optimum_prediction"]) in ([0], [1])
    broken = frame.drop(columns=["fee_rate"])
    with pytest.raises(FeatureSchemaError):
        predict_guidance(bundle, broken)
