"""Leakage-safe features, chronological splits, and versioned training."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from config import MODEL_FEATURES, MODELS_DIR
from feature_engineering import generate_all_features
from leakage_safe import (
    FEATURE_AUDIT,
    SAFE_MODEL_FEATURES,
    arrival_features,
    chronological_split,
    legacy_features_are_not_safe,
    live_prediction_contract,
    snapshot_features,
)
from training_v2 import _grouped_ranking, _ndcg_at_k, _seconds_report
from model_registry import describe_models
from training_v2 import assert_output_is_not_legacy, legacy_artifact_hashes, run_corrected_training


def _history(rows: list[tuple[str, int, int, float, float]]) -> pd.DataFrame:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    records = []
    for txid, found_s, mined_s, fee, size in rows:
        records.append(
            {
                "txid": txid,
                "found_at": start + timedelta(seconds=found_s),
                "mined_at": start + timedelta(seconds=mined_s),
                "fee_rate": fee,
                "size": size,
                "weight": size * 4,
            }
        )
    return pd.DataFrame(records)


def test_legacy_pipeline_copies_confirmation_delay_into_age():
    frame = _history([("a", 0, 100, 10.0, 200.0), ("b", 5, 80, 20.0, 250.0), ("c", 9, 40, 5.0, 180.0)])
    featured = generate_all_features(frame)
    assert np.allclose(featured["tx_age_seconds"], featured["waittime"])
    assert "urgency_score" in featured.columns


def test_every_legacy_model_feature_is_audited():
    audited = {row["feature"] for row in FEATURE_AUDIT}
    assert set(MODEL_FEATURES) <= audited
    leaked = set(legacy_features_are_not_safe())
    assert {"tx_age_seconds", "urgency_score", "relative_age_percentile", "arrival_rank"} <= leaked
    assert "target" not in SAFE_MODEL_FEATURES


def test_own_confirmation_time_does_not_change_own_features():
    frame = _history(
        [
            ("a", 0, 50, 3.0, 200.0),
            ("b", 10, 40, 8.0, 220.0),
            ("c", 20, 90, 5.0, 180.0),
        ]
    )
    original = arrival_features(frame).set_index("txid")
    changed = frame.copy()
    changed.loc[changed["txid"] == "b", "mined_at"] = changed.loc[changed["txid"] == "b", "mined_at"] + pd.Timedelta(hours=2)
    updated = arrival_features(changed).set_index("txid")
    for column in SAFE_MODEL_FEATURES:
        assert updated.loc["b", column] == pytest.approx(original.loc["b", column])
    assert updated.loc["b", "target"] != pytest.approx(original.loc["b", "target"])


def test_a_future_transaction_does_not_change_earlier_features():
    frame = _history([("a", 0, 30, 4.0, 200.0), ("b", 10, 40, 6.0, 210.0)])
    before = arrival_features(frame).set_index("txid")
    extra = pd.concat(
        [frame, _history([("future", 100, 180, 500.0, 190.0)])],
        ignore_index=True,
    )
    after = arrival_features(extra).set_index("txid")
    for txid in ("a", "b"):
        for column in SAFE_MODEL_FEATURES:
            assert after.loc[txid, column] == pytest.approx(before.loc[txid, column])


def test_snapshot_matches_arrival_for_one_shared_timestamp():
    frame = _history(
        [
            ("a", 10, 100, 2.0, 200.0),
            ("b", 10, 100, 5.0, 250.0),
            ("c", 10, 120, 5.0, 180.0),
        ]
    )
    arrived = arrival_features(frame).sort_values("txid")
    snapped = snapshot_features(frame, reference_time=frame["found_at"].iloc[0]).sort_values("txid")
    for column in SAFE_MODEL_FEATURES:
        assert np.allclose(arrived[column].to_numpy(), snapped[column].to_numpy())


def test_unconfirmed_rows_are_not_assigned_a_zero_wait():
    frame = _history([("a", 0, 20, 3.0, 200.0)])
    missing = frame.copy()
    missing["mined_at"] = pd.NaT
    featured = arrival_features(pd.concat([frame, missing], ignore_index=True))
    assert list(featured["txid"]) == ["a"]
    assert featured["confirmation_delay_seconds"].iloc[0] == pytest.approx(20)


def test_chronological_split_does_not_share_a_timestamp():
    rows = [(f"t{i}", i * 10, i * 10 + 15, float(i + 1), 200.0) for i in range(12)]
    featured = arrival_features(_history(rows))
    train, validation, test, boundaries = chronological_split(featured)
    assert train["found_at"].max() < validation["found_at"].min()
    assert validation["found_at"].max() < test["found_at"].min()
    assert boundaries["train_rows"] == len(train)
    assert set(train["txid"]).isdisjoint(test["txid"])


def test_corrected_training_refuses_the_legacy_directory_and_keeps_hashes(tmp_path):
    with pytest.raises(RuntimeError):
        assert_output_is_not_legacy(MODELS_DIR)
    before = legacy_artifact_hashes()
    rows = [(f"t{i}", i * 5, i * 5 + 30, float((i * 3) % 11 + 1), 180.0 + i) for i in range(40)]
    source = tmp_path / "tiny.parquet"
    _history(rows).to_parquet(source)
    metadata = run_corrected_training(source, tmp_path / "v2", n_estimators=4, max_depth=2)
    assert metadata["legacy_artifacts_unchanged"] is True
    assert legacy_artifact_hashes() == before
    assert metadata["feature_list"] == SAFE_MODEL_FEATURES
    assert metadata["live_inference_ready"] is False
    assert metadata["regression"]["test"]["rows"] > 0
    assert not (MODELS_DIR / "v2" / "regressor.pkl").exists() or metadata["artifact_version"] == "v2"


def test_regression_metrics_use_seconds_and_the_same_rows():
    delays = np.array([1.0, 3.0, 8.0])
    predicted = np.array([1.0, 5.0, 8.0])
    y_log = np.log1p(delays)
    pred_log = np.log1p(predicted)
    baseline_log = float(np.median(y_log))
    report = _seconds_report(y_log, pred_log, baseline_log)
    assert report["rows"] == 3
    assert report["mae_seconds"] == pytest.approx(2.0 / 3.0)
    exact = _seconds_report(y_log, y_log, baseline_log)
    assert exact["mae_seconds"] == pytest.approx(0.0)
    assert exact["r2_log_target"] == pytest.approx(1.0)
    assert "log target" in report["baseline_definition"]


def test_ndcg_uses_shorter_delay_as_higher_relevance():
    relevance = np.array([3.0, 1.0, 2.0])
    scores = np.array([0.0, 5.0, 1.0])
    discounts = 1.0 / np.log2(np.array([2.0, 3.0, 4.0]))
    ranked_gains = np.array([1.0, 2.0, 3.0])
    ideal_gains = np.array([3.0, 2.0, 1.0])
    expected = float(np.sum(ranked_gains * discounts) / np.sum(ideal_gains * discounts))
    assert _ndcg_at_k(relevance, scores, k=10) == pytest.approx(expected)
    assert expected < 1.0


def test_ndcg_group_mean_is_not_secretly_weighted():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for index, score, delay in ((0, 1.0, 1.0), (1, 0.0, 9.0)):
        rows.append({"found_at": start, "confirmation_delay_seconds": delay, "fee_rate": score, "score": score})
    later = start + timedelta(seconds=600)
    for index in range(6):
        rows.append(
            {
                "found_at": later,
                "confirmation_delay_seconds": float(index + 1),
                "fee_rate": float(6 - index),
                "score": float(index),
            }
        )
    frame = pd.DataFrame(rows)
    ranking = _grouped_ranking(frame, frame["score"].to_numpy(dtype=float))
    assert ranking["groups_scored"] == 2
    assert ranking["ndcg_at_10"] != pytest.approx(ranking["ndcg_at_10_weighted_by_group_size"])
    assert "unweighted" in ranking["aggregation"]
    assert ranking["ranker_training_label"].startswith("-log1p")


def test_v2_metadata_matches_the_safe_schema_and_is_not_live_ready():
    meta_path = MODELS_DIR / "v2" / "model_metadata.json"
    if not meta_path.exists():
        pytest.skip("v2 metadata is not present")
    import json

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["feature_list"] == SAFE_MODEL_FEATURES
    assert metadata["prediction_timestamp"] == "found_at"
    assert metadata["live_inference_ready"] is False
    assert metadata["regression"]["test"]["rows"] == metadata["split"]["test_rows"]
    contract = live_prediction_contract()
    assert contract["live_inference_ready"] is False
    assert contract["trained_quantity"] == "confirmation_delay_from_first_observation"
    assert contract["seed_has_repeated_observations"] is False


def test_v2_schema_rejects_forbidden_missing_and_invalid_values():
    from feature_schema import FeatureSchemaError, V2_FEATURE_SCHEMA, require_model_inputs
    from models import apply_live_inference

    frame = pd.DataFrame([{name: 1.0 for name in V2_FEATURE_SCHEMA.names}])
    aligned = require_model_inputs(frame, V2_FEATURE_SCHEMA.names)
    assert list(aligned.columns) == V2_FEATURE_SCHEMA.names
    with pytest.raises(FeatureSchemaError):
        require_model_inputs(frame, ["tx_age_seconds", *V2_FEATURE_SCHEMA.names[1:]])
    broken = frame.drop(columns=["fee_rate"])
    with pytest.raises(FeatureSchemaError):
        require_model_inputs(broken, V2_FEATURE_SCHEMA.names)
    dirty = frame.copy()
    dirty["fee_rate"] = "not-a-number"
    with pytest.raises(FeatureSchemaError):
        require_model_inputs(dirty, V2_FEATURE_SCHEMA.names)
    empty = frame.copy()
    empty["size"] = np.nan
    with pytest.raises(FeatureSchemaError):
        require_model_inputs(empty, V2_FEATURE_SCHEMA.names)

    class _Boom:
        def predict(self, _frame):
            raise AssertionError("prediction should not run on an invalid v2 frame")

    with pytest.raises(FeatureSchemaError):
        apply_live_inference(dirty, _Boom(), _Boom(), V2_FEATURE_SCHEMA.names)


def test_outcome_log_does_not_treat_unknown_as_failure(tmp_path):
    from outcome_log import OutcomeLog, OutcomeLogError

    log = OutcomeLog(tmp_path / "observations.jsonl")
    observed = pd.DataFrame(
        [
            {
                "txid": "abc",
                "found_at": "2026-01-01T00:00:00+00:00",
                "fee_rate": 2.0,
                "size": 200.0,
                "weight": 800.0,
            }
        ]
    )
    assert log.record_observation("2026-01-01T00:01:00+00:00", observed) == 1
    assert log.read()[0]["label_status"] == "unknown"
    with pytest.raises(OutcomeLogError):
        log.record_outcome("abc", "2026-01-01T00:02:00+00:00", status="failed")
    with pytest.raises(OutcomeLogError):
        log.record_outcome("abc", "2026-01-01T00:02:00+00:00", status="censored")
    log.record_outcome("abc", "2026-01-01T00:02:00+00:00", status="censored", reason="dropped from the peer mempool")
    log.record_outcome(
        "abc",
        "2026-01-01T00:03:00+00:00",
        status="confirmed",
        confirmed_at="2026-01-01T00:03:30+00:00",
    )
    statuses = [row.get("status") or row.get("label_status") for row in log.read()]
    assert "failed" not in statuses
    assert "unknown" in statuses
    assert "confirmed" in statuses


def test_ranking_groups_must_cover_each_training_row_once():
    from training_v2 import assert_rank_groups

    assert_rank_groups([2, 3], 5)
    with pytest.raises(RuntimeError):
        assert_rank_groups([2, 3], 6)
    with pytest.raises(RuntimeError):
        assert_rank_groups([2, 0], 2)


def test_active_description_does_not_call_legacy_predictions_validated():
    described = describe_models()
    assert described["active_version"] == "legacy"
    assert described["predictions_are_validated"] is False
    assert "confirmation delay" in described["warning"]
