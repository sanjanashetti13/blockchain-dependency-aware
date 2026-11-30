"""XGBoost move ranking orders candidates and does not credit an invalid fee."""

from experiments.ml_local_search.xgb_rank import (
    BUDGET_EVALUATED,
    MOVE_FEATURE_COLUMNS as RANK_COLUMNS,
    PRACTICAL_RELATIVE_BAR,
    assigned_splits,
    candidate_throughput,
    feature_frame,
    paired_summary,
    training_target,
)
from fee_local_search import MOVE_FEATURE_COLUMNS, _order_proposals, select_fee_improving_local_search
from ml_ranked_block import ml_ranked_payload
import pandas as pd


def test_feature_schema_matches_the_search_columns():
    assert list(RANK_COLUMNS) == list(MOVE_FEATURE_COLUMNS)
    row = {column: float(index) for index, column in enumerate(MOVE_FEATURE_COLUMNS)}
    frame = feature_frame([row])
    assert list(frame.columns) == list(MOVE_FEATURE_COLUMNS)
    assert str(frame.dtypes.iloc[0]) == "float64"


def test_invalid_proposals_keep_a_zero_training_target_and_a_null_delta():
    move = {"valid": False, "validated_fee_delta": None, "beneficial": False}
    assert training_target(move) == 0.0
    assert move["validated_fee_delta"] is None
    improving = {"valid": True, "validated_fee_delta": 4.0, "beneficial": True}
    assert training_target(improving) == 4.0


def test_splits_are_grouped_by_seed():
    splits = assigned_splits()
    assert set(splits.values()) == {"train", "validation", "test"}
    assert len(set(splits)) == len(splits)


def test_missing_fees_and_times_do_not_become_zero():
    summary = paired_summary([
        {"fee_rate_fee": None, "xgb_fee": 10},
        {"fee_rate_fee": 20, "xgb_fee": None},
    ], "xgb_fee")
    assert summary["compared"] == 0
    assert summary["median_relative_fee_change"] is None
    assert summary["fee_advantage"] is False
    assert candidate_throughput(4, None) is None
    assert candidate_throughput(None, 1.0) is None
    assert PRACTICAL_RELATIVE_BAR == 0.001
    assert BUDGET_EVALUATED == 4


def test_a_ranker_changes_order_and_records_inference_time():
    seen = []

    def ranker(item):
        seen.append(item["move"])
        return 5.0 if item["move"] == "capacity_swap" else 0.0

    frame = pd.DataFrame([
        {"txid": "parent", "fee": 10, "fee_rate": 0.2, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "coinbase"}]},
        {"txid": "child", "fee": 100, "fee_rate": 2.0, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]},
        {"txid": "other", "fee": 60, "fee_rate": 1.2, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "coinbase"}]},
    ])
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 100}
    plain = select_fee_improving_local_search(frame, capacity, max_evaluated=1, order_full_batch=True, max_candidates_per_round=100)
    guided = select_fee_improving_local_search(frame, capacity, move_ranker=ranker, max_evaluated=1, order_full_batch=True, max_candidates_per_round=100)
    assert plain["search"]["guidance_seconds"] is None
    assert guided["search"]["ml_guidance_applied"] is True
    assert guided["search"]["guidance_seconds"] is not None
    assert guided["search"]["candidates_evaluated"] == 1
    assert guided["search"]["candidates_generated"] == plain["search"]["candidates_generated"]
    assert seen
    assert guided["total_fee_satoshis"] >= plain["baseline"]["total_fee_satoshis"]
    assert guided["validation"]["status"] == "pass"
    assert guided["total_fee_reliable"] is True
    ordered, error = _order_proposals(
        [
            {"move": "add", "txids": ["a"], "features": {}},
            {"move": "capacity_swap", "txids": ["b"], "features": {}},
        ],
        lambda item: 5.0 if item["move"] == "capacity_swap" else 0.0,
    )
    assert error is None
    assert [item["move"] for item in ordered] == ["capacity_swap", "add"]


def test_saved_fee_delta_ranker_orders_moves_and_cannot_lower_the_fee():
    from experiments.ml_local_search.xgb_rank import XGB_PATH, load_ranker

    ranker = load_ranker(XGB_PATH)
    features = {column: 0.0 for column in MOVE_FEATURE_COLUMNS}
    features["added_fee"] = 80.0
    features["added_size"] = 40.0
    score = float(ranker({"move": "capacity_swap", "txids": ["child"], "features": features}))
    assert score == score and score not in {float("inf"), float("-inf")}
    frame = pd.DataFrame([
        {"txid": "parent", "fee": 10, "fee_rate": 0.2, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "coinbase"}]},
        {"txid": "child", "fee": 100, "fee_rate": 2.0, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]},
        {"txid": "other", "fee": 60, "fee_rate": 1.2, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "coinbase"}]},
    ])
    plain = select_fee_improving_local_search(frame, {"column": "vsize_vb", "unit": "vB", "limit": 100}, max_evaluated=4)
    guided = select_fee_improving_local_search(
        frame, {"column": "vsize_vb", "unit": "vB", "limit": 100}, move_ranker=ranker, order_full_batch=True, max_evaluated=4,
    )
    assert guided["search"]["ml_guidance_applied"] is True
    assert guided["validation"]["status"] == "pass"
    assert guided["total_fee_satoshis"] >= plain["baseline"]["total_fee_satoshis"]
    assert guided["total_fee_satoshis"] == 110


def test_a_broken_ranker_falls_back_without_claiming_guidance():
    def broken(_item):
        raise KeyError("added_fee")

    frame = pd.DataFrame([
        {"txid": "parent", "fee": 10, "fee_rate": 0.2, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "coinbase"}]},
        {"txid": "child", "fee": 100, "fee_rate": 2.0, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]},
        {"txid": "other", "fee": 60, "fee_rate": 1.2, "size": 50, "vsize": 50, "vsize_vb": 50.0, "vsize_reliable": True, "weight": 200, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "coinbase"}]},
    ])
    result = select_fee_improving_local_search(frame, {"column": "vsize_vb", "unit": "vB", "limit": 100}, move_ranker=broken)
    assert result["search"]["ml_guidance_applied"] is False
    assert "added_fee" in result["search"]["guidance_error"]


def test_the_opt_in_route_ranks_a_small_snapshot_and_refuses_no_snapshot():
    from fastapi.testclient import TestClient

    from api_server import app
    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    with TestClient(app) as client:
        missing = client.post("/api/blocks/ml-ranked-search", json={})
        assert missing.status_code == 400
        study = client.get("/api/research/xgb-move-ranking")
        assert study.status_code == 200
        body = study.json()
        assert body["available"] is True
        assert body["fee_advantage_call"] == "NO_FEE_ADVANTAGE"
        created = client.post("/api/snapshots/synthetic", json={"n": 8, "seed": 44, "structure": "deep_chain", "capacity_vb": 2500})
        assert created.status_code == 200
        ranked = client.post("/api/blocks/ml-ranked-search", json={})
        assert ranked.status_code == 200
        payload = ranked.json()
        assert payload["snapshot_id"] == created.json()["snapshot_id"]
        assert payload["optimal"] is False
        assert payload["consensus_validation"] is False
        assert payload["status"] == "success"
        if payload["fallback"]:
            assert payload["inference_seconds"] is None
            assert payload["fallback_reason"]
        else:
            assert payload["model_name"] == "xgboost"
            assert isinstance(payload["inference_seconds"], float)
        assert payload["fee_is_valid_revenue"] is True
        assert isinstance(payload["valid_fee_satoshis"], float)
        client.post("/api/freeze/clear")


def test_a_large_snapshot_is_not_searched_and_has_no_zero_fee():
    payload = ml_ranked_payload(
        pd.DataFrame(),
        {"column": "vsize_vb", "unit": "vB", "limit": 100},
        snapshot_id="snap",
        transaction_count=244343,
        data_source="historical_dataset",
        scope="full_historical_dataset_pool",
    )
    assert payload["status"] == "unsupported"
    assert payload["valid_fee_satoshis"] is None
    assert payload["fallback"] is True
    assert payload["snapshot_id"] == "snap"
