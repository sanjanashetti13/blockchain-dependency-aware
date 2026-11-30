"""Learned move scores reorder proposals and cannot accept a weaker fee."""

from __future__ import annotations

import pandas as pd

from fee_local_search import enumerate_baseline_moves, select_fee_improving_local_search


def _tx(txid, fee, size, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / size,
        "size": size,
        "vsize": size,
        "vsize_vb": float(size),
        "vsize_reliable": True,
        "weight": size * 4,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _frame():
    return pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])


def _capacity():
    return {"column": "vsize_vb", "unit": "vB", "limit": 100}


def test_a_ranker_reorders_without_dropping_moves_or_lowering_the_fee():
    seen = []

    def ranker(item):
        seen.append(tuple(sorted(item["txids"])))
        return 1.0 if item["move"] == "capacity_swap" else 0.0

    capacity = _capacity()
    frame = _frame()
    guided = select_fee_improving_local_search(frame, capacity, move_ranker=ranker, max_candidates_per_round=100)
    baseline = select_fee_improving_local_search(frame, capacity, max_candidates_per_round=100)
    assert guided["search"]["ml_guidance_applied"] is True
    assert guided["search"]["guidance_error"] is None
    assert guided["search"]["candidates_generated"] == baseline["search"]["candidates_generated"]
    assert guided["total_fee_satoshis"] >= baseline["baseline"]["total_fee_satoshis"]
    assert guided["validation"]["status"] == "pass"
    assert seen


def test_a_ranker_failure_is_recorded_and_does_not_claim_guidance():
    def broken(_item):
        raise KeyError("added_fee")

    frame = _frame()
    capacity = _capacity()
    failed = select_fee_improving_local_search(frame, capacity, move_ranker=broken)
    plain = select_fee_improving_local_search(frame, capacity)
    assert failed["search"]["ml_guidance_applied"] is False
    assert "added_fee" in failed["search"]["guidance_error"]
    assert failed["total_fee_satoshis"] == plain["total_fee_satoshis"]
    assert failed["block_hash"] == plain["block_hash"]


def test_invalid_moves_are_not_beneficial_and_equal_fees_stay_put():
    labeled = enumerate_baseline_moves(_frame(), _capacity())
    assert labeled["status"] == "ok"
    assert any(move["beneficial"] for move in labeled["moves"])
    assert all(move["valid"] for move in labeled["moves"] if move["beneficial"])
    tie = pd.DataFrame([
        _tx("m", 10, 10, [{"kind": "coinbase"}]),
        _tx("z", 10, 10, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(tie, {"column": "vsize_vb", "unit": "vB", "limit": 10})
    assert result["search"]["accepted_improvements"] == 0
    assert result["total_fee_satoshis"] == result["baseline"]["total_fee_satoshis"]


def test_timeout_keeps_the_ancestor_incumbent():
    result = select_fee_improving_local_search(_frame(), _capacity(), runtime_budget_seconds=0, move_ranker=lambda _item: 1.0)
    assert result["search"]["stop_reason"] == "time_limit"
    assert result["search"]["ml_guidance_applied"] is False
    assert result["total_fee_satoshis"] == result["baseline"]["total_fee_satoshis"]
    assert result["block_hash"] == result["baseline"]["block_hash"]


def test_ranking_changes_the_first_accepted_move_without_dropping_proposals():
    from experiments.ml_local_search.run import _synthetic

    item = _synthetic(92002, 16, "test")
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 16}

    def ranker(proposal):
        features = proposal["features"]
        return float(features["added_fee"]) - float(features["removed_fee"])

    shared = dict(max_candidates_per_round=100, max_evaluated=1, runtime_budget_seconds=5.0, order_full_batch=True)
    plain = select_fee_improving_local_search(item["frame"], capacity, **shared)
    guided = select_fee_improving_local_search(item["frame"], capacity, move_ranker=ranker, **shared)
    assert guided["search"]["ml_guidance_applied"] is True
    assert guided["search"]["candidates_generated"] == plain["search"]["candidates_generated"]
    assert guided["search"]["candidates_generated"] > 1
    assert guided["total_fee_satoshis"] > plain["total_fee_satoshis"]
    assert guided["validation"]["status"] == "pass"
    again = select_fee_improving_local_search(item["frame"], capacity, move_ranker=ranker, **shared)
    assert again["block_hash"] == guided["block_hash"]
    assert again["total_fee_satoshis"] == guided["total_fee_satoshis"]


def test_a_missing_model_file_is_an_explicit_load_failure():
    from pathlib import Path

    from experiments.ml_local_search.run import load_move_ranker

    try:
        load_move_ranker(Path("experiments/ml_local_search/artifacts/does-not-exist.joblib"))
    except (FileNotFoundError, OSError):
        return
    raise AssertionError("A missing ranker file must not load as a silent baseline.")


def test_a_repeated_outpoint_is_not_added_as_an_improvement():
    frame = pd.DataFrame([
        _tx("parent", 10, 10, [{"kind": "coinbase"}]),
        _tx("child", 100, 10, [
            {"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False},
            {"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False},
        ]),
        _tx("other", 15, 10, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, {"column": "vsize_vb", "unit": "vB", "limit": 30})
    assert result["validation"]["status"] == "pass"
    assert result["validation"]["conflict_free"] is True
    assert "child" not in result["txids"]
