"""The no-ML ablation zeros only the learned rank weight."""

from __future__ import annotations

import pandas as pd

from ml_ablation import summarize_cell
from scoring import compute_hybrid_score


def test_zero_rank_weight_removes_only_the_learned_term():
    frame = pd.DataFrame([
        {"txid": "ranked", "fee_rate": 10.0, "fee_per_weight": 1.0, "size": 100.0, "weight": 400.0, "rank_score": 5.0},
        {"txid": "unranked", "fee_rate": 10.0, "fee_per_weight": 1.0, "size": 100.0, "weight": 400.0, "rank_score": 0.0},
    ])
    full = compute_hybrid_score(frame, latency_bonus_weight=0.0)
    ablated = compute_hybrid_score(frame, rank_weight=0.0, latency_bonus_weight=0.0)
    ranked = full["txid"] == "ranked"
    assert float(full.loc[ranked, "final_score"].iloc[0]) > float(full.loc[~ranked, "final_score"].iloc[0])
    assert float(ablated.loc[ranked, "final_score"].iloc[0]) == float(ablated.loc[~ranked, "final_score"].iloc[0])
    assert float(ablated.loc[ranked, "normalized_fee"].iloc[0]) > 0
    assert float(ablated.loc[ranked, "final_score"].iloc[0]) > 0


def test_ablation_flag_preserves_dependency_and_conflict_rules(monkeypatch):
    from block_builder import build_dependency_aware_ai_block

    frame = pd.DataFrame([
        {"txid": "parent", "fee": 20, "vsize_vb": 40, "vsize_reliable": True, "size": 40, "weight": 160, "fee_rate": 0.5, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "coinbase"}]},
        {"txid": "child", "fee": 30, "vsize_vb": 40, "vsize_reliable": True, "size": 40, "weight": 160, "fee_rate": 0.75, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "parent", "txid": "parent", "vout": 0}]},
        {"txid": "conflict_a", "fee": 90, "vsize_vb": 40, "vsize_reliable": True, "size": 40, "weight": 160, "fee_rate": 2.0, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "parent", "txid": "parent", "vout": 1}]},
        {"txid": "conflict_b", "fee": 80, "vsize_vb": 40, "vsize_reliable": True, "size": 40, "weight": 160, "fee_rate": 1.5, "found_at": "2026-01-01T00:00:00+00:00", "input_refs": [{"kind": "parent", "txid": "parent", "vout": 1}]},
    ])
    seen = []

    def fake_score(df, _ranker, _features, _calibrator, **kwargs):
        seen.append(kwargs.get("rank_weight"))
        scored = df.copy()
        scored["final_score"] = scored["txid"].map({"parent": 1.0, "child": 1.0, "conflict_a": 5.0, "conflict_b": 4.0})
        return scored

    monkeypatch.setattr("block_builder._score_pool_for_ai", fake_score)
    result = build_dependency_aware_ai_block(
        frame, object(), [], {"column": "vsize_vb", "unit": "vB", "limit": 200},
        model={"active_version": "test"}, learned_ranking=False,
    )
    assert seen == [0.0]
    assert result["ablation"]["learned_ranking"] is False
    assert result["ablation"]["fee_weight"] > 0
    assert result["model"]["ranking_method"] == "learned_rank_weight_zero"
    assert result["validation"]["status"] == "pass"
    assert result["validation"]["conflict_free"] is True
    assert "parent" in result["txids"]
    assert result["txids"].index("parent") < result["txids"].index("child")
    assert not {"conflict_a", "conflict_b"} <= set(result["txids"])

    seen.clear()
    build_dependency_aware_ai_block(
        frame, object(), [], {"column": "vsize_vb", "unit": "vB", "limit": 200},
        model={"active_version": "test"},
    )
    from config import HYBRID_RANK_WEIGHT
    assert seen == [HYBRID_RANK_WEIGHT]


def test_summary_does_not_treat_an_invalid_fee_as_revenue():
    record = {
        "plan": "shallow",
        "n": 4,
        "seed": 1,
        "fingerprint": "abc",
        "selection_identical_across_repeats": True,
        "arms": [
            {"algorithm": "ai_full", "fee_is_valid_revenue": True, "valid_fee_satoshis": 80, "timing_median": {"total_seconds": 2, "end_to_end_throughput_tx_per_s": 4}, "peak_traced_bytes": 10},
            {"algorithm": "ai_no_ml", "fee_is_valid_revenue": True, "valid_fee_satoshis": 100, "timing_median": {"total_seconds": 1, "end_to_end_throughput_tx_per_s": 8}, "peak_traced_bytes": 8},
            {"algorithm": "ancestor_fee_rate", "fee_is_valid_revenue": False, "valid_fee_satoshis": None, "timing_median": {"total_seconds": 1, "end_to_end_throughput_tx_per_s": 8}, "peak_traced_bytes": None},
        ],
    }
    summary = summarize_cell(record)
    assert summary["full_minus_no_ml_fee_pct"] == -20
    assert summary["full_minus_ancestor_fee_pct"] is None
    assert summary["full_over_no_ml_total_seconds"] == 2
    assert summary["full_over_ancestor_peak_bytes"] is None
