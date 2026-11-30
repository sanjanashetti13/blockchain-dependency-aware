"""Set-difference accounting for the fee-rate versus AI diagnostic."""

from __future__ import annotations

from scripts.ancestor_ai_revenue_gap_diagnostic import (
    OUTPUT,
    PROTECTED,
    percentage_change,
    refuse_protected,
    selection_difference,
    summarize,
    valid_fee,
)


def test_invalid_fees_are_not_revenue_and_zero_base_has_no_percent():
    assert valid_fee({"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 10}) is None
    assert valid_fee({"status": "pass", "total_fee_reliable": True, "total_fee_satoshis": 10}) == 10
    assert percentage_change(5, 0) is None
    assert percentage_change(None, 8) is None


def test_exclusive_fees_match_the_block_gap_without_explaining_feasibility():
    fee = {"a": 10.0, "b": 3.0, "c": 8.0}
    size = {"a": 2.0, "b": 1.0, "c": 4.0}
    parents = {"a": True, "b": False, "c": True}
    diff = selection_difference(["a", "b"], ["b", "c"], fee, size, parents, {"c"})
    assert diff["both"]["count"] == 1
    assert diff["only_left"]["count"] == 1
    assert diff["only_right"]["fee_satoshis"] == 8
    assert diff["only_right"]["in_conflict_group"] == 1
    assert diff["only_left"]["with_in_snapshot_parent"] == 1
    assert diff["exclusive_gap_matches_block_gap"] is True
    assert diff["block_fee_gap_satoshis"] == 2


def test_summary_keeps_failed_and_skipped_out_of_the_fee_gap():
    summary = summarize([
        {"status": "skipped", "skip_reason": "generation"},
        {"status": "failed", "error": "timeout"},
        {"status": "completed", "plan": "independent", "n": 20, "candidates": {
            "ancestor_fee_rate": {"total_fee_satoshis": None, "capacity_utilization": None},
            "ai_seed": {"total_fee_satoshis": None, "capacity_utilization": None},
            "hybrid_repair": {"total_fee_satoshis": None},
        }, "fee_rate_vs_ai": {}},
    ])
    assert summary["skipped"] == 1
    assert summary["failed"] == 1
    assert summary["revenue_compared"] == 0
    assert summary["fee_gap_satoshis"] is None
    assert summary["ai_versus_fee_rate_percent"] is None


def test_the_diagnostic_does_not_write_older_experiment_directories():
    assert OUTPUT.name == "ancestor_ai_revenue_gap_diagnostic"
    refuse_protected(OUTPUT)
    for protected in PROTECTED:
        try:
            refuse_protected(protected)
        except RuntimeError:
            continue
        raise AssertionError(protected)
