"""Trade-off summaries ignore invalid fees and do not mix experiments."""

from __future__ import annotations

from tradeoff_analysis import arm_point, percent_difference, summarize_groups, valid_fee


def _arm(fee, valid, total, selection=1.0):
    return {
        "status": "success" if valid else "invalid_selection",
        "validation_status": "pass" if valid else "fail",
        "fee_is_valid_revenue": valid,
        "valid_fee_satoshis": fee if valid else None,
        "attempted_raw_fee_satoshis": 999,
        "tx_count": 10,
        "total_size": 100.0,
        "capacity_utilization": 0.5,
        "average_fee_rate_sat_per_vb": 4.0 if valid else None,
        "peak_traced_bytes": 80,
        "timing": {
            "repeats": 3,
            "total_seconds": total,
            "total_iqr": 0.01,
            "selection_seconds": selection,
            "selection_throughput_tx_per_s": 10 / selection if selection else None,
            "end_to_end_throughput_tx_per_s": 10 / total if total else None,
        },
    }


def _row(experiment, plan, size, seed, capacity, full_fee, ancestor_fee, no_ml_fee, full_time=2.0, ancestor_time=1.0):
    return {
        "experiment_id": experiment,
        "dataset_type": "synthetic_controlled",
        "capacity_vb": capacity,
        "plan": plan,
        "n": size,
        "seed": seed,
        "fingerprint": f"{plan}-{size}-{seed}",
        "status": "completed",
        "algorithms": {
            "miner": _arm(None, False, 0.2, selection=None),
            "ancestor_fee_rate": _arm(ancestor_fee, True, ancestor_time),
            "ai_full": _arm(full_fee, full_fee is not None, full_time),
            "ai_no_ml": _arm(no_ml_fee, True, 1.5),
        },
    }


def test_invalid_and_missing_fees_stay_out_of_the_comparison():
    assert valid_fee({"fee_is_valid_revenue": False, "valid_fee_satoshis": 10, "validation_status": "fail"}) is None
    assert valid_fee({"fee_is_valid_revenue": True, "valid_fee_satoshis": None, "validation_status": "pass"}) is None
    assert percent_difference(None, 10) is None
    assert percent_difference(10, 0) is None
    point = arm_point({"status": "failed", "fee_is_valid_revenue": False, "timing": {"total_seconds": 0, "selection_seconds": 0}})
    assert point["failed"] is True
    assert arm_point(_arm(None, False, 1.0, selection=None))["selection_throughput"] is None


def test_only_matching_experiment_capacity_and_plan_are_aggregated():
    rows = [
        _row("scalability-phase2-v1", "shallow", 400, 1, 50000, 80, 100, 90),
        _row("scalability-phase2-v1", "shallow", 400, 2, 50000, 90, 100, 100),
        _row("scalability-phase2-v1", "shallow", 400, 3, 80000, 1, 100, 1),
        _row("other-experiment", "shallow", 400, 1, 50000, 1, 100, 1),
    ]
    groups = summarize_groups(rows)
    phase = [group for group in groups if group["experiment_id"] == "scalability-phase2-v1" and group["capacity_vb"] == 50000]
    assert len(phase) == 1
    assert phase[0]["seeds"] == 2
    assert phase[0]["algorithms"]["ai_full"]["median_valid_fee_satoshis"] == 85
    assert phase[0]["algorithms"]["miner"]["median_valid_fee_satoshis"] is None
    assert phase[0]["algorithms"]["miner"]["valid_candidates"] == 0
    assert phase[0]["seeds_ai_fee_below_ancestor"] == 2
    assert phase[0]["seeds_rank_worsens_fee"] == 2
    assert phase[0]["median_runtime_ratio_vs_ancestor"] == 2
    assert len(groups) == 3
