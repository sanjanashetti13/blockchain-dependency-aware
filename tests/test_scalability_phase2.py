"""Scalability phase 2 measurements stay synthetic and do not rewrite the ablation."""

from __future__ import annotations

import json
from pathlib import Path

from scalability_phase2 import (
    CAPACITY_VB,
    OUTPUT,
    aggregate,
    arm_metrics,
    compare_with_ancestor,
    iqr,
    median,
    throughput,
)
from synthetic_mempool import generate_synthetic_mempool

ROOT = Path(__file__).resolve().parents[1]


def test_the_same_seed_has_one_fingerprint_and_a_different_seed_does_not():
    first, _truth = generate_synthetic_mempool(30, 11001, capacity_vb=CAPACITY_VB, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)
    again, _truth = generate_synthetic_mempool(30, 11001, capacity_vb=CAPACITY_VB, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)
    other, _truth = generate_synthetic_mempool(30, 11002, capacity_vb=CAPACITY_VB, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)
    from ml_ablation import _fingerprint
    assert _fingerprint(first) == _fingerprint(again)
    assert _fingerprint(first) != _fingerprint(other)
    assert list(first["txid"]) == list(again["txid"])
    assert list(first["fee"]) == list(again["fee"])


def test_throughput_rejects_missing_and_zero_durations():
    assert throughput(10, 2) == 5
    assert throughput(10, 0) is None
    assert throughput(10, None) is None
    assert throughput(None, 2) is None


def test_invalid_candidate_fee_is_not_revenue_and_repeats_use_the_median():
    raw = {
        "status": "invalid_selection",
        "txids": ["a", "b"],
        "total_fee_satoshis": 999,
        "total_fee_reliable": True,
        "total_size": 100,
        "validation": {"status": "fail", "total_fee_satoshis": 999, "order_violations": [{}, {"missing": True}], "conflicts": [{}]},
        "runtime": {"selection_seconds": 1, "total_seconds": 4},
    }
    metrics = arm_metrics("miner", raw, capacity_vb=CAPACITY_VB)
    assert metrics["fee_is_valid_revenue"] is False
    assert metrics["valid_fee_satoshis"] is None
    assert metrics["attempted_raw_fee_satoshis"] == 999
    assert metrics["selection_throughput_tx_per_s"] == 2
    assert metrics["end_to_end_throughput_tx_per_s"] == 0.5
    assert median([1, 100, 3]) == 3
    assert iqr([1, 2, 3, 4]) == 1.5


def test_aggregation_keeps_datasets_and_capacities_apart_and_drops_invalid_fees():
    def row(plan, size, seed, fingerprint, capacity, algorithm, fee, valid, total):
        return {
            "experiment_id": "scalability-phase2-v1",
            "dataset_type": "synthetic_controlled",
            "fingerprint": fingerprint,
            "plan": plan,
            "n": size,
            "seed": seed,
            "capacity_vb": capacity,
            "status": "completed",
            "algorithms": {
                algorithm: {
                    "status": "success" if valid else "invalid_selection",
                    "fee_is_valid_revenue": valid,
                    "valid_fee_satoshis": fee if valid else None,
                    "attempted_raw_fee_satoshis": 999999,
                    "capacity_utilization": 0.5 if valid else 1,
                    "peak_traced_bytes": 100,
                    "timing": {"total_seconds": total, "end_to_end_throughput_tx_per_s": 10},
                },
                "ancestor_fee_rate": {
                    "status": "success",
                    "fee_is_valid_revenue": True,
                    "valid_fee_satoshis": 200,
                    "capacity_utilization": 0.4,
                    "peak_traced_bytes": 50,
                    "timing": {"total_seconds": 1, "end_to_end_throughput_tx_per_s": 20},
                },
            },
        }
    rows = [
        row("shallow", 400, 1, "aaa", 50000, "ai_full", 80, True, 2),
        row("shallow", 400, 2, "bbb", 50000, "ai_full", 120, True, 4),
        row("shallow", 400, 3, "ccc", 50000, "ai_full", 999, False, 3),
        row("shallow", 400, 4, "ddd", 80000, "ai_full", 1, True, 9),
    ]
    groups = aggregate(rows)
    same_capacity = [item for item in groups if item["algorithm"] == "ai_full" and item["capacity_vb"] == 50000]
    other_capacity = [item for item in groups if item["algorithm"] == "ai_full" and item["capacity_vb"] == 80000]
    assert len(same_capacity) == 1
    assert same_capacity[0]["attempted_runs"] == 3
    assert same_capacity[0]["valid_candidates"] == 2
    assert same_capacity[0]["median_valid_fee_satoshis"] == 100
    assert other_capacity[0]["attempted_runs"] == 1
    comparison = [item for item in compare_with_ancestor(groups) if item["capacity_vb"] == 50000 and item["algorithm"] == "ai_full"]
    assert comparison[0]["fee_difference_pct"] == -50
    assert comparison[0]["runtime_ratio"] == 3


def test_existing_ablation_results_are_untouched_by_this_module():
    ablation = ROOT / "experiment_outputs" / "ml_ablation" / "summary.json"
    catalog = json.loads(ablation.read_text(encoding="utf-8"))
    cell = next(row for row in catalog["rows"] if row["plan"] == "independent" and row["seed"] == 11001)
    arms = {item["algorithm"]: item for item in cell["arms"]}
    assert arms["ai_full"]["valid_fee_satoshis"] == 373190.0
    assert arms["ai_no_ml"]["valid_fee_satoshis"] == 369799.0
    assert arms["ancestor_fee_rate"]["valid_fee_satoshis"] == 388853.0
    assert OUTPUT.name == "scalability_phase2"
    assert "ml_ablation" not in str(OUTPUT)
