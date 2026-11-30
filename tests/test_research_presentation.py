"""The research page reads recorded rows and does not rewrite them."""

from __future__ import annotations

from pathlib import Path

from research_presentation import present


def test_recorded_phase2_cells_keep_invalid_fees_out_and_stay_synthetic():
    before = {
        path: path.stat().st_mtime_ns
        for path in (
            Path("experiment_outputs/scalability_phase2/rows.jsonl"),
            Path("experiment_outputs/ml_ablation/summary.json"),
            Path("experiment_outputs/tradeoff_analysis/REPORT.md"),
            Path("experiment_outputs/fee_objective_experiment/summary.json"),
            Path("experiment_outputs/fee_objective_experiment/rows.jsonl"),
        )
    }
    catalog = present()
    after = {path: path.stat().st_mtime_ns for path in before}
    assert after == before
    assert catalog["dataset_type"] == "synthetic_controlled"
    assert catalog["independent_of_dashboard_dataset"] is True
    assert catalog["available"] is True
    shallow = next(group for group in catalog["groups"] if group["plan"] == "shallow" and group["n"] == 400)
    assert shallow["algorithms"]["miner"]["median_valid_fee_satoshis"] is None
    assert shallow["algorithms"]["ancestor_fee_rate"]["median_valid_fee_satoshis"] is not None
    assert shallow["algorithms"]["ai_full"]["median_selection_throughput"] is not None
    independent = next(group for group in catalog["groups"] if group["plan"] == "independent" and group["n"] == 400)
    assert independent["algorithms"]["miner"]["median_selection_throughput"] is None
    assert any("Bitcoin network throughput" in answer for answer in catalog["answers"])
    assert catalog["ablation"]["available"] is True
    assert catalog["ablation"]["cells"]
    assert all(cell["ancestor_fee"] is not None for cell in catalog["ablation"]["cells"])
    assert catalog["capacity_vb"] == 50000
    held = catalog["held_out"]
    assert held["available"] is True
    assert held["capacity_vb"] == 50000
    assert held["promote_to_production"] is False
    assert held["counts_versus_ancestor"]["ai_full"]["above"] == 0
    assert held["counts_versus_ancestor"]["ai_full"]["below"] == 24
