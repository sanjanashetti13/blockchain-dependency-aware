"""Dashboard metrics for Strict Fee-Rate versus Improved AI."""

import json
from pathlib import Path

from comparison_metrics import (
    block_card_metrics,
    build_primary_comparison,
    fee_difference,
    search_outcome,
    selection_ratio_percent,
    transaction_overlap,
    utilization_percent,
    validated_fee,
    versus_strict_metrics,
)
from experiment_store import ExperimentStore


def _block(fee, size, txids, *, valid=True, seconds=1.0):
    return {
        "fee_is_valid_revenue": valid,
        "valid_fee_satoshis": fee if valid else None,
        "total_fee_satoshis": fee,
        "total_size": size,
        "tx_count": len(txids),
        "txids": txids,
        "duration_seconds": seconds,
        "validation": {"status": "pass" if valid else "fail"},
        "runtime": {"selection_seconds": seconds},
    }


def test_fee_difference_and_zero_baseline():
    assert fee_difference(100.0, 110.0) == {"absolute_satoshis": 10.0, "percent": 10.0}
    assert fee_difference(100.0, 90.0)["percent"] == -10.0
    assert fee_difference(0.0, 5.0)["percent"] is None
    assert fee_difference(None, 5.0)["absolute_satoshis"] is None


def test_unvalidated_fee_is_not_revenue():
    block = _block(500, 100, ["a"], valid=False)
    assert validated_fee(block) is None


def test_utilization_and_selection_ratio():
    assert utilization_percent(999_958, 1_000_000) == 99.9958
    assert utilization_percent(999_977, 1_000_000) == 99.9977
    assert utilization_percent(10, 0) is None
    assert utilization_percent(10, None) is None
    assert utilization_percent(None, 1_000_000) is None
    assert selection_ratio_percent(50, 100) == 50.0
    assert selection_ratio_percent(1, 0) is None


def test_difference_set_fees_use_individual_fees():
    strict = _block(100, 50, ["a", "b"])
    improved = _block(130, 60, ["b", "c"])
    metrics = versus_strict_metrics(strict, improved, fee_by_txid={"a": 40, "b": 60, "c": 70})
    assert metrics["shared"] == 1
    assert metrics["only_strict"] == 1
    assert metrics["only_ai"] == 1
    assert metrics["only_strict_fee_satoshis"] == 40
    assert metrics["only_ai_fee_satoshis"] == 70
    assert metrics["shared_fee_satoshis"] == 60


def test_overlap_and_empty_sets():
    overlap = transaction_overlap(["a", "b"], ["b", "c"])
    assert overlap["shared"] == 1
    assert overlap["only_strict"] == 1
    assert overlap["only_ai"] == 1
    assert overlap["jaccard"] == 1 / 3
    assert overlap["same_block"] is False
    empty = transaction_overlap([], [])
    assert empty["jaccard"] is None
    assert empty["same_block"] is True


def test_primary_comparison_uses_only_two_algorithms():
    metrics = build_primary_comparison(
        strict=_block(3_817_011, 999_958, ["s"], seconds=4.8),
        improved=_block(3_819_005, 1_000_000, ["s", "a"], seconds=14.68),
        eligible=6_000,
        capacity_limit=1_000_000,
        search={
            "generated": 0,
            "evaluated": 0,
            "accepted": 0,
            "stop_reason": "no_improving_candidate",
            "generation_seconds": 0.2,
            "guidance_seconds": None,
            "search_seconds": 1.5,
        },
        graph_seconds=3.0,
        conflict_groups=0,
    )
    assert metrics["algorithms"] == ["strict_fee_rate", "improved_ai"]
    assert metrics["ancestor_fee_rate_in_primary_comparison"] is False
    assert metrics["fee_difference_satoshis"] == 1994
    assert metrics["transaction_count_difference"] == 1
    assert metrics["virtual_size_difference"] == 42
    assert metrics["overlap"]["shared"] == 1
    assert metrics["overlap"]["only_ai"] == 1
    assert metrics["search_outcome"] == "no_candidates_generated"
    assert metrics["runtime"]["snapshot_loading_seconds"] is None
    assert metrics["runtime"]["final_validation_seconds"] is None
    assert metrics["runtime"]["candidate_generation_seconds"] == 0.2
    assert metrics["strict_fee_per_virtual_byte"] == 3_817_011 / 999_958
    assert metrics["consensus_validation"] is False


def test_search_states_are_not_inferred_from_fee():
    assert search_outcome({"generated": 4, "evaluated": 0, "accepted": 0}) == "generated_not_evaluated"
    assert search_outcome({"generated": 3, "evaluated": 3, "invalid": 3, "accepted": 0}) == "evaluated_none_feasible"
    assert search_outcome({"generated": 3, "evaluated": 2, "invalid": 0, "accepted": 0, "stop_reason": "no_improving_candidate"}) == "evaluated_none_improved"
    assert search_outcome({"generated": 1, "evaluated": 1, "accepted": 1, "stop_reason": "accepted_limit"}) == "accepted_improving_moves"
    assert search_outcome(None) == "unavailable"


def test_dashboard_history_appends_without_replacing_older_runs(tmp_path: Path):
    store = ExperimentStore(tmp_path)
    first = store.append({"experiment_id": "strict_vs_improved_ai", "snapshot_id": "one", "ai_validated_fee_satoshis": 10})
    second = store.append({"experiment_id": "strict_vs_improved_ai", "snapshot_id": "two", "ai_validated_fee_satoshis": 20})
    rows = store.runs()
    assert [row["run_id"] for row in rows] == [first, second]
    assert rows[0]["ai_validated_fee_satoshis"] == 10


def test_primary_dashboard_does_not_render_an_ancestor_card():
    source = Path("frontend/src/App.tsx").read_text(encoding="utf-8")
    assert "Ancestor fee-rate" not in source
    assert "Strict Fee-Rate" in source
    assert "Dependency-Aware Knapsack" in source
    assert "Improved Dependency-Aware AI" in source
    assert "Live Bitcoin Mempool" in source
    assert "sipa_20260215" not in source
    assert "function ComparisonDetails" not in source
    assert "Fee Efficiency" in source
    assert "Block Composition and Dependency Integrity" in source
    assert "Algorithm Diagnostics" in source
    assert "Research comparison charts" in source
    assert "Validated fee revenue" in source
    assert source.count('variant="strict"') == 1
    assert source.count('variant="knapsack"') == 1
    assert source.count('variant="ai"') == 1


def _row(fee, size):
    return {"fee": fee, "vsize_vb": size, "vsize_reliable": True}


def _capacity():
    return {"limit": 100, "unit": "vB", "column": "vsize_vb"}


def test_block_card_fee_rate_and_average_fee():
    metrics = block_card_metrics(
        txids=["a", "b"],
        rows={"a": _row(100, 50), "b": _row(50, 50)},
        nodes={
            "a": {"parents": [], "direct_parent_txids": [], "child_txids": ["b"], "ancestor_txids": []},
            "b": {"parents": [{"txid": "a", "role": "in_snapshot"}], "direct_parent_txids": ["a"], "child_txids": [], "ancestor_txids": ["a"]},
        },
        validation={"status": "pass", "dependency_order_valid": True, "order_violations": [], "conflicts": [], "duplicate_count": 0, "undetermined_dependency_txids": []},
        snapshot_count=4,
        eligible_count=3,
        excluded_by_reason={"partial": 1},
        coverage_by_txid={"a": "complete", "b": "complete"},
        capacity=_capacity(),
        conflict_groups=0,
        validated_fee_satoshis=150,
        total_size=100,
        duration_seconds=1.5,
    )
    assert metrics["aggregate_fee_rate_sat_per_vb"] == 1.5
    assert metrics["average_fee_per_selected_transaction_satoshis"] == 75
    assert metrics["individual_fee_rate_min_sat_per_vb"] == 1.0
    assert metrics["individual_fee_rate_max_sat_per_vb"] == 2.0
    assert metrics["individual_fee_rate_median_sat_per_vb"] == 1.5
    assert metrics["utilization_percent"] == 100.0
    assert metrics["remaining_virtual_size"] == 0
    assert metrics["excluded_from_snapshot"] == 1
    assert metrics["eligible_not_selected"] == 1
    assert abs(metrics["selection_ratio_percent"] - (200.0 / 3.0)) < 1e-9
    assert metrics["unique_parent_transactions_included"] == 1
    assert metrics["transactions_with_parent_in_block"] == 1
    assert metrics["transactions_with_child_in_block"] == 1
    assert metrics["complete_ancestor_closure"] == 2
    assert metrics["packages_selected"] is None
    assert metrics["below_size_threshold_count"] is None
    assert metrics["top_fee_transactions_percent"] is None
    assert "no double-spends" in metrics["conflict_coverage_note"]
    assert metrics["consensus_validation"] is False


def test_missing_parent_and_unresolved_are_not_inferred():
    metrics = block_card_metrics(
        txids=["child"],
        rows={"child": _row(80, 40)},
        nodes={
            "child": {
                "parents": [{"role": "unresolved"}],
                "direct_parent_txids": [],
                "child_txids": [],
                "ancestor_txids": [],
            }
        },
        validation={"status": "fail", "dependency_order_valid": False, "order_violations": [{"txid": "child", "missing": True}], "conflicts": [], "duplicate_count": 0, "undetermined_dependency_txids": []},
        snapshot_count=2,
        eligible_count=1,
        excluded_by_reason={"unavailable": 1},
        coverage_by_txid={"child": "partial"},
        capacity=_capacity(),
        conflict_groups=None,
        validated_fee_satoshis=None,
        total_size=40,
        duration_seconds=0.2,
    )
    assert metrics["validated_fee_satoshis"] is None
    assert metrics["average_fee_per_selected_transaction_satoshis"] is None
    assert metrics["missing_parent_references"] == 1
    assert metrics["unresolved_ancestor_transactions"] == 1
    assert metrics["complete_ancestor_closure"] == 0
    assert metrics["unresolved_dependency_exclusions"] == 1
    assert metrics["verified_dependency_percent"] == 0
    assert metrics["known_conflict_groups"] is None
    assert "not measured" in metrics["conflict_coverage_note"]


def test_missing_size_does_not_become_zero_fee_rate():
    metrics = block_card_metrics(
        txids=["a"],
        rows={"a": {"fee": 10, "vsize_vb": None, "vsize_reliable": False}},
        nodes={},
        validation={"status": "fail"},
        snapshot_count=1,
        eligible_count=1,
        excluded_by_reason={},
        coverage_by_txid={},
        capacity=_capacity(),
        conflict_groups=0,
        validated_fee_satoshis=None,
        total_size=None,
        duration_seconds=None,
    )
    assert metrics["aggregate_fee_rate_sat_per_vb"] is None
    assert metrics["individual_fee_rate_count"] == 0
    assert metrics["parent_child_supported"] is False
    assert metrics["unique_parent_transactions_included"] is None
    assert metrics["utilization_percent"] is None
    assert metrics["selection_ratio_percent"] == 100.0


def test_zero_eligible_and_empty_block():
    metrics = block_card_metrics(
        txids=[],
        rows={},
        nodes={},
        validation={"status": "empty", "dependency_order_valid": True, "order_violations": [], "conflicts": [], "duplicate_count": 0, "undetermined_dependency_txids": []},
        snapshot_count=5,
        eligible_count=0,
        excluded_by_reason={"partial": 5},
        coverage_by_txid={},
        capacity=_capacity(),
        conflict_groups=0,
        validated_fee_satoshis=None,
        total_size=None,
        duration_seconds=0,
    )
    assert metrics["selection_ratio_percent"] is None
    assert metrics["average_fee_per_selected_transaction_satoshis"] is None
    assert metrics["excluded_from_snapshot"] == 5
    assert metrics["selected_transactions"] == 0


def test_top_fee_share_uses_individual_fees():
    txids = [str(i) for i in range(10)]
    rows = {txid: _row(fee, 10) for txid, fee in zip(txids, range(1, 11))}
    metrics = block_card_metrics(
        txids=txids,
        rows=rows,
        nodes={txid: {"parents": [], "direct_parent_txids": [], "child_txids": [], "ancestor_txids": []} for txid in txids},
        validation={"status": "pass", "dependency_order_valid": True, "order_violations": [], "conflicts": [], "duplicate_count": 0, "undetermined_dependency_txids": []},
        snapshot_count=10,
        eligible_count=10,
        excluded_by_reason={},
        coverage_by_txid={txid: "complete" for txid in txids},
        capacity=_capacity(),
        conflict_groups=2,
        validated_fee_satoshis=55,
        total_size=100,
        duration_seconds=1,
    )
    assert metrics["top_fee_transactions_count"] == 1
    assert metrics["top_fee_transactions_satoshis"] == 10
    assert metrics["top_fee_transactions_percent"] == 100.0 * 10 / 55
    assert metrics["verified_dependency_percent"] == 100.0


def test_versus_strict_matches_card_values():
    strict = {
        "fee_is_valid_revenue": True,
        "valid_fee_satoshis": 100,
        "total_size": 80,
        "txids": ["a", "b"],
        "card_metrics": {"selected_transactions": 2, "total_virtual_size": 80, "utilization_percent": 80.0},
    }
    improved = {
        "fee_is_valid_revenue": True,
        "valid_fee_satoshis": 110,
        "total_size": 90,
        "txids": ["b", "c"],
        "card_metrics": {"selected_transactions": 2, "total_virtual_size": 90, "utilization_percent": 90.0},
    }
    versus = versus_strict_metrics(strict, improved)
    assert versus["fee_difference_satoshis"] == 10
    assert versus["fee_difference_percent"] == 10
    assert versus["added_versus_strict"] == 1
    assert versus["removed_versus_strict"] == 1
    assert versus["shared"] == 1
    assert versus["jaccard"] == 1 / 3
    assert versus["utilization_difference_points"] == 10
    assert versus["same_block"] is False
    empty = versus_strict_metrics(
        {"fee_is_valid_revenue": True, "valid_fee_satoshis": 0, "txids": []},
        {"fee_is_valid_revenue": True, "valid_fee_satoshis": 5, "txids": []},
    )
    assert empty["fee_difference_percent"] is None
    assert empty["jaccard"] is None


def test_card_metrics_are_json_serializable_and_carry_snapshot_counts():
    metrics = block_card_metrics(
        txids=["a", "b"],
        rows={"a": _row(100, 50), "b": _row(50, 50)},
        nodes={
            "a": {"parents": [], "direct_parent_txids": [], "child_txids": ["b"], "ancestor_txids": []},
            "b": {"parents": [{"txid": "a", "role": "in_snapshot"}], "direct_parent_txids": ["a"], "child_txids": [], "ancestor_txids": ["a"]},
        },
        validation={"status": "pass", "dependency_order_valid": True, "order_violations": [], "conflicts": [], "duplicate_count": 0, "undetermined_dependency_txids": []},
        snapshot_count=10,
        eligible_count=4,
        excluded_by_reason={"partial": 6},
        coverage_by_txid={"a": "complete", "b": "complete"},
        capacity=_capacity(),
        conflict_groups=0,
        validated_fee_satoshis=150,
        total_size=100,
        duration_seconds=1.5,
        snapshot_id="folder-live_esplora",
        captured_at="2026-10-29T00:00:00Z",
        data_source="live_mempool",
    )
    payload = json.loads(json.dumps(metrics))
    assert payload["snapshot_id"] == "folder-live_esplora"
    assert payload["snapshot_transactions"] == 10
    assert payload["eligible_transactions"] == 4
    assert payload["excluded_from_snapshot"] == 6
    assert payload["in_block_parent_child_edges"] == 1
    assert payload["known_parent_relationships"] == 1
    assert payload["utilization_percent"] == 100.0


def test_card_metrics_keys_match_the_dashboard_fields():
    source = Path("frontend/src/App.tsx").read_text(encoding="utf-8")
    for field in (
        "aggregate_fee_rate_sat_per_vb",
        "average_fee_per_selected_transaction_satoshis",
        "individual_fee_rate_median_sat_per_vb",
        "versus_strict",
        "top_fee_transactions_percent",
        "parent_ordering_violations",
        "conflict_violations",
    ):
        assert field in source
