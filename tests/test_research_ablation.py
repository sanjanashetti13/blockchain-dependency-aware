"""Budget labels, validated fees, and the unchanged exact solver."""

from __future__ import annotations

import pandas as pd

from dck_pathwidth import select_pathwidth_exact
from experiments.research_ablation.run import ablate_budgets, audit_move_labels, decide
from strategy_comparison import valid_revenue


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


def _swap_frame():
    return pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])


def _capacity():
    return {"column": "vsize_vb", "unit": "vB", "limit": 100}


def test_saved_labels_keep_one_split_and_only_improving_proposals():
    audit = audit_move_labels()
    assert audit["rows"] > 0
    assert audit["valid_nonbeneficial_rows"] == 0
    assert audit["invalid_rows"] == 0
    assert audit["beneficial_rows"] == audit["rows"]
    assert audit["instances_in_multiple_splits"] == []
    assert audit["supports_a_generalization_claim"] is False


def test_search_only_and_end_to_end_are_separate_and_fees_are_validated():
    rows = ablate_budgets(_swap_frame(), _capacity(), None, budgets=(0.1,), repetitions=1)
    definitions = {row["budget_definition"] for row in rows}
    assert "search_only" in definitions
    assert "end_to_end" in definitions
    ancestor = next(row for row in rows if row["strategy"] == "ancestor_fee_rate")
    disabled = next(row for row in rows if row["strategy"] == "local_search_disabled")
    assert ancestor["observed_valid_fee"]["median"] == 70
    assert disabled["observed_valid_fee"]["median"] == ancestor["observed_valid_fee"]["median"]
    search = next(row for row in rows if row["strategy"] == "fee_rate_local_search" and row["budget_definition"] == "search_only")
    assert search["observed_valid_fee"]["median"] == 110
    assert search["validity"] == ["pass"]
    assert search["budget_definition"] != "end_to_end"


def test_unvalidated_fees_are_not_credited_and_the_exact_solver_is_unchanged():
    assert valid_revenue({"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 999}) is None
    assert valid_revenue({"status": "pass", "total_fee_reliable": False, "total_fee_satoshis": 999}) is None
    exact = select_pathwidth_exact(_swap_frame(), _capacity())
    assert exact["optimal"] is True
    assert exact["exactness"] == "exact"
    assert valid_revenue(exact["validation"], optimal=True, exactness="exact") == 110


def test_equal_ml_fees_do_not_count_as_an_improvement():
    def row(strategy, definition, fee):
        spread = {"median": fee, "min": fee, "max": fee, "count": 1}
        empty = {"median": 0.0, "min": 0.0, "max": 0.0, "count": 1}
        return {
            "instance_id": "heldout",
            "strategy": strategy,
            "budget_definition": definition,
            "budget_seconds": 0.1 if definition != "ancestor_construction" else 0.0,
            "observed_valid_fee": spread,
            "fee_inside_budget": spread,
            "config": {"max_evaluated": 48, "order_full_batch": False},
            "ancestor_seconds": empty,
        }

    decision = decide([
        row("ancestor_fee_rate", "ancestor_construction", 70),
        row("fee_rate_local_search", "search_only", 110),
        row("ml_local_search_experimental", "search_only", 110),
        row("fee_rate_local_search", "end_to_end", 110),
        row("ml_local_search_experimental", "end_to_end", 110),
    ])
    assert decision["retain_fee_rate_local_search"] is True
    assert decision["retain_ml_guidance"] is False
    assert decision["introduce_parallelism"] is False
