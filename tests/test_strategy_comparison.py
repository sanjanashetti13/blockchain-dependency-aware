"""Credited fees in the strategy comparison come from valid candidates."""

from __future__ import annotations

import pandas as pd

from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from dck_pathwidth import select_pathwidth_exact
from exact_label_dataset import _coinbase, _parent, _row
from strategy_comparison import OUTPUT_PATH, snapshots, valid_revenue


def test_revenue_requires_a_passing_candidate_and_exactness_when_claimed():
    failed = {"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 10}
    assert valid_revenue(failed) is None
    passed = {"status": "pass", "total_fee_reliable": True, "total_fee_satoshis": 10}
    assert valid_revenue(passed) == 10
    assert valid_revenue(passed, optimal=False, exactness="unsupported") is None
    assert valid_revenue(passed, optimal=True, exactness="exact") == 10
    assert valid_revenue({"status": "empty", "total_fee_reliable": False, "total_fee_satoshis": 0}, optimal=False, exactness="unsupported") is None


def test_duplicate_and_repeated_outpoint_are_not_exact_revenue():
    duplicate = pd.DataFrame([
        _row("same", 4, 2, _coinbase()),
        _row("same", 8, 2, _coinbase()),
    ])
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 4}
    solved = select_pathwidth_exact(duplicate, capacity)
    assert solved["optimal"] is False
    assert solved["exactness"] != "exact"
    assert valid_revenue(solved.get("validation"), optimal=solved["optimal"], exactness=solved["exactness"]) is None

    repeated = pd.DataFrame([
        _row("parent", 4, 2, _coinbase()),
        _row("child", 8, 2, [_parent("parent", 0), _parent("parent", 0)]),
    ])
    graph = build_dependency_graph(repeated)
    invalid = validate_candidate(repeated, ["parent", "child"], capacity, graph)
    assert invalid["status"] != "pass"
    assert invalid["conflict_free"] is False
    assert valid_revenue(invalid) is None


def test_frozen_ancestor_selection_is_stable_and_saved_rows_credit_only_valid_fees():
    pool = next(item for item in snapshots() if item["name"] == "B")
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": pool["capacity_vb"]}
    first = select_dependency_fee_rate(pool["frame"], capacity)
    second = select_dependency_fee_rate(pool["frame"], capacity)
    assert first["txids"] == second["txids"]
    assert first["validation"]["status"] == "pass"
    assert first["validation"]["within_capacity"] is True
    assert first["validation"]["conflict_free"] is True
    assert first["validation"]["dependency_order_valid"] is True
    saved = __import__("json").loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    assert saved["measurement"] == "newly_executed"
    assert saved["repetitions"] == 3
    names = [row["name"] for row in saved["snapshots"]]
    assert names[:3] == ["A", "B", "C"]
    for snapshot in saved["snapshots"]:
        exact = next(item for item in snapshot["methods"] if item["method"] == "pathwidth_exact")
        if exact["exactness"] != "exact":
            assert exact["optimal"] is False
            assert exact["valid_fee_satoshis"] is None
        for method in snapshot["methods"]:
            if method["valid_fee_satoshis"] is None:
                continue
            assert method["validation_status"] == "pass"
            assert method["within_capacity"] is True
            assert method["conflict_free"] is True
            assert method["dependency_order_valid"] is True
            if method["kind"] == "exact":
                assert method["optimal"] is True
                assert method["exactness"] == "exact"
