"""Fee-improving local search keeps the ancestor block unless the fee rises."""

from __future__ import annotations

import pandas as pd

from fee_local_search import select_fee_improving_local_search
from scripts.fee_improving_local_search import OUTPUT, PROTECTED, percentage_change, refuse_protected, reliable_fee


def _tx(txid, fee, vsize, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": None if fee is None else fee / vsize,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid, vout):
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": False}


def _capacity(limit=1_000_000):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def test_a_capacity_swap_recovers_the_higher_package_fee():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, _capacity(100))
    assert result["baseline"]["total_fee_satoshis"] == 70
    assert result["total_fee_satoshis"] == 110
    assert result["total_fee_satoshis"] > result["baseline"]["total_fee_satoshis"]
    assert set(result["txids"]) == {"parent", "child"}
    assert result["txids"].index("parent") < result["txids"].index("child")
    assert result["search"]["accepted_by_move"]["capacity_swap"] == 1
    assert result["optimal"] is False
    assert result["validation"]["status"] == "pass"


def test_an_add_includes_the_required_ancestor_and_counts_its_fee_once():
    frame = pd.DataFrame([
        _tx("parent", 10, 10, [{"kind": "coinbase"}]),
        _tx("child", 40, 10, [_parent("parent", 0)]),
        _tx("solo", 15, 10, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, _capacity(100))
    assert result["baseline"]["total_fee_satoshis"] == result["total_fee_satoshis"] == 65
    assert set(result["txids"]) == {"parent", "child", "solo"}
    assert result["search"]["accepted_improvements"] == 0 or "parent" in result["txids"]


def test_a_swap_removes_selected_descendants_with_their_parent():
    frame = pd.DataFrame([
        _tx("parent", 5, 10, [{"kind": "coinbase"}]),
        _tx("child", 5, 10, [_parent("parent", 0)]),
        _tx("rival", 100, 30, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, _capacity(30))
    assert result["txids"] == ["rival"]
    assert "child" not in result["txids"]
    assert result["total_fee_satoshis"] == 100
    assert result["validation"]["order_violations"] == []


def test_conflicts_and_oversized_packages_are_not_added():
    frame = pd.DataFrame([
        _tx("parent", 1, 10, [{"kind": "coinbase"}]),
        _tx("high", 80, 10, [_parent("parent", 0)]),
        _tx("low", 50, 10, [_parent("parent", 0)]),
        _tx("huge", 10_000, 500, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, _capacity(30))
    assert "high" in result["txids"]
    assert "low" not in result["txids"]
    assert "huge" not in result["txids"]
    assert result["validation"]["conflicts"] == []
    assert result["total_fee_satoshis"] >= result["baseline"]["total_fee_satoshis"]


def test_equal_fee_moves_are_rejected_and_the_baseline_is_kept():
    frame = pd.DataFrame([
        _tx("m", 10, 10, [{"kind": "coinbase"}]),
        _tx("z", 10, 10, [{"kind": "coinbase"}]),
    ])
    result = select_fee_improving_local_search(frame, _capacity(10))
    assert result["txids"] == ["z"]
    assert result["search"]["accepted_improvements"] == 0
    assert result["search"]["matches_baseline"] is True
    assert result["total_fee_satoshis"] == result["baseline"]["total_fee_satoshis"]


def test_a_failed_baseline_does_not_search_or_report_revenue(monkeypatch):
    def failed(*_args, **_kwargs):
        return {
            "status": "failed",
            "error": "bad",
            "txids": ["a"],
            "validation": {"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 99},
        }

    monkeypatch.setattr("fee_local_search.select_dependency_fee_rate", failed)
    frame = pd.DataFrame([_tx("a", 10, 10, [{"kind": "coinbase"}])])
    result = select_fee_improving_local_search(frame, _capacity())
    assert result["status"] == "failed"
    assert result["total_fee_satoshis"] is None
    assert result["search"]["stop_reason"] == "baseline_invalid"
    assert result["search"]["candidates_evaluated"] == 0


def test_budgets_return_the_baseline_and_name_the_stop():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])
    capped = select_fee_improving_local_search(frame, _capacity(100), max_evaluated=0)
    timed = select_fee_improving_local_search(frame, _capacity(100), runtime_budget_seconds=0)
    assert capped["search"]["stop_reason"] == "candidate_budget_exhausted"
    assert timed["search"]["stop_reason"] == "time_limit"
    assert capped["total_fee_satoshis"] == timed["total_fee_satoshis"] == 70
    assert capped["txids"] == timed["baseline"]["txids"] or capped["block_hash"] == capped["baseline"]["block_hash"]


def test_two_calls_select_the_same_block():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
        _tx("solo", 12, 20, [{"kind": "coinbase"}]),
    ])
    first = select_fee_improving_local_search(frame, _capacity(100))
    second = select_fee_improving_local_search(frame, _capacity(100))
    assert first["block_hash"] == second["block_hash"]
    assert first["total_fee_satoshis"] == second["total_fee_satoshis"]


def test_ml_proposal_order_still_requires_a_strict_fee_increase():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])
    # The score prefers the weaker transaction. Acceptance is still the fee.
    result = select_fee_improving_local_search(
        frame,
        _capacity(100),
        scores={"parent": 0.0, "child": 0.1, "other": 5.0},
        proposal="ml_score",
    )
    assert result["total_fee_satoshis"] == 110
    assert result["total_fee_satoshis"] >= result["baseline"]["total_fee_satoshis"]


def test_metrics_drop_invalid_fees_and_a_zero_base_has_no_percent():
    assert reliable_fee({"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 9}) is None
    assert reliable_fee({"status": "pass", "total_fee_reliable": True, "total_fee_satoshis": 9}) == 9
    assert percentage_change(3, 0) is None
    assert percentage_change(5, 4) == 25


def test_the_experiment_does_not_write_older_directories():
    assert OUTPUT.name == "fee_improving_local_search"
    refuse_protected(OUTPUT)
    for protected in PROTECTED:
        try:
            refuse_protected(protected)
        except RuntimeError:
            continue
        raise AssertionError(protected)
