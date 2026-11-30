"""Optimized ancestor selection matches the validator on deterministic pools."""

from __future__ import annotations

import pandas as pd

from dck_pathwidth import select_pathwidth_exact
from dependency_selector import select_dependency_fee_rate
from strategy_comparison import valid_revenue


def _tx(txid, fee, size, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": None if not size else fee / size,
        "size": size,
        "vsize": size,
        "vsize_vb": None if size is None else float(size),
        "vsize_reliable": size is not None,
        "weight": None if size is None else size * 4,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _parent(txid, vout, confirmed=False):
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": confirmed}


def test_dependency_closure_capacity_and_fee_match_validation():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(100))
    assert selected["txids"] == ["other", "parent"]
    assert valid_revenue(selected["validation"]) == 70
    assert selected["validation"]["dependency_order_valid"] is True
    assert selected["validation"]["within_capacity"] is True
    exact = select_pathwidth_exact(frame, _capacity(100))
    assert valid_revenue(exact["validation"], optimal=True, exactness=exact["exactness"]) == 110


def test_conflicts_repeated_outpoints_and_malformed_inputs_stay_out():
    frame = pd.DataFrame([
        _tx("rich", 50, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("poor", 40, 10, [_parent("outside", 1, confirmed=True)]),
        _tx("parent", 5, 10, [{"kind": "coinbase"}]),
        _tx("repeat", 80, 10, [_parent("parent", 0), _parent("parent", 0)]),
        _tx("broken", 90, 10, ["not-an-input"]),
        _tx("fits", 15, 10, [{"kind": "coinbase"}]),
        _tx("over", 16, 11, [{"kind": "coinbase"}]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert valid_revenue(selected["validation"]) == selected["total_fee_satoshis"]
    assert selected["validation"]["conflict_free"] is True
    assert "poor" not in selected["txids"]
    assert "repeat" not in selected["txids"]
    assert "broken" not in selected["txids"]
    assert "over" not in selected["txids"]
    reasons = {item["txid"]: item["reason"] for item in selected["decisions"]}
    assert reasons["broken"] == "partial_dependencies"


def test_equal_fee_rates_break_toward_the_larger_txid_and_repeat():
    frame = pd.DataFrame([
        _tx("m", 20, 10, [{"kind": "coinbase"}]),
        _tx("z", 20, 10, [{"kind": "coinbase"}]),
    ])
    first = select_dependency_fee_rate(frame, _capacity(10))
    second = select_dependency_fee_rate(frame, _capacity(10))
    assert first["txids"] == second["txids"] == ["z"]
    assert valid_revenue(first["validation"]) == 20
