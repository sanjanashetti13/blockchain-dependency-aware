"""Prototype-validation labels for each builder. Miner and Optimized are not changed."""

from __future__ import annotations

import pandas as pd

from block_builder import build_miner_block
from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from dck_pathwidth import select_pathwidth_exact


def _tx(txid, fee, vsize, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / vsize,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _frame():
    return pd.DataFrame([
        _tx("parent", 10, 40, [{"kind": "coinbase"}]),
        _tx("cheap", 30, 40, [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]),
        _tx("dear", 80, 40, [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]),
        _tx("other", 50, 40, [{"kind": "coinbase"}]),
    ])


def _capacity():
    return {"column": "vsize_vb", "unit": "vB", "limit": 120}


def test_dependency_aware_builders_pass_and_miner_can_fail_the_same_rules():
    frame = _frame()
    graph = build_dependency_graph(frame)
    capacity = _capacity()
    fee = select_dependency_fee_rate(frame, capacity, graph=graph)
    exact = select_pathwidth_exact(frame, capacity, graph=graph)
    miner = build_miner_block(frame, fee_col="fee_rate", size_col="vsize_vb", block_size_limit=120)
    fee_check = validate_candidate(frame, fee["txids"], capacity, graph)
    exact_check = validate_candidate(frame, exact["txids"], capacity, graph)
    miner_check = validate_candidate(frame, [str(item) for item in miner["txid"].tolist()], capacity, graph)
    assert fee["optimal"] is False
    assert fee_check["status"] == "pass"
    assert exact["optimal"] is True
    assert exact_check["status"] == "pass"
    assert exact_check["conflict_free"] is True
    assert miner_check["consensus_validation"] is False
    # Both children spend parent output 0. A fee-rate fill can select that conflict.
    assert miner_check["status"] == "fail"
    assert miner_check["conflict_free"] is False
