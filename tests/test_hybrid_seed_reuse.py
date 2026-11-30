"""Seed reuse is accepted only when the supplied ids already validate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hybrid_optimizer import select_hybrid_repair
from scripts.hybrid_seed_reuse_ablation import OUTPUT, PROTECTED, refuse_protected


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
        _tx("parent", 10, 20, [{"kind": "coinbase"}]),
        _tx("child", 40, 20, [{"kind": "parent", "txid": "parent", "vout": 0}]),
    ])


def _run(seed):
    return select_hybrid_repair(
        _frame(),
        {"column": "vsize_vb", "unit": "vB", "limit": 100},
        {"parent": 1.0, "child": 2.0},
        model={"active_version": "test"},
        seed_txids=seed,
        engine="cached",
        adaptive=False,
        trace_memory=False,
        limits={"max_iterations": 2, "max_candidates": 4, "time_limit_seconds": 5.0},
    )


def test_a_valid_seed_skips_greedy_construction_and_stays_non_optimal():
    result = _run(["parent", "child"])
    assert result["seed_source"] == "provided_ai_selection"
    assert result["runtime"]["seed_reused"] is True
    assert "eligibility_seconds" not in result["runtime"]
    assert result["validation"]["status"] == "pass"
    assert result["validation"]["consensus_validation"] is False
    assert result["optimal"] is False
    assert result["txids"].index("parent") < result["txids"].index("child")


def test_an_invalid_seed_falls_back_and_still_validates():
    result = _run(["missing-txid"])
    assert result["seed_source"] == "dependency_ml"
    assert result["runtime"]["seed_reused"] is True
    assert "eligibility_seconds" in result["runtime"]
    assert result["validation"]["status"] == "pass"
    assert result["optimal"] is False


def test_a_zero_time_limit_on_a_reused_seed_is_recorded():
    result = select_hybrid_repair(
        _frame(),
        {"column": "vsize_vb", "unit": "vB", "limit": 100},
        {"parent": 1.0, "child": 2.0},
        model={"active_version": "test"},
        seed_txids=["parent", "child"],
        engine="cached",
        adaptive=False,
        trace_memory=False,
        limits={"max_iterations": 4, "max_candidates": 4, "time_limit_seconds": 0.0},
    )
    assert result["seed_source"] == "provided_ai_selection"
    assert result["repair"]["stopped_reason"] == "time_limit"
    assert result["validation"]["status"] == "pass"
    assert result["optimal"] is False


def test_the_ablation_directory_is_not_an_existing_result_directory():
    assert OUTPUT.name == "hybrid_seed_reuse_ablation"
    refuse_protected(OUTPUT)
    for protected in PROTECTED:
        try:
            refuse_protected(protected)
        except RuntimeError:
            continue
        raise AssertionError(protected)
    assert not any(path.name == OUTPUT.name for path in PROTECTED)
    assert Path("experiment_outputs/hybrid_wallclock_scalability").name != OUTPUT.name
