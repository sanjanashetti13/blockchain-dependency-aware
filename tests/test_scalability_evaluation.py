"""Scalability artifacts keep real snapshots separate from synthetic stress."""

from __future__ import annotations

import json

from scalability_evaluation import OUTPUT_PATH
from strategy_comparison import _fingerprint, valid_revenue
from synthetic_mempool import generate_synthetic_mempool


def test_saved_evaluation_separates_sources_and_credits_only_valid_fees():
    saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    assert saved["parquet"]["simultaneous_mempool"] is False
    assert saved["historical_sql"]["simultaneous_mempool"] is False
    assert saved["realistic_simultaneous_snapshot_available"] is True
    assert saved["sipa_snapshots"]
    for snapshot in saved["sipa_snapshots"]:
        assert snapshot["role"] == "sipa_simultaneous_mempool_snapshot"
        assert snapshot["capacity_vb"] == 1_000_000
        exact = next(item for item in snapshot["methods"] if item["method"] == "pathwidth_exact")
        assert exact["optimal"] is False
        assert exact["valid_fee_satoshis"] is None
        for method in snapshot["methods"]:
            if method["validation_status"] != "pass":
                assert method["valid_fee_satoshis"] is None
            elif method["kind"] == "exact":
                assert method["exactness"] == "exact"
    for snapshot in saved["synthetic_stress"]:
        assert snapshot["role"] == "synthetic_stress"
        exact = next(item for item in snapshot["methods"] if item["method"] == "pathwidth_exact")
        assert exact["exactness"] == "unsupported"
        assert exact["valid_fee_satoshis"] is None
    failed = {"status": "fail", "total_fee_reliable": True, "total_fee_satoshis": 10}
    assert valid_revenue(failed) is None
    frame, _truth = generate_synthetic_mempool(4, 15, capacity_vb=1000, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)
    assert _fingerprint(frame) == _fingerprint(frame.copy())
