"""Input references survive ingestion and freeze, and do not change the builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from block_builder import build_ai_block, build_miner_block
from comparison_cycle import resolve_capacity
from config import MODEL_FEATURES
from feature_engineering import generate_live_features
from live_hub import get_hub
from live_mempool import (
    RollingMempoolState,
    _enrich_transaction,
    normalize_live_transactions,
)
from optimizer import optimize_miner_with_ranker
from snapshot_contract import (
    annotate_provider_mempool_index,
    dependency_report,
    detach_frame,
    input_refs_from_source,
)


def _row(txid: str, **extra) -> dict:
    row = {
        "txid": txid,
        "fee": 200.0,
        "fee_rate": 2.0,
        "size": 100.0,
        "weight": 400.0,
        "found_at": "2026-01-01T00:00:00+00:00",
        "vsize_vb": 100.0,
        "vsize_reliable": True,
        "fee_rate_basis": "sat_per_vb",
    }
    row.update(extra)
    return row


class _Ranker:
    def predict(self, frame):
        return np.arange(len(frame), dtype=float)


def test_full_tx_response_keeps_outpoints_through_freeze(monkeypatch: pytest.MonkeyPatch):
    def _tx(path: str, **_kwargs):
        assert path == "/tx/child"
        return {
            "txid": "child",
            "fee": 300,
            "size": 180,
            "vsize": 100,
            "weight": 400,
            "vin": [
                {"txid": "parent-1", "vout": 1},
                {"is_coinbase": True},
                {"txid": "absent-parent", "vout": 0},
            ],
        }

    monkeypatch.setattr("live_mempool._get_json", _tx)
    enriched = _enrich_transaction("child", {"value": 9})
    assert enriched["size"] == 180
    assert enriched["vsize"] == 100
    assert enriched["weight"] == 400
    assert enriched["input_refs"][0] == {
        "kind": "parent",
        "txid": "parent-1",
        "confirmed": False,
        "vout": 1,
    }
    assert enriched["input_refs"][1] == {"kind": "coinbase"}
    assert enriched["input_refs"][2]["confirmed"] is False

    enriched["found_at"] = "2026-01-01T00:00:00+00:00"
    bare = _row("no-inputs")
    normalized = normalize_live_transactions([enriched, bare])
    assert list(normalized["txid"]) == ["child", "no-inputs"]

    state = RollingMempoolState()
    state.upsert_batch(normalized)
    frozen = detach_frame(state.snapshot())
    resolved, capacity = resolve_capacity(frozen, 1_000_000)
    assert capacity["column"] == "vsize_vb"
    assert list(resolved["txid"]) == ["child", "no-inputs"]

    meta, per_txid = dependency_report(resolved)
    child = {item.get("txid"): item["role"] for item in per_txid["child"]["parents"]}
    assert child["parent-1"] == "unresolved"
    assert child["absent-parent"] == "unresolved"
    assert per_txid["child"]["parents"][1]["role"] == "coinbase"
    assert per_txid["no-inputs"]["status"] == "unavailable"
    assert meta["status"] == "partial"
    assert resolved.loc[resolved["txid"] == "child", "input_refs"].iloc[0][0]["vout"] == 1


def test_a_later_summary_does_not_erase_known_inputs():
    state = RollingMempoolState()
    state.upsert_batch(normalize_live_transactions([
        _row(
            "child",
            input_refs=[{"kind": "parent", "txid": "parent-1", "vout": 2, "confirmed": False}],
        )
    ]))
    state.upsert_batch(normalize_live_transactions([_row("child", fee=250.0, fee_rate=2.5)]))
    kept = state.snapshot().iloc[0]
    assert float(kept["fee"]) == 250.0
    assert kept["input_refs"] == [
        {"kind": "parent", "txid": "parent-1", "vout": 2, "confirmed": False}
    ]

    reliable = RollingMempoolState()
    reliable.upsert_batch(normalize_live_transactions([_row("kept")]))
    summary = _row("kept", vsize_reliable=False, vsize_vb=None, fee_rate_basis="sat_per_serialized_byte")
    summary["input_refs"] = [{"kind": "parent", "txid": "parent-2", "vout": 0, "confirmed": False}]
    reliable.upsert_batch(normalize_live_transactions([summary]))
    kept_size = reliable.snapshot().iloc[0]
    assert bool(kept_size["vsize_reliable"]) is True
    assert kept_size["input_refs"][0]["txid"] == "parent-2"


def test_rows_without_inputs_stay_unavailable():
    state = RollingMempoolState()
    state.upsert_batch(normalize_live_transactions([_row("plain")]))
    frame = detach_frame(state.snapshot())
    assert "input_refs" not in frame.columns
    meta, per_txid = dependency_report(frame)
    assert meta["status"] == "unavailable"
    assert per_txid == {}


def test_freeze_stores_the_same_input_refs():
    from api_server import app
    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    state = get_hub().state
    with state._lock:
        state._transactions.clear()
    state.upsert_batch(normalize_live_transactions([
        _row(
            "child",
            input_refs=[{"kind": "parent", "txid": "outside", "vout": 4, "confirmed": False}],
        ),
        _row("plain", fee_rate=1.0),
    ]))
    with TestClient(app) as client:
        response = client.post("/api/freeze")
    assert response.status_code == 200
    snapshot_id = response.json()["snapshot_id"]
    stored = api_server._snapshots[snapshot_id]["frame"]
    child = stored.loc[stored["txid"] == "child"].iloc[0]
    assert child["input_refs"] == [
        {"kind": "parent", "txid": "outside", "vout": 4, "confirmed": False}
    ]
    _meta, per_txid = dependency_report(stored)
    assert per_txid["child"]["parents"][0]["role"] == "unresolved"
    assert per_txid["plain"]["status"] == "unavailable"
    assert len(stored) == 2
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    with state._lock:
        state._transactions.clear()


def test_builders_keep_the_same_transactions_when_inputs_are_present():
    plain = pd.DataFrame([
        _row("a", fee_rate=5.0, size=100.0),
        _row("b", fee_rate=4.0, size=120.0),
        _row("c", fee_rate=3.0, size=80.0),
        _row("d", fee_rate=1.0, size=90.0),
    ])
    with_refs = plain.copy()
    with_refs["input_refs"] = [
        [{"kind": "parent", "txid": "missing", "vout": 0, "confirmed": False}],
        [{"kind": "coinbase"}],
        None,
        [{"kind": "unresolved"}],
    ]
    engineered = generate_live_features(with_refs)
    assert list(engineered["txid"]) == list(with_refs["txid"])
    assert "input_refs" not in engineered.columns

    limit = 1_000_000
    miner_plain = build_miner_block(plain, size_col="size", block_size_limit=limit)
    miner_refs = build_miner_block(with_refs, size_col="size", block_size_limit=limit)
    assert list(miner_refs["txid"]) == list(miner_plain["txid"])

    ai_plain = build_ai_block(plain, _Ranker(), MODEL_FEATURES, size_col="size", block_size_limit=limit)
    ai_refs = build_ai_block(with_refs, _Ranker(), MODEL_FEATURES, size_col="size", block_size_limit=limit)
    assert list(ai_refs["txid"]) == list(ai_plain["txid"])
    assert list(ai_refs.attrs["scored_pool"]["txid"]) == list(plain["txid"])

    featured = generate_live_features(plain)
    featured["rank_score"] = 0.4
    featured["predicted_waittime"] = 5.0
    featured_refs = featured.copy()
    featured_refs["input_refs"] = with_refs["input_refs"].tolist()
    for block in (miner_plain, miner_refs):
        block["rank_score"] = 0.4
        block["fee_per_weight"] = 0.01
        block["predicted_waittime"] = 5.0
    optimized_plain = optimize_miner_with_ranker(
        miner_plain,
        featured,
        _Ranker(),
        MODEL_FEATURES,
        block_size_limit=limit,
        size_col="size",
        removal_rate=0.1,
        reuse_existing_scores=True,
    )
    optimized_refs = optimize_miner_with_ranker(
        miner_refs,
        featured_refs,
        _Ranker(),
        MODEL_FEATURES,
        block_size_limit=limit,
        size_col="size",
        removal_rate=0.1,
        reuse_existing_scores=True,
    )
    assert list(optimized_refs["txid"]) == list(optimized_plain["txid"])


def test_blockchain_info_parent_hash_is_kept_and_a_hashless_input_stays_unresolved():
    parsed = input_refs_from_source({"inputs": [{"prev_out": {"hash": "abc", "n": 2}}]})
    assert parsed == [{"kind": "parent", "txid": "abc", "vout": 2, "confirmed": False}]
    missing = input_refs_from_source({"inputs": [{"prev_out": {"n": 0, "value": 1}}]})
    assert missing == [{"kind": "unresolved"}]


def test_a_later_unidentified_input_list_does_not_replace_identified_parents():
    state = RollingMempoolState()
    state.upsert_batch(normalize_live_transactions([
        _row("child", input_refs=[{"kind": "parent", "txid": "parent-1", "vout": 2, "confirmed": False}])
    ]))
    state.upsert_batch(normalize_live_transactions([
        _row("child", fee=300.0, fee_rate=3.0, input_refs=[{"kind": "unresolved"}, {"kind": "unresolved"}])
    ]))
    kept = state.snapshot().iloc[0]
    assert float(kept["fee"]) == 300.0
    assert kept["input_refs"] == [{"kind": "parent", "txid": "parent-1", "vout": 2, "confirmed": False}]


def test_provider_index_does_not_confirm_a_parent_merely_because_it_is_absent():
    frame = pd.DataFrame([
        _row("spender", input_refs=[{"kind": "parent", "txid": "outside", "vout": 1, "confirmed": False}]),
        _row("needs-parent", input_refs=[{"kind": "parent", "txid": "still-unconfirmed", "vout": 0, "confirmed": False}]),
        _row("not-in-index", input_refs=[{"kind": "parent", "txid": "outside", "vout": 1, "confirmed": False}]),
        _row("verified", input_refs=[{"kind": "parent", "txid": "mined", "vout": 0, "confirmed": True}]),
        _row("child", input_refs=[{"kind": "parent", "txid": "spender", "vout": 0, "confirmed": False}]),
        _row("partial-row", input_refs=[{"kind": "unresolved"}, {"kind": "parent", "txid": "outside", "vout": 2, "confirmed": False}]),
        _row("blank"),
    ])
    before = frame.loc[frame["txid"] == "spender", "input_refs"].iloc[0]
    report = annotate_provider_mempool_index(
        frame,
        {"spender", "needs-parent", "still-unconfirmed", "child", "partial-row", "verified", "blank"},
    )
    assert report["parents_marked_confirmed"] == 0
    assert report["external_parents_absent_from_index"] == 3
    assert report["external_parents_still_in_index"] == 1
    assert report["source_confirmed_external_parents"] == 1
    assert report["snapshot_txids_absent_from_index"] == 1
    assert frame.loc[frame["txid"] == "spender", "input_refs"].iloc[0] == before
    assert "confirmation_basis" not in frame.loc[frame["txid"] == "spender", "input_refs"].iloc[0][0]
    _meta, classified = dependency_report(frame)
    assert classified["spender"]["parents"][0]["role"] == "unresolved"
    assert classified["needs-parent"]["parents"][0]["role"] == "unresolved"
    assert classified["not-in-index"]["parents"][0]["role"] == "unresolved"
    assert classified["verified"]["parents"][0]["role"] == "confirmed"
    assert classified["child"]["parents"][0]["role"] == "in_snapshot"
    assert classified["partial-row"]["status"] == "unresolved"
    assert classified["blank"]["status"] == "unavailable"
