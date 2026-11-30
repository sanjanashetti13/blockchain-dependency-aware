"""Input recovery and resumable confirmation. These tests do not call the network."""

from __future__ import annotations

import pandas as pd

from live_mempool import enrich_input_bodies, lookup_transaction_statuses
from snapshot_contract import apply_verified_confirmations, txs_needing_input_bodies


def test_missing_input_lists_are_requested_before_partial_rows():
    frame = pd.DataFrame([
        {"txid": "partial", "fee": 10, "input_refs": [{"kind": "unresolved"}]},
        {"txid": "missing", "fee": 10},
    ])
    assert txs_needing_input_bodies(frame) == ["missing", "partial"]


def test_failed_body_fetch_does_not_erase_a_richer_input_list():
    frame = pd.DataFrame([
        {
            "txid": "kept",
            "fee": 40,
            "input_refs": [
                {"kind": "parent", "txid": "parent-a", "vout": 1, "confirmed": False},
                {"kind": "unresolved"},
            ],
        },
        {"txid": "empty", "fee": 10, "input_refs": [{"kind": "unresolved"}]},
    ])

    def fetch(txid: str):
        if txid == "kept":
            raise TimeoutError("timed out")
        if txid == "empty":
            return {"vin": [{"txid": "parent-b", "vout": 0}]}
        return None

    report = enrich_input_bodies(frame, fetch=fetch, workers=1, limit=10, budget_seconds=5)
    assert report["updated"] == 1
    assert report["failed"] == 1
    assert frame.iloc[0]["input_refs"][0]["txid"] == "parent-a"
    assert frame.iloc[0]["fee"] == 40
    assert frame.iloc[1]["input_refs"][0]["txid"] == "parent-b"


def test_http_404_and_cache_do_not_confirm_a_parent(tmp_path):
    cache = tmp_path / "status.json"

    def fetch(txid: str) -> dict:
        if txid == "gone":
            return {"status_code": 404, "payload": None, "error": "HTTP 404"}
        return {"status_code": 200, "payload": {"confirmed": True, "block_height": 10}, "error": None}

    first = lookup_transaction_statuses(
        ["known", "gone"],
        fetch=fetch,
        workers=1,
        limit=10,
        budget_seconds=5,
        persist_path=str(cache),
    )
    assert first["results"]["gone"]["lookup_state"] == "failed"
    assert first["results"]["gone"]["confirmed"] is False
    assert first["results"]["known"]["lookup_state"] == "confirmed"
    calls: list[str] = []

    def fetch_again(txid: str) -> dict:
        calls.append(txid)
        return {"status_code": 200, "payload": {"confirmed": False}, "error": None}

    second = lookup_transaction_statuses(
        ["known", "gone", "next"],
        fetch=fetch_again,
        workers=1,
        limit=1,
        budget_seconds=5,
        persist_path=str(cache),
    )
    assert calls == ["gone"]
    assert second["resolved_from_cache"] == 1
    assert second["pending_after"] == 1
    frame = pd.DataFrame([{
        "txid": "child",
        "input_refs": [
            {"kind": "parent", "txid": "gone", "vout": 0, "confirmed": False},
            {"kind": "parent", "txid": "known", "vout": 1, "confirmed": False},
        ],
    }])
    applied = apply_verified_confirmations(frame, second)
    assert applied["parents_marked_confirmed"] == 1
    assert frame.iloc[0]["input_refs"][0]["confirmed"] is False
    assert frame.iloc[0]["input_refs"][1]["confirmed"] is True
