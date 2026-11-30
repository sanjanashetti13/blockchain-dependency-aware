"""Authoritative parent-status lookups. These tests do not call the network."""

from __future__ import annotations

import pandas as pd

from dependency_graph import build_dependency_graph
from live_mempool import lookup_transaction_statuses
from snapshot_contract import apply_verified_confirmations, dependency_report, parents_needing_confirmation


def _frame() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "txid": "spender",
            "fee": 100,
            "fee_rate": 1,
            "size": 100,
            "vsize_vb": 100,
            "vsize_reliable": True,
            "input_refs": [
                {"kind": "parent", "txid": "mined", "vout": 0, "confirmed": False},
                {"kind": "parent", "txid": "still-open", "vout": 1, "confirmed": False},
                {"kind": "parent", "txid": "in-pool", "vout": 0, "confirmed": False},
            ],
        },
        {
            "txid": "in-pool",
            "fee": 50,
            "fee_rate": 1,
            "size": 80,
            "vsize_vb": 80,
            "vsize_reliable": True,
            "input_refs": [{"kind": "coinbase"}],
        },
    ])


def test_only_a_boolean_confirmed_status_marks_a_parent():
    frame = _frame()
    considered = parents_needing_confirmation(frame, {"spender", "in-pool"})
    assert considered == ["mined", "still-open"]

    def fetch(txid: str) -> dict:
        if txid == "mined":
            return {"status_code": 200, "payload": {"confirmed": True, "block_height": 800000}, "error": None}
        if txid == "still-open":
            return {"status_code": 200, "payload": {"confirmed": False}, "error": None}
        return {"status_code": 200, "payload": {"confirmed": "yes"}, "error": None}

    lookups = lookup_transaction_statuses(considered, fetch=fetch, workers=1, limit=10, budget_seconds=5)
    assert lookups["confirmed"] == 1
    assert lookups["unconfirmed"] == 1
    applied = apply_verified_confirmations(frame, lookups)
    assert applied["parents_marked_confirmed"] == 1
    mined = frame.iloc[0]["input_refs"][0]
    assert mined["confirmed"] is True
    assert mined["confirmation_basis"] == "provider_tx_status"
    assert mined["confirmation_block_height"] == 800000
    assert frame.iloc[0]["input_refs"][1]["confirmed"] is False
    _meta, classified = dependency_report(frame)
    roles = {parent.get("txid"): parent.get("role") for parent in classified["spender"]["parents"]}
    assert roles["mined"] == "confirmed"
    assert roles["still-open"] == "unresolved"
    assert roles["in-pool"] == "in_snapshot"
    graph = build_dependency_graph(frame)
    assert graph["nodes"]


def test_malformed_status_timeout_and_rate_limit_leave_parents_unresolved():
    calls: list[str] = []

    def fetch(txid: str) -> dict:
        calls.append(txid)
        if txid == "bad":
            return {"status_code": 200, "payload": {"confirmed": "true"}, "error": None}
        if txid == "slow":
            raise TimeoutError("timed out")
        return {"status_code": 429, "payload": {"message": "slow down"}, "error": "HTTP 429"}

    lookups = lookup_transaction_statuses(
        ["bad", "slow", "later", "after"],
        fetch=fetch,
        workers=1,
        limit=10,
        budget_seconds=5,
    )
    assert calls == ["bad", "slow", "later"]
    assert lookups["stopped_reason"] == "rate_limited"
    assert lookups["results"]["bad"]["inconclusive"] is True
    assert lookups["results"]["slow"]["inconclusive"] is True
    assert lookups["skipped"] == 1
    frame = pd.DataFrame([{
        "txid": "child",
        "input_refs": [{"kind": "parent", "txid": "bad", "vout": 0, "confirmed": False}],
    }])
    apply_verified_confirmations(frame, lookups)
    assert frame.iloc[0]["input_refs"][0]["confirmed"] is False


def test_lookup_limit_is_enforced_in_sorted_order():
    calls: list[str] = []

    def fetch(txid: str) -> dict:
        calls.append(txid)
        return {"status_code": 200, "payload": {"confirmed": False}, "error": None}

    lookups = lookup_transaction_statuses(["c", "a", "b"], fetch=fetch, workers=1, limit=1, budget_seconds=5)
    assert calls == ["c"]
    assert lookups["checked"] == 1
    assert lookups["skipped"] == 2
