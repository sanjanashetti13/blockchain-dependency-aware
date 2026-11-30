"""Prototype checks for a candidate transaction list.

This is not Bitcoin consensus validation and not a full node. It checks the
candidate against the frozen snapshot's stored inputs, fees, and capacity.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from data_contract import fee_measurement, size_measurement
from dependency_graph import _vout_index


def _outpoints(refs: Any) -> list[tuple[str, int]]:
    if not isinstance(refs, list):
        return []
    found = []
    for ref in refs:
        if not isinstance(ref, dict) or ref.get("kind") != "parent" or not ref.get("txid"):
            continue
        vout = _vout_index(ref.get("vout"))
        if vout is None:
            continue
        found.append((str(ref["txid"]), vout))
    return found


def validate_candidate(
    frame: pd.DataFrame,
    txids: list[str],
    capacity: dict[str, Any],
    graph: dict[str, Any],
    rows: Optional[dict[str, dict[str, Any]]] = None,
    nodes: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    if rows is None:
        rows = {}
        if isinstance(frame, pd.DataFrame) and not frame.empty and "txid" in frame.columns:
            columns = [column for column in ("txid", "fee", "size", "vsize_vb", "vsize_reliable", "input_refs") if column in frame.columns]
            for record in frame.loc[:, columns].to_dict(orient="records"):
                rows[str(record.get("txid"))] = record
    if nodes is None:
        nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    order = [str(txid) for txid in txids]
    position = {txid: index for index, txid in enumerate(order)}
    duplicates = len(order) - len(position)
    missing = [txid for txid in position if txid not in rows]
    ancestor_required = 0
    ancestor_present = 0
    order_violations = []
    undetermined = []
    spent: dict[tuple[str, int], str] = {}
    conflicts = []
    size_total = 0.0
    size_reliable = True
    fees = []
    fee_reliable = True
    for txid in position:
        node = nodes.get(txid) or {}
        if node.get("input_status") == "unavailable":
            undetermined.append(txid)
        for parent in node.get("parents") or []:
            if parent.get("role") != "in_snapshot":
                continue
            parent_id = str(parent.get("txid") or "")
            ancestor_required += 1
            if parent_id in position:
                ancestor_present += 1
                if position[parent_id] > position[txid]:
                    order_violations.append({"txid": txid, "parent_txid": parent_id})
            else:
                order_violations.append({"txid": txid, "parent_txid": parent_id, "missing": True})
        for outpoint in _outpoints(rows.get(txid, {}).get("input_refs")):
            previous = spent.get(outpoint)
            if previous is not None:
                conflicts.append({
                    "prev_txid": outpoint[0],
                    "vout": outpoint[1],
                    "txids": [previous, txid],
                    "repeated_within_transaction": previous == txid,
                })
            else:
                spent[outpoint] = txid
        measured = size_measurement(rows.get(txid, {}), capacity)
        if not measured["size_reliable"] or measured["size"] is None:
            size_reliable = False
        else:
            size_total += float(measured["size"])
        fee = fee_measurement(rows.get(txid, {}))
        if not fee["fee_reliable"] or fee["fee_satoshis"] is None:
            fee_reliable = False
        else:
            fees.append(float(fee["fee_satoshis"]))
    limit = float(capacity.get("limit") or 0)
    within_capacity = size_reliable and size_total <= limit + 1e-9
    ancestor_rate = None if ancestor_required == 0 else ancestor_present / ancestor_required
    passed = (
        not duplicates
        and not missing
        and not order_violations
        and not conflicts
        and within_capacity
        and not undetermined
        and fee_reliable
    )
    status = "pass" if passed else "fail"
    if not position:
        status = "empty"
    return {
        "label": "prototype_candidate_check",
        "consensus_validation": False,
        "bitcoin_consensus_validation": "NOT_PERFORMED",
        "status": status,
        "duplicate_count": duplicates,
        "missing_from_snapshot": missing,
        "ancestor_inclusion_rate": ancestor_rate,
        "dependency_order_valid": not order_violations and not missing,
        "order_violations": order_violations,
        "conflict_free": not conflicts,
        "conflicts": conflicts,
        "within_capacity": within_capacity,
        "capacity_limit": limit,
        "capacity_unit": capacity.get("unit"),
        "total_size": size_total if size_reliable else None,
        "size_reliable": size_reliable,
        "total_fee_satoshis": float(sum(fees)) if fee_reliable and position else None,
        "total_fee_reliable": fee_reliable and bool(position),
        "undetermined_dependency_txids": undetermined,
        "incomplete_coverage_disclosed": bool(undetermined) or any(
            (nodes.get(txid) or {}).get("input_status") not in {None, "in_snapshot", "coinbase", "no_parents", "confirmed"}
            for txid in position
        ),
        "prototype_checks": [
            "transaction uniqueness",
            "membership in the frozen snapshot",
            "known in-snapshot parent inclusion and order",
            "known outpoint conflict checks",
            "capacity against the project vB limit",
            "fee and virtual-size accounting reliability",
            "undetermined-dependency disclosure for unavailable inputs",
        ],
        "bitcoin_consensus_checks_not_performed": [
            "script and signature validity",
            "UTXO availability against the Bitcoin chain tip",
            "full double-spend / consensus mempool policy",
            "Bitcoin block weight and consensus block assembly rules",
            "submission to Bitcoin Core or another consensus node",
        ],
        "candidate_kind": "simulated_block_candidate",
    }
