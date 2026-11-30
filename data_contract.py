"""Meanings of the fields a frozen snapshot actually stores.

These notes describe this prototype's columns. They are not a claim that every
live row is a verified Bitcoin consensus measurement.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

GRAPH_VERSION = "snapshot-input-refs-1"

FIELD_MEANINGS: dict[str, str] = {
    "txid": "Transaction identifier from the source object. It is the node id. Duplicate ids are a data-quality issue.",
    "fee": "Source-reported transaction fee in satoshis when the source provided one. A missing fee stays missing. Ingest may have stored 0 when the source omitted fee; a stored 0 is not proof of a measured zero-fee transaction.",
    "fee_rate": "Computed ratio stored on the row. It is fee divided by vsize or by serialized size, depending on fee_rate_basis. It is not itself a fee total.",
    "size": "A size number used by the legacy path. It may be virtual size or serialized size. It is not automatically virtual size.",
    "vsize": "Copy of the size number taken at ingest. Not automatically virtual size.",
    "vsize_vb": "Virtual size in vbytes only when vsize_reliable is true. Otherwise it is absent or not a verified vbyte measurement.",
    "weight": "Consensus weight when weight_from_api is true. Otherwise it may be synthesized as size times 4 and must not be treated as a measured weight.",
    "input_refs": "Parsed inputs copied from vin or inputs on the source object. A missing list means the inputs are unknown. An empty list means the source provided no inputs.",
    "found_at": "First-seen time when the source or transaction-times lookup provided one. Bootstrap rows may instead carry the ingest time.",
    "captured_at": "UTC time when this process froze the snapshot. It is not found_at and not a block time.",
    "input_confirmation": "confirmed is true only when the stored input already says so. A provider mempool txid index records membership at response time. Absence from that index is not confirmation, because the transaction may have been mined, evicted, replaced, or never accepted by that provider.",
}


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def fee_measurement(row: dict[str, Any]) -> dict[str, Any]:
    if "fee" not in row or row.get("fee") is None:
        return {"fee_satoshis": None, "fee_reliable": False, "fee_note": "Fee is absent."}
    number = _number(row.get("fee"))
    if number is None:
        return {"fee_satoshis": None, "fee_reliable": False, "fee_note": "Fee is not a finite number."}
    if number < 0:
        return {"fee_satoshis": None, "fee_reliable": False, "fee_note": "Fee is negative."}
    note = None
    if number == 0:
        note = "Stored fee is 0. Ingest can write 0 when the source omitted the fee, so this is not treated as a verified zero-fee measurement."
    return {"fee_satoshis": number, "fee_reliable": number > 0, "fee_note": note}


def size_measurement(row: dict[str, Any], capacity: dict[str, Any]) -> dict[str, Any]:
    column = str(capacity.get("column") or "size")
    unit = str(capacity.get("unit") or "legacy_size")
    if unit == "vB":
        if row.get("vsize_reliable") is not True:
            return {
                "size": None,
                "size_reliable": False,
                "size_unit": "vB",
                "size_note": "Virtual size was requested, but this row is not marked vsize_reliable.",
            }
        number = _number(row.get("vsize_vb"))
        if number is None or number <= 0:
            return {
                "size": None,
                "size_reliable": False,
                "size_unit": "vB",
                "size_note": "vsize_vb is missing or not positive.",
            }
        return {"size": number, "size_reliable": True, "size_unit": "vB", "size_note": None}
    number = _number(row.get(column))
    if number is None or number <= 0:
        return {
            "size": None,
            "size_reliable": False,
            "size_unit": unit,
            "size_note": f"{column} is missing or not positive. It was not replaced with zero.",
        }
    return {
        "size": number,
        "size_reliable": True,
        "size_unit": unit,
        "size_note": "Capacity uses the legacy size column, not a verified vbyte measurement.",
    }


def dependency_data_coverage(frame: pd.DataFrame, graph: dict[str, Any]) -> dict[str, Any]:
    """Split snapshot rows into complete, partial, and unavailable dependency data.

    Complete means the input list is present, every input is coinbase or a
    parent with an integer output index that is either in this snapshot or
    marked confirmed on that input, and the same is true for every in-snapshot
    ancestor. An empty list is complete. A missing list is unavailable.
    """
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    issues = graph.get("issues") or []
    cycle_members = {txid for issue in issues if issue.get("type") == "cycle" for txid in issue.get("txids") or []}
    malformed = {issue.get("txid") for issue in issues if issue.get("type") == "malformed_input"}
    status: dict[str, str] = {}

    def classify(txid: str, stack: tuple[str, ...]) -> str:
        if txid in status:
            return status[txid]
        if txid in stack or txid in cycle_members:
            status[txid] = "partial"
            return "partial"
        node = nodes.get(txid)
        if node is None or node.get("input_status") == "unavailable":
            status[txid] = "unavailable"
            return "unavailable"
        parents = list(node.get("parents") or [])
        if txid in malformed:
            status[txid] = "partial"
            return "partial"
        for parent in parents:
            role = parent.get("role")
            if role == "unresolved":
                status[txid] = "partial"
                return "partial"
            if role == "in_snapshot":
                parent_id = str(parent.get("txid") or "")
                if classify(parent_id, stack + (txid,)) != "complete":
                    status[txid] = "partial"
                    return "partial"
        status[txid] = "complete"
        return "complete"

    for txid in nodes:
        classify(txid, ())
    counts = {"complete": 0, "partial": 0, "unavailable": 0}
    for value in status.values():
        counts[value] = counts.get(value, 0) + 1
    excluded = [txid for txid, value in status.items() if value != "complete"]
    reliable = counts["complete"] > 0
    index = {}
    if isinstance(frame, pd.DataFrame):
        stored = getattr(frame, "attrs", {}).get("provider_mempool_index")
        if isinstance(stored, dict):
            index = stored
    index_status = str(index.get("status") or ("available" if index.get("captured") else "unavailable"))
    unresolved = int((graph.get("coverage") or {}).get("unresolved_references") or 0)
    limitation = _coverage_limitation(index, index_status, unresolved, reliable, counts)
    attempts = index.get("attempts") if isinstance(index.get("attempts"), list) else []
    return {
        "graph_version": GRAPH_VERSION,
        "total_transactions": len(nodes),
        "transactions_with_complete_inputs": counts["complete"],
        "transactions_with_partial_inputs": counts["partial"],
        "transactions_with_unavailable_inputs": counts["unavailable"],
        "known_parent_child_edges": int((graph.get("coverage") or {}).get("dependency_edges") or 0),
        "unresolved_references": int((graph.get("coverage") or {}).get("unresolved_references") or 0),
        "conflict_groups": int((graph.get("coverage") or {}).get("conflict_groups") or 0),
        "transactions_excluded_from_reliable_selection": excluded,
        "reliable_dependency_selection_possible": reliable,
        "provider_mempool_index": {
            "status": index_status,
            "captured": index_status == "available" and bool(index.get("captured")),
            "count": index.get("count"),
            "parents_marked_confirmed": index.get("parents_marked_confirmed"),
            "basis": index.get("basis"),
            "reason": index.get("reason"),
            "url": index.get("url"),
            "http_status": index.get("http_status"),
            "response_bytes": index.get("response_bytes"),
            "duration_seconds": index.get("duration_seconds"),
            "requested_at": index.get("requested_at"),
            "completed_at": index.get("completed_at"),
            "snapshot_copied_at": index.get("snapshot_copied_at"),
            "lag_seconds": index.get("lag_seconds"),
            "attempts": attempts,
            "snapshot_txids_in_index": index.get("snapshot_txids_in_index"),
            "snapshot_txids_absent_from_index": index.get("snapshot_txids_absent_from_index"),
            "external_parents_still_in_index": index.get("external_parents_still_in_index"),
            "external_parents_absent_from_index": index.get("external_parents_absent_from_index"),
            "source_confirmed_external_parents": index.get("source_confirmed_external_parents"),
            "note": index.get("note"),
            "confirmation_lookups": index.get("confirmation_lookups"),
        },
        "limitation": limitation,
        "input_status_by_txid": status,
        "field_meanings": FIELD_MEANINGS,
    }


def _coverage_limitation(
    index: dict[str, Any],
    index_status: str,
    unresolved: int,
    reliable: bool,
    counts: dict[str, int],
) -> Optional[str]:
    """Explain coverage without treating a missing index as an empty mempool."""
    if not reliable:
        sentences = [
            "No transaction has complete dependency information.",
            f"{unresolved} parent references are unresolved.",
            "A parent missing from this snapshot is not treated as confirmed.",
        ]
        if index_status == "failed":
            sentences.append(str(index.get("reason") or "The provider mempool index request failed."))
            sentences.append("That failure is not treated as an empty mempool.")
        elif index_status == "unavailable":
            sentences.append(str(index.get("reason") or "No provider mempool transaction index was available at freeze time."))
        else:
            sentences.append(
                f"The provider mempool index was retrieved ({index.get('count')} ids)."
            )
            lag = index.get("lag_seconds")
            if isinstance(lag, (int, float)):
                sentences.append(
                    f"The index response completed {lag} seconds after the snapshot copy, so the two are not one instant."
                )
            sentences.append(
                "That list is mempool membership only. A parent absent from it may have been mined, evicted, "
                "replaced, or never seen by that provider, so it stays unresolved unless the stored input already says it is confirmed."
            )
        lookups = index.get("confirmation_lookups") if isinstance(index.get("confirmation_lookups"), dict) else None
        if lookups:
            sentences.append(
                f"GET /tx/{{txid}}/status checked {lookups.get('checked')} of {lookups.get('parents_considered')} external parents "
                f"absent from the provider index (limit {lookups.get('limit')}). "
                f"{lookups.get('confirmed')} were confirmed, {lookups.get('unconfirmed')} were not, "
                f"and {lookups.get('inconclusive')} were inconclusive. "
                f"{lookups.get('skipped')} were not checked."
            )
        sentences.append("Dependency-aware construction stays disabled until an eligible subset has complete ancestor information.")
        return " ".join(sentences)
    if counts["partial"] or counts["unavailable"]:
        return (
            f"{counts['complete']} transactions have complete ancestor information and can be selected. "
            f"{counts['partial']} partial and {counts['unavailable']} unavailable transactions stay excluded. "
            "This is not an optimal selection over the whole snapshot."
        )
    return None


def annotate_graph(
    graph: dict[str, Any],
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    captured_at: Optional[str],
) -> dict[str, Any]:
    """Add measurement fields to a graph copy. Does not modify the frame."""
    annotated = dict(graph)
    rows: dict[str, dict[str, Any]] = {}
    if isinstance(frame, pd.DataFrame) and not frame.empty and "txid" in frame.columns:
        needed = [column for column in ("txid", "fee", "size", "vsize_vb", "vsize_reliable") if column in frame.columns]
        for record in frame.loc[:, needed].to_dict(orient="records"):
            rows[str(record.get("txid"))] = record
    nodes = []
    for node in graph.get("nodes") or []:
        row = rows.get(node["txid"], {})
        fee = fee_measurement(row)
        size = size_measurement(row, capacity)
        fee_rate = None
        if fee["fee_reliable"] and size["size_reliable"] and size["size_unit"] == "vB" and size["size"]:
            fee_rate = fee["fee_satoshis"] / size["size"]
        updated = dict(node)
        updated.update(fee)
        updated.update(size)
        updated["fee_rate_sat_per_vb"] = fee_rate
        nodes.append(updated)
    annotated["nodes"] = nodes
    annotated["captured_at"] = captured_at
    annotated["capacity_limit"] = capacity.get("limit")
    annotated["capacity_unit"] = capacity.get("unit")
    annotated["data_coverage"] = dependency_data_coverage(frame, graph)
    annotated["scope"] = graph.get("scope")
    return annotated
