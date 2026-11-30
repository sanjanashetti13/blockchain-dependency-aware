"""Frozen-snapshot checks and parent references.

Parent ids come only from input records already on the row. A parent that is
absent from the snapshot stays unresolved unless that input already says the
parent is confirmed. Fee, age, order, and absence from a provider mempool
index are not confirmation.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd


def identified_input_count(refs: Any) -> int:
    """How many inputs name a coinbase or a parent transaction id.

    A missing list scores below an empty list. An empty list is a real
    zero-input record. An unresolved object adds nothing.
    """
    if not isinstance(refs, list):
        return -1
    count = 0
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        if ref.get("kind") == "coinbase" or (ref.get("kind") == "parent" and ref.get("txid")):
            count += 1
    return count


def txs_needing_input_bodies(frame: pd.DataFrame) -> list[str]:
    """Transaction ids whose stored inputs are missing or lack a parent id.

    Missing lists come first, then lists that contain an unresolved input.
    This does not call the network.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty or "txid" not in frame.columns:
        return []
    refs_column = frame["input_refs"].tolist() if "input_refs" in frame.columns else [None] * len(frame)
    missing: list[str] = []
    incomplete: list[str] = []
    for txid, refs in zip(frame["txid"].astype(str), refs_column):
        if not isinstance(refs, list):
            missing.append(txid)
            continue
        if _input_list_lacks_parent_id(refs):
            incomplete.append(txid)
    return missing + incomplete


def _input_list_lacks_parent_id(refs: list) -> bool:
    for ref in refs:
        if not isinstance(ref, dict):
            return True
        kind = ref.get("kind")
        if kind == "unresolved":
            return True
        if kind == "parent" and not ref.get("txid"):
            return True
        if kind not in {"coinbase", "parent", "unresolved"}:
            return True
    return False


def inputs_settled(refs: Any) -> bool:
    """True when every stored input is coinbase or a parent with an id and vout.

    An empty list is settled. A missing list, or an input with no parent id,
    still needs a fuller source record.
    """
    if not isinstance(refs, list):
        return False
    if len(refs) == 0:
        return True
    identified = 0
    for ref in refs:
        if not isinstance(ref, dict):
            return False
        if ref.get("kind") == "coinbase":
            identified += 1
            continue
        if ref.get("kind") != "parent" or not ref.get("txid"):
            return False
        vout = ref.get("vout")
        if isinstance(vout, bool) or not isinstance(vout, int):
            return False
        identified += 1
    return identified == len(refs)


PROVIDER_INDEX_NOTE = (
    "GET /mempool/txids lists transaction ids in that provider's mempool when the response was produced. "
    "It is not a confirmation set. A missing id may have been mined, evicted, replaced, or never accepted "
    "by that provider. The response is not an atomic view of the copied snapshot."
)


def annotate_provider_mempool_index(frame: pd.DataFrame, mempool_txids: set[str]) -> dict[str, Any]:
    """Compare one provider mempool id list with this snapshot. Does not edit inputs.

    Membership in the list means the provider still had that transaction when it
    answered. Absence is not confirmation and does not change `confirmed`.
    A parent is confirmed only when the stored input already says so.
    """
    report: dict[str, Any] = {
        "count": len(mempool_txids),
        "parents_marked_confirmed": 0,
        "snapshot_txids_in_index": 0,
        "snapshot_txids_absent_from_index": 0,
        "external_parents_still_in_index": 0,
        "external_parents_absent_from_index": 0,
        "source_confirmed_external_parents": 0,
        "basis": "provider_mempool_membership",
        "confirmation_policy": "index_absence_is_not_confirmation",
        "note": PROVIDER_INDEX_NOTE,
    }
    if not isinstance(frame, pd.DataFrame) or frame.empty or "txid" not in frame.columns:
        return report
    present = set(frame["txid"].astype(str))
    refs_column = frame["input_refs"].tolist() if "input_refs" in frame.columns else [None] * len(frame)
    for txid, refs in zip(frame["txid"].astype(str), refs_column):
        if txid in mempool_txids:
            report["snapshot_txids_in_index"] += 1
        else:
            report["snapshot_txids_absent_from_index"] += 1
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if not isinstance(ref, dict) or ref.get("kind") != "parent" or not ref.get("txid"):
                continue
            parent = str(ref.get("txid"))
            if parent in present:
                continue
            if ref.get("confirmed") is True:
                report["source_confirmed_external_parents"] += 1
                continue
            if parent in mempool_txids:
                report["external_parents_still_in_index"] += 1
            else:
                report["external_parents_absent_from_index"] += 1
    return report


def parents_needing_confirmation(frame: pd.DataFrame, mempool_txids: set[str]) -> list[str]:
    """External parents that are not already confirmed and not in the provider index.

    A parent that is in the provider mempool index was unconfirmed there at
    response time, so it is not sent for a confirmation lookup. Parents that
    are referenced by more inputs come first. Equal counts use txid order, so
    a capped lookup is repeatable for the same snapshot and index.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty or "txid" not in frame.columns or "input_refs" not in frame.columns:
        return []
    present = set(frame["txid"].astype(str))
    counts: dict[str, int] = {}
    for refs in frame["input_refs"].tolist():
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if not isinstance(ref, dict) or ref.get("kind") != "parent" or not ref.get("txid"):
                continue
            if ref.get("confirmed") is True:
                continue
            parent = str(ref.get("txid"))
            if parent in present or parent in mempool_txids:
                continue
            counts[parent] = counts.get(parent, 0) + 1
    # Most-referenced parents first, then txid, so a capped lookup is repeatable
    # and spends its budget on the parents that appear in the most inputs.
    return sorted(counts, key=lambda parent: (-counts[parent], parent))


def apply_verified_confirmations(frame: pd.DataFrame, lookups: dict[str, Any]) -> dict[str, Any]:
    """Mark a parent confirmed only when a status lookup says confirmed is true.

    Inconclusive and unconfirmed lookups leave the stored input unchanged.
    """
    results = lookups.get("results") if isinstance(lookups, dict) else None
    verified = {
        txid
        for txid, item in (results or {}).items()
        if isinstance(item, dict) and item.get("confirmed") is True and not item.get("inconclusive")
    }
    report = {
        "parents_marked_confirmed": 0,
        "confirmation_basis": "provider_tx_status",
        "checked": 0 if not isinstance(lookups, dict) else lookups.get("checked"),
        "skipped": 0 if not isinstance(lookups, dict) else lookups.get("skipped"),
    }
    if not verified or not isinstance(frame, pd.DataFrame) or frame.empty or "input_refs" not in frame.columns:
        return report
    updated: list[Any] = []
    for refs in frame["input_refs"].tolist():
        if not isinstance(refs, list):
            updated.append(refs)
            continue
        rewritten = []
        for ref in refs:
            if not isinstance(ref, dict):
                rewritten.append(ref)
                continue
            parent = str(ref.get("txid") or "")
            if ref.get("kind") == "parent" and parent in verified and ref.get("confirmed") is not True:
                copied = dict(ref)
                copied["confirmed"] = True
                copied["confirmation_basis"] = "provider_tx_status"
                height = (results or {}).get(parent, {}).get("block_height")
                if isinstance(height, int) and not isinstance(height, bool):
                    copied["confirmation_block_height"] = height
                rewritten.append(copied)
                report["parents_marked_confirmed"] += 1
            else:
                rewritten.append(ref)
        updated.append(rewritten)
    frame["input_refs"] = updated
    return report


def detach_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a deep copy that does not share cells with the live pool."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Snapshot provider did not return a table.")
    return frame.copy(deep=True)


def input_refs_from_source(item: dict) -> Optional[list[dict[str, Any]]]:
    """Copy vin/inputs when the source object includes them. No network call."""
    if "vin" in item:
        raw = item.get("vin")
    elif "inputs" in item:
        raw = item.get("inputs")
    else:
        return None
    if not isinstance(raw, list):
        return None
    refs: list[dict[str, Any]] = []
    for vin in raw:
        if not isinstance(vin, dict):
            refs.append({"kind": "unresolved"})
            continue
        if vin.get("is_coinbase") or vin.get("coinbase"):
            refs.append({"kind": "coinbase"})
            continue
        parent = vin.get("txid")
        prevout = vin.get("prevout")
        if not isinstance(prevout, dict) and isinstance(vin.get("prev_out"), dict):
            prevout = vin.get("prev_out")
        vout = vin.get("vout")
        if parent is None and isinstance(prevout, dict):
            parent = prevout.get("txid") or prevout.get("hash")
            if vout is None:
                vout = prevout.get("vout")
            if vout is None:
                vout = prevout.get("n")
        confirmed = vin.get("confirmed") is True or vin.get("parent_status") == "confirmed"
        if parent:
            ref: dict[str, Any] = {"kind": "parent", "txid": str(parent), "confirmed": bool(confirmed)}
            if vout is not None:
                ref["vout"] = vout
            refs.append(ref)
        else:
            refs.append({"kind": "unresolved"})
    return refs


def schema_report(frame: pd.DataFrame) -> dict[str, Any]:
    """Describe critical fields without filling any of them in."""
    if not isinstance(frame, pd.DataFrame):
        return {"status": "malformed", "missing_critical": ["table"], "columns": [], "fee_missing": None}
    columns = [str(column) for column in frame.columns]
    if frame.empty:
        return {
            "status": "empty",
            "missing_critical": [],
            "columns": columns,
            "fee_missing": 0,
            "size_field": None,
        }
    missing = [name for name in ("txid", "fee_rate") if name not in frame.columns]
    if "size" not in frame.columns and "vsize_vb" not in frame.columns:
        missing.append("size")
    fee_missing = None
    if "fee" in frame.columns:
        fee_missing = int(pd.to_numeric(frame["fee"], errors="coerce").isna().sum())
    else:
        fee_missing = int(len(frame))
    status = "malformed" if missing else "partial" if fee_missing else "complete"
    size_field = "vsize_vb" if "vsize_vb" in frame.columns else "size" if "size" in frame.columns else None
    return {
        "status": status,
        "missing_critical": missing,
        "columns": columns,
        "fee_missing": fee_missing,
        "fee_field_present": "fee" in frame.columns,
        "size_field": size_field,
    }


def dependency_report(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Classify parents using only ids present on the frozen rows."""
    walked = walk_snapshot_inputs(frame, link=False)
    return walked["classification"], walked["per_txid"]


def walk_snapshot_inputs(
    frame: pd.DataFrame,
    *,
    link: bool = False,
    vout_index: Optional[Any] = None,
    structural_problem: Optional[Any] = None,
) -> dict[str, Any]:
    """Classify every input once.

    Duplicate transaction ids still contribute to the classification counts.
    The per-id record and, when ``link`` is set, the edges and outpoints are
    the last row for that id. Callers that need edges pass the same vout and
    structural checks the graph already uses, so those rules stay in one place.
    """
    empty = {
        "status": "unavailable",
        "reason": (
            "Captured rows have no transaction inputs. "
            "Parents are not inferred from fee, age, or ordering, and a missing parent is not treated as confirmed."
        ),
        "transactions_with_inputs": 0,
        "transactions_without_inputs": 0,
        "parents_in_snapshot": 0,
        "parents_confirmed_by_source": 0,
        "parents_unresolved": 0,
    }
    per_txid: dict[str, dict[str, Any]] = {}
    linked: dict[str, dict[str, Any]] = {}
    duplicates: set[str] = set()
    input_records = 0
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty or "input_refs" not in frame.columns:
        return {"classification": empty, "per_txid": per_txid, "linked": linked, "duplicates": duplicates, "input_records": 0, "input_rows": 0}
    if "txid" not in frame.columns:
        empty["reason"] = "The snapshot has input records but no transaction ids, so parents cannot be matched."
        return {"classification": empty, "per_txid": per_txid, "linked": linked, "duplicates": duplicates, "input_records": 0, "input_rows": 0}

    present = set(frame["txid"].astype(str))
    txids = frame["txid"].astype(str).tolist()
    refs_column = frame["input_refs"].tolist()
    with_inputs = 0
    without_inputs = 0
    in_snapshot = 0
    confirmed = 0
    unresolved = 0
    for txid, refs in zip(txids, refs_column):
        if txid in per_txid or txid in linked:
            duplicates.add(txid)
        if not isinstance(refs, list):
            without_inputs += 1
            per_txid[txid] = {"status": "unavailable", "parents": []}
            if link:
                linked[txid] = {
                    "has_list": False,
                    "structural": True,
                    "unresolved_references": 0,
                    "direct": [],
                    "edges": [],
                    "outpoints": [],
                    "spender_keys": [],
                    "repeated": [],
                    "issues": [],
                }
            continue
        with_inputs += 1
        parents: list[dict[str, Any]] = []
        roles: set[str] = set()
        direct: list[str] = []
        edges: list[tuple[str, str, int, Optional[int]]] = []
        outpoints: list[tuple[str, int]] = []
        spender_keys: list[tuple[str, int]] = []
        repeated: list[tuple[str, str, int]] = []
        issues: list[dict[str, Any]] = []
        seen_keys: dict[tuple[str, int], int] = {}
        structural = False
        unresolved_references = 0
        for ref in refs:
            input_records += 1
            role_info, role_name, counted = _classify_ref(ref, present)
            parents.append(role_info)
            if role_name == "in_snapshot":
                in_snapshot += counted
                roles.add("in_snapshot")
            elif role_name == "confirmed":
                confirmed += counted
                roles.add("confirmed")
            elif role_name == "unresolved":
                unresolved += counted
                roles.add("unresolved")
            if not link:
                continue
            parent_id = role_info.get("txid")
            vout_value = ref.get("vout") if isinstance(ref, dict) else None
            parsed = None
            if isinstance(ref, dict) and ref.get("kind") == "parent" and ref.get("txid") and vout_index is not None:
                parsed = vout_index(vout_value)
            fast_parent = parsed is not None and not isinstance(vout_value, bool)
            problem = None
            if structural_problem is not None and not fast_parent:
                problem = structural_problem(ref)
            if problem:
                structural = True
                issues.append(problem)
            if role_name == "unresolved":
                unresolved_references += 1
                structural = True
            vout = parsed
            if role_name == "in_snapshot" and parent_id and str(parent_id) in present:
                parent_text = str(parent_id)
                direct.append(parent_text)
                edges.append((parent_text, txid, -1 if vout is None else vout, vout))
            if parent_id and vout is not None and role_name in {"in_snapshot", "unresolved", "confirmed"}:
                key = (str(parent_id), vout)
                spender_keys.append(key)
                seen_keys[key] = seen_keys.get(key, 0) + 1
                if seen_keys[key] == 2:
                    repeated.append((txid, key[0], key[1]))
            if (
                isinstance(ref, dict)
                and ref.get("kind") == "parent"
                and ref.get("txid")
                and vout is not None
            ):
                outpoints.append((str(ref.get("txid")), vout))
        if not roles:
            status = "no_parents"
        elif roles == {"in_snapshot"}:
            status = "in_snapshot"
        elif roles == {"confirmed"}:
            status = "confirmed"
        elif roles == {"unresolved"}:
            status = "unresolved"
        else:
            status = "mixed"
        per_txid[txid] = {"status": status, "parents": parents}
        if link:
            linked[txid] = {
                "has_list": True,
                "structural": structural,
                "unresolved_references": unresolved_references,
                "direct": direct,
                "edges": edges,
                "outpoints": outpoints,
                "spender_keys": spender_keys,
                "repeated": repeated,
                "issues": issues,
            }

    if with_inputs == 0:
        status_name = "unavailable"
        reason = empty["reason"]
    elif without_inputs or unresolved:
        status_name = "partial"
        reason = (
            "Some inputs are missing or name a parent that is neither in this snapshot "
            "nor marked confirmed by the source. Those parents stay unresolved."
        )
    else:
        status_name = "complete"
        reason = "Every recorded parent is in this snapshot or explicitly marked confirmed by the source."
    return {
        "classification": {
            "status": status_name,
            "reason": reason,
            "transactions_with_inputs": with_inputs,
            "transactions_without_inputs": without_inputs,
            "parents_in_snapshot": in_snapshot,
            "parents_confirmed_by_source": confirmed,
            "parents_unresolved": unresolved,
        },
        "per_txid": per_txid,
        "linked": linked,
        "duplicates": duplicates,
        "input_records": input_records,
        "input_rows": len(txids),
    }


def _classify_ref(ref: Any, present: set[str]) -> tuple[dict[str, Any], str, int]:
    """One input's role. The count is 1 when this input contributes to a total."""
    if not isinstance(ref, dict):
        return {"role": "unresolved"}, "unresolved", 1
    kind = ref.get("kind")
    if kind == "coinbase":
        return {"role": "coinbase"}, "coinbase", 0
    parent_id = ref.get("txid")
    if kind == "parent" and parent_id and ref.get("confirmed") is True and str(parent_id) not in present:
        return {"txid": str(parent_id), "role": "confirmed"}, "confirmed", 1
    if kind == "parent" and parent_id and str(parent_id) in present:
        return {"txid": str(parent_id), "role": "in_snapshot"}, "in_snapshot", 1
    if parent_id:
        return {"txid": str(parent_id), "role": "unresolved"}, "unresolved", 1
    return {"role": "unresolved"}, "unresolved", 1
