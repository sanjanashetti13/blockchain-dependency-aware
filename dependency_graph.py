"""Dependency graph for one frozen snapshot.

Edges come only from input_refs whose parent transaction is in that snapshot.
Fee, age, arrival order, and txid order are not used. A parent that is absent
is unresolved unless the input itself is marked confirmed. This is not a view
of the whole network mempool.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Optional

import numpy as np
import pandas as pd

from snapshot_contract import dependency_report, walk_snapshot_inputs

_SCOPE = (
    "This graph includes only transactions in the frozen snapshot. "
    "It is not the network mempool. Parents are not inferred from fee, age, or ordering."
)


def build_dependency_graph(frame: pd.DataFrame) -> dict[str, Any]:
    """Build nodes, parent-to-child edges, ancestors, and outpoint conflicts.

    The caller's frame is not modified. Classification of each input reuses
    dependency_report.
    """
    if not isinstance(frame, pd.DataFrame):
        return _empty_graph([_issue("malformed_snapshot", detail="Snapshot provider did not return a table.")])
    # Copy only the columns this graph reads. A deep copy of every live column
    # is unnecessary, and the caller's frame is still left unchanged.
    keep = [column for column in ("txid", "input_refs") if column in frame.columns]
    # Shallow copy: this function reads transaction ids and input lists and does not write them.
    work = frame.loc[:, keep].copy(deep=False) if keep else frame.iloc[:, 0:0].copy()
    if work.empty:
        graph = _empty_graph([])
        graph["classification"] = dependency_report(work)[0]
        return graph
    if "txid" not in work.columns:
        graph = _empty_graph([
            _issue("malformed_snapshot", detail="The snapshot has no transaction ID column."),
        ])
        graph["coverage"]["total_transactions"] = int(len(work))
        graph["classification"] = dependency_report(work)[0]
        return graph

    report_started = perf_counter()
    walked = walk_snapshot_inputs(
        work,
        link=True,
        vout_index=_vout_index,
        structural_problem=_structural_problem,
    )
    classification = walked["classification"]
    per_txid = walked["per_txid"]
    linked = walked["linked"]
    duplicates = walked["duplicates"]
    report_seconds = perf_counter() - report_started
    link_started = perf_counter()
    issues: list[dict[str, Any]] = [
        _issue("duplicate_txid", txid=txid, detail="More than one row uses this transaction ID. The last row is kept.")
        for txid in sorted(duplicates)
    ]
    present = set(per_txid)
    parents_of: dict[str, list[str]] = {}
    edge_rows: list[tuple[str, str, int, Optional[int]]] = []
    spenders: dict[tuple[str, int], list[str]] = {}
    repeated: set[tuple[str, str, int]] = set()
    outpoints_by_txid: dict[str, list[tuple[str, int]]] = {}
    known = 0
    incomplete = 0
    unresolved_references = 0
    nodes: list[dict[str, Any]] = []
    for txid in sorted(present):
        info = per_txid.get(txid) or {"status": "unavailable", "parents": []}
        classified = info.get("parents") or []
        row = linked.get(txid) or {}
        has_list = bool(row.get("has_list"))
        if has_list:
            known += 1
        for problem in row.get("issues") or []:
            issues.append(_issue("malformed_input", txid=txid, detail=problem))
        structural = bool(row.get("structural"))
        unresolved_references += int(row.get("unresolved_references") or 0)
        if structural or not has_list:
            incomplete += 1
        direct = row.get("direct") or []
        if len(direct) > 1:
            parents_of[txid] = sorted(set(direct))
        elif direct:
            parents_of[txid] = direct
        edge_rows.extend(row.get("edges") or [])
        outpoints_by_txid[txid] = row.get("outpoints") or []
        for key in row.get("spender_keys") or []:
            bucket = spenders.get(key)
            if bucket is None:
                spenders[key] = [txid]
            elif txid in bucket:
                repeated.add((txid, key[0], key[1]))
            else:
                bucket.append(txid)
        repeated.update(tuple(item) for item in (row.get("repeated") or []))
        input_status = _input_status(str(info.get("status") or "unavailable"), classified)
        nodes.append({
            "txid": txid,
            "input_status": input_status,
            "parents": classified,
            "direct_parent_txids": parents_of.get(txid, []),
            "ancestor_txids": [],
            "child_txids": [],
        })

    for txid, prev, vout in sorted(repeated):
        issues.append(_issue(
            "repeated_outpoint",
            txid=txid,
            detail=f"This transaction spends {prev}:{vout} more than once.",
        ))

    link_seconds = perf_counter() - link_started
    ancestor_started = perf_counter()
    # A transaction with no in-snapshot parents is still a node. The ancestor
    # walk treats a missing key as "not in this snapshot", so every id is entered.
    if len(parents_of) != len(present):
        no_parents: list[str] = []
        for txid in present:
            parents_of.setdefault(txid, no_parents)
    ancestors, cycle_issues = _ancestor_index(parents_of)
    ancestor_seconds = perf_counter() - ancestor_started
    issues.extend(cycle_issues)
    children_of: dict[str, list[str]] = {}
    for child, parents in parents_of.items():
        for parent in parents:
            children_of.setdefault(parent, []).append(child)
    by_id = {node["txid"]: node for node in nodes}
    for txid, node in by_id.items():
        ancestor_set = ancestors.get(txid)
        if not ancestor_set:
            node["ancestor_txids"] = []
        elif len(ancestor_set) == 1:
            node["ancestor_txids"] = list(ancestor_set)
        else:
            node["ancestor_txids"] = sorted(ancestor_set)
        # Children are appended while nodes are visited in txid order, so each
        # child list is already sorted and contains each child once.
        node["child_txids"] = children_of.get(txid) or []

    edge_rows.sort()
    edges = [
        {"parent_txid": parent, "child_txid": child, "vout": vout}
        for parent, child, _sort_vout, vout in edge_rows
    ]
    conflicts = [
        {"prev_txid": prev, "vout": vout, "txids": sorted(set(txids))}
        for (prev, vout), txids in sorted(spenders.items())
        if len(set(txids)) >= 2
    ]
    issues.sort(key=_issue_key)
    build_dependency_graph.last_sections = {  # type: ignore[attr-defined]
        "dependency_report_seconds": report_seconds,
        "link_seconds": link_seconds,
        "ancestor_index_seconds": ancestor_seconds,
        "finalize_seconds": perf_counter() - ancestor_started - ancestor_seconds,
        "input_records": int(walked.get("input_records") or 0),
        "input_rows": int(walked.get("input_rows") or 0),
    }
    return {
        "scope": _SCOPE,
        "classification": classification,
        "coverage": {
            "total_transactions": len(nodes),
            "transactions_with_known_inputs": known,
            "transactions_with_incomplete_or_unavailable_inputs": incomplete,
            "dependency_edges": len(edges),
            "unresolved_references": unresolved_references,
            "conflict_groups": len(conflicts),
            "data_quality_issues": len(issues),
        },
        "nodes": nodes,
        "edges": edges,
        "conflicts": conflicts,
        "issues": issues,
        "outpoints_by_txid": outpoints_by_txid,
    }


def _empty_graph(issues: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "scope": _SCOPE,
        "classification": {
            "status": "unavailable",
            "reason": "The snapshot has no transactions.",
        },
        "coverage": {
            "total_transactions": 0,
            "transactions_with_known_inputs": 0,
            "transactions_with_incomplete_or_unavailable_inputs": 0,
            "dependency_edges": 0,
            "unresolved_references": 0,
            "conflict_groups": 0,
            "data_quality_issues": len(issues),
        },
        "nodes": [],
        "edges": [],
        "conflicts": [],
        "issues": issues,
    }


def _input_status(reported: str, parents: list[dict[str, Any]]) -> str:
    if reported == "unavailable":
        return "unavailable"
    saw_role = False
    for parent in parents:
        role = parent.get("role")
        if not role:
            continue
        saw_role = True
        if role != "coinbase":
            return reported
    if saw_role:
        return "coinbase"
    return reported


def _structural_problem(ref: Any) -> Optional[str]:
    if not isinstance(ref, dict):
        return "Input is not an object."
    kind = ref.get("kind")
    if kind == "coinbase":
        return None
    if kind == "unresolved":
        return "Input did not contain a parent transaction ID."
    if kind != "parent":
        return "Input kind is missing or unrecognized."
    if not ref.get("txid"):
        return "Parent input has no transaction ID."
    if "vout" not in ref or ref.get("vout") is None:
        return "Parent input has no output index."
    if _vout_index(ref.get("vout")) is None:
        return "Parent input output index is not an integer."
    return None


def _vout_index(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return None


def _ancestor_index(parents_of: dict[str, list[str]]) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    state: dict[str, str] = {}
    ancestors: dict[str, set[str]] = {}
    seen_cycles: set[tuple[str, ...]] = set()
    issues: list[dict[str, Any]] = []
    stack: list[str] = []

    def walk(node: str) -> None:
        state[node] = "visiting"
        stack.append(node)
        found: set[str] = set()
        for parent in parents_of.get(node, []):
            if parent not in parents_of:
                continue
            if state.get(parent) == "visiting":
                members = stack[stack.index(parent):]
                key = tuple(sorted(members))
                if key not in seen_cycles:
                    seen_cycles.add(key)
                    issues.append(_issue(
                        "cycle",
                        txids=list(key),
                        detail="Input references form a cycle inside this snapshot.",
                    ))
                found.add(parent)
                continue
            if state.get(parent) != "done":
                walk(parent)
            found.add(parent)
            found.update(ancestors.get(parent, ()))
        found.discard(node)
        ancestors[node] = found
        stack.pop()
        state[node] = "done"

    for txid in sorted(parents_of):
        if state.get(txid) != "done":
            walk(txid)
    return ancestors, issues


def _issue(
    kind: str,
    *,
    txid: Optional[str] = None,
    txids: Optional[list[str]] = None,
    detail: str,
) -> dict[str, Any]:
    issue: dict[str, Any] = {"type": kind, "detail": detail}
    if txid is not None:
        issue["txid"] = txid
    if txids is not None:
        issue["txids"] = sorted(txids)
    return issue


def _issue_key(issue: dict[str, Any]) -> tuple:
    return (
        str(issue.get("type")),
        str(issue.get("txid") or ""),
        ",".join(issue.get("txids") or []),
        str(issue.get("detail") or ""),
    )
