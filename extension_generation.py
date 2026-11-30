"""One extra closure-feasible transaction after an incoming package.

The existing local search adds one head and drops one selected root. The
recorded exact gaps also need a second child of that head. This module
proposes that extension. XGBoost only orders which actions are validated.
Dependency, conflict, capacity, and prototype checks stay deterministic.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Optional

import pandas as pd

from candidate_validation import validate_candidate
from data_contract import dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _eligible,
    _package_conflicts,
    _rows,
    _topological,
    select_dependency_fee_rate,
)
from fee_local_search import _descendants
from hybrid_optimizer import incremental_package

EXTENSION_FEATURES = (
    "package_fee",
    "package_size",
    "package_count",
    "drop_count",
    "removed_fee",
    "removed_size",
    "removed_count",
    "companion",
    "companion_fee",
    "companion_size",
    "accounting_delta",
    "incumbent_fee",
    "capacity",
)

MAX_DROP_ROOTS = 3
MAX_COMPANIONS = 3


def _context(frame: pd.DataFrame, capacity: dict[str, Any], graph: Optional[dict[str, Any]] = None):
    built = graph if graph is not None else build_dependency_graph(frame)
    baseline = select_dependency_fee_rate(frame, capacity, graph=built, trace_memory=False)
    validation = baseline.get("validation") or {}
    ok = baseline.get("status") == "success" and validation.get("status") in {"pass", "empty"}
    fee = validation.get("total_fee_satoshis") if ok and validation.get("total_fee_reliable") else None
    if not ok or fee is None:
        return None
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    coverage = dependency_data_coverage(frame, built)
    eligible, _decisions = _eligible(
        rows, nodes, coverage["input_status_by_txid"], capacity, None,
        outpoints=built.get("outpoints_by_txid"),
    )
    children: dict[str, list[str]] = {txid: [] for txid in eligible}
    for txid, item in eligible.items():
        for parent in item.get("direct_parents") or []:
            if parent in children:
                children[parent].append(txid)
    selected = {str(txid) for txid in baseline.get("txids") or []}
    return {
        "graph": built,
        "rows": rows,
        "nodes": nodes,
        "eligible": eligible,
        "children": children,
        "selected": selected,
        "fee": float(fee),
        "validation": validation,
        "baseline": baseline,
        "limit": float(capacity.get("limit") or 0),
    }


def _conflicts(added: set[str], selected: set[str], eligible, children) -> Optional[set[str]]:
    if _package_conflicts(sorted(added), eligible, {}):
        return None
    spent: dict[tuple[str, int], str] = {}
    for txid in selected:
        for outpoint in eligible[txid]["outpoints"]:
            spent.setdefault(outpoint, txid)
    conflicts: set[str] = set()
    for txid in added:
        for outpoint in eligible[txid]["outpoints"]:
            owner = spent.get(outpoint)
            if owner and owner not in added:
                conflicts.add(owner)
    conflicts.update(_descendants(conflicts, selected, children))
    if conflicts & added:
        return None
    return conflicts


def _features(package_ids, removed, companion, eligible, incumbent_fee, limit) -> dict[str, float]:
    package_fee = sum(float(eligible[txid]["fee"]) for txid in package_ids)
    package_size = sum(float(eligible[txid]["size"]) for txid in package_ids)
    removed_fee = sum(float(eligible[txid]["fee"]) for txid in removed)
    removed_size = sum(float(eligible[txid]["size"]) for txid in removed)
    companion_fee = 0.0 if companion is None else float(eligible[companion]["fee"])
    companion_size = 0.0 if companion is None else float(eligible[companion]["size"])
    proposed_fee = package_fee + companion_fee
    return {
        "package_fee": package_fee,
        "package_size": package_size,
        "package_count": float(len(package_ids)),
        "drop_count": float(len(removed)),
        "removed_fee": removed_fee,
        "removed_size": removed_size,
        "removed_count": float(len(removed)),
        "companion": 0.0 if companion is None else 1.0,
        "companion_fee": companion_fee,
        "companion_size": companion_size,
        "accounting_delta": proposed_fee - removed_fee - float(incumbent_fee) + removed_fee,
        "incumbent_fee": float(incumbent_fee),
        "capacity": float(limit),
    }


def enumerate_extension_actions(frame: pd.DataFrame, capacity: dict[str, Any], graph: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Structurally feasible package-plus-one-companion actions. Fees are not yet validated."""
    ctx = _context(frame, capacity, graph)
    if ctx is None:
        return {"status": "baseline_invalid", "actions": []}
    eligible = ctx["eligible"]
    selected = ctx["selected"]
    children = ctx["children"]
    actions = []
    for head in sorted(txid for txid in eligible if txid not in selected):
        package = incremental_package(head, selected, eligible)
        if package is None or not package["added"]:
            continue
        added = set(package["added"])
        conflicts = _conflicts(added, selected, eligible, children)
        if conflicts is None:
            continue
        outside = [txid for txid in selected if txid not in added and txid not in conflicts]
        roots = sorted(outside, key=lambda txid: (float(eligible[txid]["fee"]), txid))
        for drop_count in range(0, min(MAX_DROP_ROOTS, len(roots)) + 1):
            removed = set(conflicts)
            for root in roots[:drop_count]:
                removed.add(root)
                removed.update(_descendants({root}, selected, children))
            removed -= added
            proposed = (selected - removed) | added
            size = sum(float(eligible[txid]["size"]) for txid in proposed)
            if size > ctx["limit"] + 1e-9:
                continue
            if _package_conflicts(sorted(proposed), eligible, {}):
                continue
            room = ctx["limit"] - size
            companions = [None]
            ranked = []
            for txid, item in eligible.items():
                if txid in proposed or txid in removed:
                    continue
                parents = [parent for parent in item.get("direct_parents") or [] if parent in eligible]
                if any(parent not in proposed for parent in parents):
                    continue
                if float(item["size"]) > room + 1e-9:
                    continue
                trial = proposed | {txid}
                if _package_conflicts(sorted(trial), eligible, {}):
                    continue
                rate = float(item["fee"]) / float(item["size"]) if float(item["size"]) else 0.0
                ranked.append((rate, txid))
            ranked.sort(key=lambda pair: (-pair[0], pair[1]))
            companions.extend(txid for _rate, txid in ranked[:MAX_COMPANIONS])
            for companion in companions:
                ids = set(proposed)
                if companion is not None:
                    ids.add(companion)
                actions.append({
                    "head": head,
                    "companion": companion,
                    "txids": sorted(ids),
                    "features": _features(added, removed, companion, eligible, ctx["fee"], ctx["limit"]),
                })
    # accounting_delta above double-counts. Recompute from the proposed ids.
    for action in actions:
        proposed_fee = sum(float(eligible[txid]["fee"]) for txid in action["txids"])
        action["features"]["accounting_delta"] = proposed_fee - float(ctx["fee"])
    return {"status": "ok", "actions": actions, "baseline_fee": ctx["fee"], "baseline_txids": sorted(selected)}


def _order(actions: list[dict[str, Any]], ranker) -> tuple[list[dict[str, Any]], Optional[str], Optional[float]]:
    if ranker is None or not actions:
        ordered = sorted(actions, key=lambda action: (-action["features"]["accounting_delta"], tuple(action["txids"])))
        return ordered, None, None
    started = perf_counter()
    try:
        scored = [(float(ranker(action)), action) for action in actions]
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        ordered = sorted(actions, key=lambda action: (-action["features"]["accounting_delta"], tuple(action["txids"])))
        return ordered, f"{type(exc).__name__}: {exc}", None
    if any(score != score or score in {float("inf"), float("-inf")} for score, _action in scored):
        ordered = sorted(actions, key=lambda action: (-action["features"]["accounting_delta"], tuple(action["txids"])))
        return ordered, "The generation ranker returned a non-finite score.", None
    scored.sort(key=lambda pair: (-pair[0], tuple(pair[1]["txids"])))
    return [action for _score, action in scored], None, perf_counter() - started


def select_extension_search(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    graph: Optional[dict[str, Any]] = None,
    ranker=None,
    max_evaluated: int = 8,
) -> dict[str, Any]:
    """Validate the highest-priority extension actions. One round from the ancestor block."""
    started = perf_counter()
    ctx = _context(frame, capacity, graph)
    if ctx is None:
        return {"status": "failed", "optimal": False, "total_fee_satoshis": None, "total_fee_reliable": False, "search": {"stop_reason": "baseline_invalid"}}
    listed = enumerate_extension_actions(frame, capacity, ctx["graph"])
    actions, error, guidance_seconds = _order(listed["actions"], ranker)
    evaluated = 0
    invalid = 0
    best_fee = float(ctx["fee"])
    best_ids = sorted(ctx["selected"])
    best_validation = ctx["validation"]
    eval_seconds = 0.0
    for action in actions:
        if evaluated >= max_evaluated:
            break
        ordered, order_error = _topological(action["txids"], ctx["graph"])
        evaluated += 1
        if order_error:
            invalid += 1
            continue
        tick = perf_counter()
        validation = validate_candidate(frame, ordered, capacity, ctx["graph"], rows=ctx["rows"], nodes=ctx["nodes"])
        eval_seconds += perf_counter() - tick
        reliable = validation.get("status") in {"pass", "empty"} and validation.get("total_fee_reliable")
        fee = validation.get("total_fee_satoshis")
        if not reliable or fee is None:
            invalid += 1
            continue
        if float(fee) > best_fee + 1e-9:
            best_fee = float(fee)
            best_ids = list(ordered)
            best_validation = validation
    return {
        "status": "success",
        "optimal": False,
        "exactness": None,
        "txids": best_ids,
        "validation": best_validation,
        "total_fee_satoshis": best_fee,
        "total_fee_reliable": True,
        "baseline_fee": float(ctx["fee"]),
        "search": {
            "candidates_generated": len(actions),
            "candidates_evaluated": evaluated,
            "invalid_moves": invalid,
            "ml_guidance_applied": bool(ranker is not None and error is None and guidance_seconds is not None),
            "guidance_error": error,
            "guidance_seconds": guidance_seconds,
            "evaluation_seconds": eval_seconds,
            "stop_reason": "candidate_budget" if evaluated >= max_evaluated and len(actions) > max_evaluated else "actions_exhausted",
        },
        "runtime": {"total_seconds": perf_counter() - started},
    }
