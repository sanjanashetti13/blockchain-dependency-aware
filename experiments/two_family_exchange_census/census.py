"""Deterministic census of two-family exchanges. Not a selector.

A selected family anchor is a transaction in the ancestor block that has at
least one selected descendant. The exchange removes that descendant set, or
the anchor together with that set, and adds an unselected transaction plus
two or three of its direct children, including any missing ancestors.

The rule was fixed from the development instance ``branch-cap12-seed51013``.
Held-out instances are scored with the same rule and do not change it.
"""

from __future__ import annotations

from itertools import combinations
from time import perf_counter
from typing import Any, Optional

import pandas as pd

from candidate_validation import validate_candidate
from data_contract import dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _eligible,
    _rows,
    _topological,
    select_dependency_fee_rate,
)
from fee_local_search import _descendants
from strategy_comparison import valid_revenue

# Subset sizes required to represent two or three sibling packages.
CHILD_SUBSET_SIZES = (2, 3)
# Same post-ancestor limits as fee-rate local search. A prefix that stops
# here is incomplete, not a proof that no later exchange improves the fee.
EVALUATION_BUDGET = 48
TIME_BUDGET_SECONDS = 8.0


def enumerate_two_family_exchanges(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    graph: Optional[dict[str, Any]] = None,
    max_validations: Optional[int] = None,
    time_limit_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Enumerate exchanges from the ancestor block and validate each one.

    ``max_validations`` and ``time_limit_seconds`` stop the scan early.
    ``complete`` is false when either bound stops the scan before every
    structurally defined exchange has been validated.
    """
    started = perf_counter()
    built = graph if graph is not None else build_dependency_graph(frame)
    baseline = select_dependency_fee_rate(frame, capacity, graph=built, trace_memory=False)
    validation = baseline.get("validation") or {}
    baseline_ok = baseline.get("status") == "success" and validation.get("status") in {"pass", "empty"}
    baseline_fee = valid_revenue(validation) if baseline_ok else None
    selected_order = [str(txid) for txid in baseline.get("txids") or []]
    selected = set(selected_order)
    if not baseline_ok or baseline_fee is None:
        return _empty(baseline, baseline_fee, perf_counter() - started, "baseline_invalid")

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
    for txid in children:
        children[txid] = sorted(set(children[txid]))

    generation_seconds = 0.0
    validation_seconds = 0.0
    generated = 0
    structural_rejects = 0
    invalid = 0
    non_positive = 0
    improving = 0
    within_eval = 0
    within_time = 0
    improving_within_budget = 0
    distinct: set[tuple[str, ...]] = set()
    distinct_improving: set[tuple[str, ...]] = set()
    best_fee = float(baseline_fee)
    best_ids: list[str] = list(selected_order)
    best_validation = validation
    best_removed: list[str] = []
    best_added: list[str] = []
    examined = 0
    complete = True
    stop = "complete"
    deadline = None if time_limit_seconds is None else started + float(time_limit_seconds)

    anchors = []
    for anchor in sorted(selected):
        descendants = _descendants({anchor}, selected, children)
        if descendants:
            anchors.append((anchor, tuple(sorted(descendants))))

    roots = []
    for root in sorted(eligible):
        direct = [child for child in children.get(root, []) if child in eligible]
        if len(direct) >= 2:
            roots.append((root, tuple(direct)))

    for anchor, descendants in anchors:
        for mode, removed in (
            ("keep_anchor", set(descendants)),
            ("drop_anchor", set(descendants) | {anchor}),
        ):
            kept = selected - removed
            for root, direct in roots:
                if root in kept:
                    continue
                subset_lists = []
                for size in CHILD_SUBSET_SIZES:
                    if len(direct) >= size:
                        subset_lists.extend(combinations(direct, size))
                for subset in subset_lists:
                    if deadline is not None and perf_counter() >= deadline:
                        complete = False
                        stop = "time_limit"
                        break
                    if max_validations is not None and examined >= int(max_validations):
                        complete = False
                        stop = "validation_budget"
                        break
                    gen_started = perf_counter()
                    closure = _closure([root, *subset], eligible)
                    generation_seconds += perf_counter() - gen_started
                    if closure is None:
                        structural_rejects += 1
                        continue
                    # A removed transaction that the new family needs is restored
                    # by the closure. Transactions outside both sets stay out.
                    proposed = (selected - removed) | closure
                    if not proposed or proposed == selected:
                        structural_rejects += 1
                        continue
                    generated += 1
                    key = tuple(sorted(proposed))
                    distinct.add(key)
                    gen_started = perf_counter()
                    ordered, order_error = _topological(sorted(proposed), built)
                    generation_seconds += perf_counter() - gen_started
                    examined += 1
                    elapsed = perf_counter() - started
                    in_eval = examined <= EVALUATION_BUDGET
                    in_time = elapsed <= TIME_BUDGET_SECONDS
                    if in_eval:
                        within_eval += 1
                    if in_time:
                        within_time += 1
                    if order_error:
                        invalid += 1
                        continue
                    val_started = perf_counter()
                    checked = validate_candidate(frame, ordered, capacity, built, rows=rows, nodes=nodes)
                    validation_seconds += perf_counter() - val_started
                    fee = valid_revenue(checked)
                    if fee is None:
                        invalid += 1
                        continue
                    delta = float(fee) - float(baseline_fee)
                    if delta <= 1e-9:
                        non_positive += 1
                        continue
                    improving += 1
                    distinct_improving.add(key)
                    if in_eval and in_time:
                        improving_within_budget += 1
                    if float(fee) > best_fee + 1e-9:
                        best_fee = float(fee)
                        best_ids = list(ordered)
                        best_validation = checked
                        best_removed = sorted(removed)
                        best_added = sorted(closure - selected)
                if not complete:
                    break
            if not complete:
                break
        if not complete:
            break

    return {
        "status": "success",
        "stop_reason": stop,
        "complete": complete,
        "baseline_fee_satoshis": float(baseline_fee),
        "baseline_txids": sorted(selected),
        "baseline_size": validation.get("total_size"),
        "best_fee_satoshis": best_fee,
        "best_delta_satoshis": best_fee - float(baseline_fee),
        "best_txids": best_ids,
        "best_removed": best_removed,
        "best_added": best_added,
        "best_validation_status": best_validation.get("status"),
        "best_size": best_validation.get("total_size"),
        "generated": generated,
        "structural_rejects": structural_rejects,
        "invalid": invalid,
        "valid_non_positive": non_positive,
        "improving": improving,
        "distinct_blocks": len(distinct),
        "distinct_improving_blocks": len(distinct_improving),
        "validations": examined,
        "within_evaluation_budget": within_eval,
        "within_time_budget": within_time,
        "improving_within_search_budget": improving_within_budget,
        "evaluation_budget": EVALUATION_BUDGET,
        "time_budget_seconds": TIME_BUDGET_SECONDS,
        "generation_seconds": generation_seconds,
        "validation_seconds": validation_seconds,
        "total_seconds": perf_counter() - started,
    }


def _closure(members: list[str], eligible: dict[str, dict[str, Any]]) -> Optional[set[str]]:
    found: set[str] = set()
    for txid in members:
        item = eligible.get(txid)
        if item is None:
            return None
        for member in item.get("closure") or ():
            if member not in eligible:
                return None
            found.add(member)
    return found


def _empty(baseline: dict[str, Any], baseline_fee, total: float, stop: str) -> dict[str, Any]:
    return {
        "status": "baseline_invalid",
        "stop_reason": stop,
        "complete": True,
        "baseline_fee_satoshis": baseline_fee,
        "baseline_txids": list(baseline.get("txids") or []),
        "baseline_size": None,
        "best_fee_satoshis": None,
        "best_delta_satoshis": None,
        "best_txids": [],
        "best_removed": [],
        "best_added": [],
        "best_validation_status": None if not baseline.get("validation") else baseline["validation"].get("status"),
        "best_size": None,
        "generated": 0,
        "structural_rejects": 0,
        "invalid": 0,
        "valid_non_positive": 0,
        "improving": 0,
        "distinct_blocks": 0,
        "distinct_improving_blocks": 0,
        "validations": 0,
        "within_evaluation_budget": 0,
        "within_time_budget": 0,
        "improving_within_search_budget": 0,
        "evaluation_budget": EVALUATION_BUDGET,
        "time_budget_seconds": TIME_BUDGET_SECONDS,
        "generation_seconds": 0.0,
        "validation_seconds": 0.0,
        "total_seconds": total,
    }
