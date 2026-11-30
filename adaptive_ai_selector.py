"""Bounded ML-guided ancestor-package exploration.

This module does not replace ``select_dependency_ml`` or the ancestor
fee-rate greedy. It reuses their eligibility, conflict, and ancestor-closure
accounting.

The XGBoost hybrid score orders which packages are examined. The committed
package is chosen by incremental satoshis per vbyte, subject to a fee-rate
floor against the best examined package. A candidate or time budget stops the
search and returns the validated prefix built so far. ``optimal`` is always
false: this search is not a proof of optimality.
"""

from __future__ import annotations

import hashlib
import heapq
from collections import defaultdict
from time import perf_counter
from typing import Any, Callable, Optional

import pandas as pd

from candidate_validation import validate_candidate
from data_contract import GRAPH_VERSION, dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _LargerTxidFirst,
    _eligibility_summary,
    _eligible,
    _order_package,
    _package_conflicts,
    _public_coverage,
    _rows,
    _topological,
)

BUILDER = "adaptive_ai"
VERSION = "ml-window-fee-safeguard-1"
FEE_WINDOW_BUILDER = "fee_rate_window"
UNRESTRICTED_BUILDER = "unrestricted_fee_scan"

# Prespecified before the evaluation runs. These values are not chosen by
# looking at held-out seeds.
QUALITY_WINDOW = 4
QUALITY_SAFEGUARD_RATIO = 0.95
BUDGETED_MAX_CANDIDATES = 8_000


def select_adaptive_ai(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    scores: dict[str, float],
    *,
    model: Optional[dict[str, Any]] = None,
    graph: Optional[dict[str, Any]] = None,
    window: int = QUALITY_WINDOW,
    safeguard_ratio: float = QUALITY_SAFEGUARD_RATIO,
    max_candidates: Optional[int] = None,
    runtime_budget_seconds: Optional[float] = None,
    trace_memory: bool = False,
) -> dict[str, Any]:
    """Examine a small ML-ordered window, then keep a near-best fee-rate package."""
    del trace_memory  # Wall-clock callers must not pay tracemalloc. The flag is accepted so call sites match the other selectors.

    def value_of(txid: str) -> Optional[float]:
        value = scores.get(txid)
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number:
            return None
        return number

    result = _explore(
        frame,
        capacity,
        graph,
        value_of=value_of,
        builder=BUILDER,
        priority="ml",
        window=window,
        safeguard_ratio=safeguard_ratio,
        max_candidates=max_candidates,
        runtime_budget_seconds=runtime_budget_seconds,
    )
    described = model or {}
    result["model"] = {
        "active_version": described.get("active_version"),
        "model_role": described.get("model_role"),
        "predictions_are_validated": False,
        "ml_fee_optimization_validated": False,
        "ranking_method": "legacy_hybrid_score_examination_order",
        "selection_policy": (
            "Each round examines a fixed window of incremental ancestor packages "
            "in hybrid-score order, plus the current best fee-rate package. "
            "A package is eligible to commit only when its incremental satoshi "
            f"fee rate is at least {float(safeguard_ratio):.4f} times the best "
            "fee rate in that examined set. Among packages that pass, the highest "
            "hybrid-score rate is committed. The score is not a satoshi fee."
        ),
        "warning": described.get("warning"),
    }
    return result


def select_fee_rate_window(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    graph: Optional[dict[str, Any]] = None,
    window: int = QUALITY_WINDOW,
    max_candidates: Optional[int] = None,
    runtime_budget_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Same window machinery, ordered by incremental fee rate instead of the ML score.

    With an unlimited budget and a safeguard ratio of 1, each commit is the
    best incremental fee-rate package, matching the existing ancestor greedy.
    """
    return _explore(
        frame,
        capacity,
        graph,
        value_of=None,
        builder=FEE_WINDOW_BUILDER,
        priority="fee_rate",
        window=window,
        safeguard_ratio=1.0,
        max_candidates=max_candidates,
        runtime_budget_seconds=runtime_budget_seconds,
    )


def select_unrestricted_fee_scan(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    graph: Optional[dict[str, Any]] = None,
    max_candidates: Optional[int] = None,
    runtime_budget_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Each round scans every remaining package and commits the best fee rate.

    This is the unrestricted examination baseline. It applies the same ancestor,
    conflict, and capacity rules as the heap greedy. It is not optimal.
    """
    return _explore(
        frame,
        capacity,
        graph,
        value_of=None,
        builder=UNRESTRICTED_BUILDER,
        priority="scan",
        window=1,
        safeguard_ratio=1.0,
        max_candidates=max_candidates,
        runtime_budget_seconds=runtime_budget_seconds,
    )


def _explore(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    graph: Optional[dict[str, Any]],
    *,
    value_of: Optional[Callable[[str], Optional[float]]],
    builder: str,
    priority: str,
    window: int,
    safeguard_ratio: float,
    max_candidates: Optional[int],
    runtime_budget_seconds: Optional[float],
) -> dict[str, Any]:
    started = perf_counter()
    graph_started = perf_counter()
    built = graph if graph is not None else build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    coverage = dependency_data_coverage(frame, built)
    if not coverage["reliable_dependency_selection_possible"]:
        return _failed(builder, coverage, built, graph_seconds, started, str(coverage["limitation"]))
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    eligible_started = perf_counter()
    eligible, decisions = _eligible(rows, nodes, coverage["input_status_by_txid"], capacity, value_of)
    eligibility_seconds = perf_counter() - eligible_started
    select_started = perf_counter()
    deadline = None
    if runtime_budget_seconds is not None:
        deadline = select_started + float(runtime_budget_seconds)
    score_map = {}
    if value_of is not None:
        for txid in eligible:
            score_map[txid] = float(value_of(txid))  # type: ignore[arg-type]
    chosen, decisions, detail = _search(
        eligible,
        capacity,
        scores=score_map,
        priority=priority,
        window=max(1, int(window)),
        safeguard_ratio=float(safeguard_ratio),
        max_candidates=None if max_candidates is None else int(max_candidates),
        deadline=deadline,
        immediate_time_stop=runtime_budget_seconds is not None and float(runtime_budget_seconds) <= 0,
        decisions=decisions,
    )
    selection_seconds = perf_counter() - select_started
    order_started = perf_counter()
    ordered, order_error = _topological(chosen, built)
    final_order_seconds = perf_counter() - order_started
    validation_started = perf_counter()
    validation = validate_candidate(frame, ordered, capacity, built, rows=rows)
    validation_seconds = perf_counter() - validation_started
    if order_error:
        validation = dict(validation)
        validation["status"] = "fail"
        validation["dependency_order_valid"] = False
    reliable = bool(validation.get("total_fee_reliable")) and validation.get("status") in {"pass", "empty"}
    digest = hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()
    return {
        "builder": builder,
        "builder_version": VERSION,
        "graph_version": GRAPH_VERSION,
        "status": "failed" if order_error or validation.get("status") not in {"pass", "empty"} else "success",
        "error": order_error,
        "optimal": False,
        "optimality": (
            "Adaptive package exploration is a bounded heuristic. "
            "A budget stop returns the validated prefix constructed so far. "
            "It is not an exact maximum-fee block."
        ),
        "policy": detail.get("policy"),
        "txids": ordered,
        "block_hash": digest,
        "decisions": decisions,
        "coverage": _public_coverage(coverage),
        "eligibility": _eligibility_summary(len(rows), len(eligible), decisions, len(ordered)),
        "validation": validation,
        "total_fee_satoshis": validation.get("total_fee_satoshis") if reliable else None,
        "total_fee_reliable": reliable,
        "total_size": validation.get("total_size") if reliable else None,
        "capacity_limit": capacity.get("limit"),
        "capacity_unit": capacity.get("unit"),
        "runtime": {
            "graph_seconds": graph_seconds,
            "eligibility_seconds": eligibility_seconds,
            "selection_seconds": selection_seconds,
            "selection_detail": detail,
            "final_order_seconds": final_order_seconds,
            "validation_seconds": validation_seconds,
            "trace_memory": False,
            "total_seconds": perf_counter() - started,
            "peak_memory_bytes": None,
        },
        "model": None,
    }


def _search(
    eligible: dict[str, dict[str, Any]],
    capacity: dict[str, Any],
    *,
    scores: dict[str, float],
    priority: str,
    window: int,
    safeguard_ratio: float,
    max_candidates: Optional[int],
    deadline: Optional[float],
    immediate_time_stop: bool,
    decisions: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    detail: dict[str, Any] = {
        "implementation": "ml-window-fee-safeguard" if priority == "ml" else priority,
        "policy": priority,
        "window": window,
        "safeguard_ratio": safeguard_ratio,
        "max_candidates": max_candidates,
        "candidates_examined": 0,
        "commits": 0,
        "ml_preferred_commits": 0,
        "safeguard_fallback_commits": 0,
        "stop_reason": "no_eligible_transactions" if not eligible else "completed",
    }
    if not eligible:
        return [], decisions, detail
    if immediate_time_stop:
        detail["stop_reason"] = "time_limit"
        return [], decisions, detail
    if max_candidates is not None and max_candidates <= 0:
        detail["stop_reason"] = "candidate_budget"
        return [], decisions, detail
    state = _Index(eligible, float(capacity.get("limit") or 0), priority=priority)
    state.package_scores = scores
    state.decisions = decisions
    state.prepare()
    while state.remaining and state.left > 1e-9:
        if max_candidates is not None and state.examined >= max_candidates:
            detail["stop_reason"] = "candidate_budget"
            break
        if deadline is not None and perf_counter() >= deadline:
            detail["stop_reason"] = "time_limit"
            break
        if priority == "scan":
            batch = _scan_best(state, max_candidates, deadline, detail)
        else:
            batch = _take_window(state, window, max_candidates, deadline, detail)
            if priority == "ml":
                probe = _take_window_from(state, state.fee_heap, 1, max_candidates, deadline, detail)
                known = {item["txid"] for item in batch}
                for item in probe:
                    if item["txid"] not in known:
                        batch.append(item)
        if detail["stop_reason"] in {"candidate_budget", "time_limit"} and not batch:
            break
        if not batch:
            detail["stop_reason"] = "no_feasible_package"
            break
        chosen = _choose(batch, priority, safeguard_ratio)
        best_fee = max(batch, key=lambda item: (item["fee_rate"], -item["size"], _LargerTxidFirst(item["txid"])))
        if chosen["txid"] != best_fee["txid"]:
            detail["ml_preferred_commits"] += 1
        else:
            detail["safeguard_fallback_commits"] += 1
        _restore(state, [item for item in batch if item["txid"] != chosen["txid"]])
        if not _commit(state, chosen["txid"], decisions):
            detail["stop_reason"] = "commit_rejected"
            break
        detail["commits"] += 1
    else:
        if detail["stop_reason"] == "completed" and state.remaining:
            detail["stop_reason"] = "capacity_remainder"
    for txid in sorted(state.remaining):
        incremental = [item for item in state.eligible[txid]["closure"] if item not in state.selected]
        reason = "conflict" if _package_conflicts(incremental, state.eligible, state.spent) else "not_examined_or_capacity"
        if state.size_left.get(txid, 0) > state.left + 1e-9:
            reason = "capacity"
        decisions.append({"txid": txid, "outcome": "rejected", "reason": reason})
    detail["candidates_examined"] = state.examined
    return state.selected, decisions, detail


def _choose(batch: list[dict[str, Any]], priority: str, safeguard_ratio: float) -> dict[str, Any]:
    best_rate = max(item["fee_rate"] for item in batch)
    floor = safeguard_ratio * best_rate
    passing = [item for item in batch if item["fee_rate"] + 1e-9 >= floor]
    if not passing:
        passing = list(batch)
    if priority == "ml":
        passing.sort(key=lambda item: (-item["ml_rate"], item["size"], _LargerTxidFirst(item["txid"])))
    else:
        passing.sort(key=lambda item: (-item["fee_rate"], item["size"], _LargerTxidFirst(item["txid"])))
    return passing[0]


def _take_window(state: "_Index", window: int, max_candidates: Optional[int], deadline: Optional[float], detail: dict[str, Any]) -> list[dict[str, Any]]:
    heap = state.ml_heap if state.priority == "ml" else state.fee_heap
    return _take_window_from(state, heap, window, max_candidates, deadline, detail)


def _take_window_from(
    state: "_Index",
    heap: list,
    count: int,
    max_candidates: Optional[int],
    deadline: Optional[float],
    detail: dict[str, Any],
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    while heap and len(found) < count:
        if max_candidates is not None and state.examined >= max_candidates:
            detail["stop_reason"] = "candidate_budget"
            break
        if deadline is not None and perf_counter() >= deadline:
            detail["stop_reason"] = "time_limit"
            break
        negative_rate, size, _tie, current, txid = heapq.heappop(heap)
        if txid not in state.remaining or current != state.version[txid]:
            continue
        state.examined += 1
        size_now = state.size_left[txid]
        if size_now <= 0 or count_left_empty(state, txid):
            state.remaining.discard(txid)
            continue
        if size_now > state.left + 1e-9:
            state.parked.add(txid)
            continue
        incremental = [item for item in state.eligible[txid]["closure"] if item not in state.selected]
        if _package_conflicts(incremental, state.eligible, state.spent):
            _reject(state, txid, "conflict")
            continue
        fee_rate = state.fee_left[txid] / size_now
        ml_rate = state.score_left[txid] / size_now
        found.append({
            "txid": txid,
            "version": current,
            "fee_rate": fee_rate,
            "ml_rate": ml_rate,
            "size": size_now,
            "heap_key": (negative_rate, size, _tie, current, txid),
            "origin": heap,
        })
        del size
    return found


def count_left_empty(state: "_Index", txid: str) -> bool:
    return state.count_left[txid] <= 0


def _restore(state: "_Index", items: list[dict[str, Any]]) -> None:
    for item in items:
        if item["txid"] not in state.remaining or item["version"] != state.version[item["txid"]]:
            continue
        heapq.heappush(item["origin"], item["heap_key"])


def _scan_best(
    state: "_Index",
    max_candidates: Optional[int],
    deadline: Optional[float],
    detail: dict[str, Any],
) -> list[dict[str, Any]]:
    best: Optional[dict[str, Any]] = None
    for txid in list(state.remaining):
        if max_candidates is not None and state.examined >= max_candidates:
            detail["stop_reason"] = "candidate_budget"
            break
        if deadline is not None and perf_counter() >= deadline:
            detail["stop_reason"] = "time_limit"
            break
        state.examined += 1
        size_now = state.size_left[txid]
        if size_now <= 0 or state.count_left[txid] <= 0:
            state.remaining.discard(txid)
            continue
        if size_now > state.left + 1e-9:
            continue
        incremental = [item for item in state.eligible[txid]["closure"] if item not in state.selected]
        if _package_conflicts(incremental, state.eligible, state.spent):
            _reject(state, txid, "conflict")
            continue
        fee_rate = state.fee_left[txid] / size_now
        candidate = {
            "txid": txid,
            "version": state.version[txid],
            "fee_rate": fee_rate,
            "ml_rate": fee_rate,
            "size": size_now,
            "heap_key": None,
            "origin": None,
        }
        if best is None or (fee_rate, -size_now, _LargerTxidFirst(txid)) > (
            best["fee_rate"],
            -best["size"],
            _LargerTxidFirst(best["txid"]),
        ):
            best = candidate
    return [] if best is None else [best]


class _Index:
    def __init__(self, eligible: dict[str, dict[str, Any]], limit: float, *, priority: str) -> None:
        self.eligible = eligible
        self.priority = priority
        self.left = limit
        self.remaining = set(eligible)
        self.selected: list[str] = []
        self.selected_set: set[str] = set()
        self.spent: dict[tuple[str, int], str] = {}
        self.version = {txid: 0 for txid in eligible}
        self.fee_left: dict[str, float] = {}
        self.size_left: dict[str, float] = {}
        self.score_left: dict[str, float] = {}
        self.count_left: dict[str, int] = {}
        self.score_of: dict[str, float] = {}
        self.dependents: dict[str, list[str]] = defaultdict(list)
        self.own_spenders: dict[tuple[str, int], list[str]] = defaultdict(list)
        self.ml_heap: list = []
        self.fee_heap: list = []
        self.parked: set[str] = set()
        self.examined = 0
        self.decisions: list[dict[str, Any]] = []

    def prepare(self) -> None:
        for txid, item in self.eligible.items():
            members = item["closure"]
            self.count_left[txid] = len(members)
            self.fee_left[txid] = sum(self.eligible[member]["fee"] for member in members)
            self.size_left[txid] = sum(self.eligible[member]["size"] for member in members)
            self.score_of[txid] = float(getattr(self, "package_scores", {}).get(txid, 0.0))
            for member in members:
                self.dependents[member].append(txid)
            for outpoint in item["outpoints"]:
                self.own_spenders[outpoint].append(txid)
        for txid, item in self.eligible.items():
            self.score_left[txid] = sum(self.score_of[member] for member in item["closure"])
        for txid in list(self.remaining):
            if _package_conflicts(self.eligible[txid]["closure"], self.eligible, {}):
                _reject(self, txid, "conflict")
        for txid in list(self.remaining):
            self._push(txid)

    def _push(self, txid: str) -> None:
        if txid not in self.remaining or self.count_left[txid] <= 0:
            return
        self.version[txid] += 1
        current = self.version[txid]
        size = self.size_left[txid]
        if size > self.left + 1e-9:
            self.parked.add(txid)
            return
        self.parked.discard(txid)
        fee_rate = self.fee_left[txid] / size if size else float("-inf")
        ml_rate = self.score_left[txid] / size if size else float("-inf")
        tie = _LargerTxidFirst(txid)
        heapq.heappush(self.fee_heap, (-fee_rate, size, tie, current, txid))
        if self.priority == "ml":
            heapq.heappush(self.ml_heap, (-ml_rate, size, tie, current, txid))


def _reject(state: _Index, txid: str, reason: str) -> None:
    if txid not in state.remaining:
        return
    state.remaining.discard(txid)
    state.parked.discard(txid)
    state.version[txid] += 1
    state.decisions.append({"txid": txid, "outcome": "rejected", "reason": reason})


def _commit(state: _Index, txid: str, decisions: list[dict[str, Any]]) -> bool:
    if txid not in state.eligible or txid not in state.remaining and txid not in state.selected_set:
        return False
    incremental = [item for item in state.eligible[txid]["closure"] if item not in state.selected_set]
    if not incremental:
        return txid in state.selected_set
    ordered, error = _order_package(incremental, state.eligible)
    size = sum(state.eligible[item]["size"] for item in incremental)
    if error or len(ordered) != len(incremental) or size > state.left + 1e-9:
        return False
    if _package_conflicts(incremental, state.eligible, state.spent):
        return False
    chosen_now = set(ordered)
    affected: set[str] = set()
    for member in ordered:
        state.selected.append(member)
        state.selected_set.add(member)
        state.remaining.discard(member)
        state.parked.discard(member)
        state.left -= state.eligible[member]["size"]
        state.version[member] = state.version.get(member, 0) + 1
        for candidate in state.dependents.get(member, ()):
            state.count_left[candidate] -= 1
            state.fee_left[candidate] -= state.eligible[member]["fee"]
            state.size_left[candidate] -= state.eligible[member]["size"]
            state.score_left[candidate] -= state.score_of.get(member, 0.0)
            if candidate in state.remaining:
                affected.add(candidate)
        for outpoint in state.eligible[member]["outpoints"]:
            state.spent[outpoint] = member
            for rival in state.own_spenders.get(outpoint, ()):
                if rival in chosen_now:
                    continue
                _reject(state, rival, "conflict")
                for owner in state.dependents.get(rival, ()):
                    if owner in state.remaining:
                        _reject(state, owner, "conflict")
    package_fee = sum(state.eligible[item]["fee"] for item in ordered)
    decisions.append({
        "txid": txid,
        "outcome": "selected",
        "reason": "examined_package",
        "package_txids": ordered,
        "package_fee_satoshis": package_fee,
        "package_size": size,
    })
    for candidate in affected:
        if candidate in state.remaining:
            state._push(candidate)
    return True


def _failed(builder: str, coverage: dict[str, Any], graph: dict[str, Any], graph_seconds: float, started: float, message: str) -> dict[str, Any]:
    del graph
    return {
        "builder": builder,
        "builder_version": VERSION,
        "graph_version": GRAPH_VERSION,
        "status": "failed",
        "error": message,
        "optimal": False,
        "optimality": "No selection was run.",
        "policy": None,
        "txids": [],
        "block_hash": None,
        "decisions": [],
        "coverage": _public_coverage(coverage),
        "eligibility": {"eligible_transactions": 0},
        "validation": None,
        "total_fee_satoshis": None,
        "total_fee_reliable": False,
        "total_size": None,
        "capacity_limit": None,
        "capacity_unit": None,
        "runtime": {"graph_seconds": graph_seconds, "selection_seconds": 0.0, "total_seconds": perf_counter() - started, "peak_memory_bytes": None, "trace_memory": False},
        "model": None,
    }
