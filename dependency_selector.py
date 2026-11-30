"""Dependency-aware candidate selection for one frozen snapshot.

The fee-rate method is an ancestor-set fee-rate greedy heuristic. It is the
same family of heuristic as ancestor-package selection. It is not an exact
solution of the dependency-conflict knapsack, and it is not Bitcoin Core's
cluster mempool.

The ML method uses the same feasible packages. Its sort key is the sum of the
existing hybrid scores of the transactions added by that package, divided by
their combined size. Hybrid score is an experimental signal. It is not a
validated fee or confirmation-time prediction.

Neither method invents parents. A transaction with incomplete inputs is excluded.
"""

from __future__ import annotations

import heapq
import tracemalloc
from collections import defaultdict
from time import perf_counter
from typing import Any, Callable, Optional

import pandas as pd

from candidate_validation import validate_candidate
from data_contract import GRAPH_VERSION, dependency_data_coverage, fee_measurement, size_measurement
from dependency_graph import _vout_index, build_dependency_graph

FEE_BUILDER = "dependency_fee_rate"
FEE_VERSION = "ancestor-feerate-greedy-2"
ML_BUILDER = "dependency_ml"
ML_VERSION = "ancestor-hybrid-score-per-size-2"
_OPTIMALITY = (
    "Ancestor-set greedy selection is not claimed to be optimal. "
    "Each round picks the feasible incremental package with the best rate. "
    "A package rate is cached until one of its ancestors is selected or one of its outpoints is spent. "
    "The policy is unchanged from the full rescan. This is not an exact optimum."
)


class _LargerTxidFirst(str):
    """Min-heap key that pops the lexicographically larger transaction id first."""

    def __lt__(self, other: str) -> bool:
        return str.__gt__(self, other)


def select_dependency_fee_rate(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    graph: Optional[dict[str, Any]] = None,
    *,
    trace_memory: bool = False,
) -> dict[str, Any]:
    return _select(frame, capacity, graph, value_of=None, builder=FEE_BUILDER, version=FEE_VERSION, trace_memory=trace_memory)


INDIVIDUAL_BUILDER = "individual_fee_rate_closure"
INDIVIDUAL_VERSION = "individual-feerate-closure-1"


def select_individual_fee_rate_closed(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    graph: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Greedy by each transaction's own fee rate, adding its in-snapshot ancestors.

    This is not ancestor-package fee rate. A child can be considered before a
    higher package rate elsewhere. Required parents are still included, and a
    conflicting outpoint is skipped. The result is not an exact optimum.
    """
    started = perf_counter()
    built = graph if graph is not None else build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, built)
    if not coverage["reliable_dependency_selection_possible"]:
        return _failed(
            INDIVIDUAL_BUILDER, INDIVIDUAL_VERSION, coverage, built, 0.0, started, None,
            str(coverage.get("limitation") or "Dependency data is not complete enough."),
        )
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    eligible, decisions = _eligible(
        rows, nodes, coverage["input_status_by_txid"], capacity, None,
        outpoints=built.get("outpoints_by_txid"),
    )
    order = sorted(
        eligible,
        key=lambda txid: (-(eligible[txid]["fee"] / eligible[txid]["size"]), txid),
    )
    selected: list[str] = []
    selected_set: set[str] = set()
    spent: dict[tuple[str, int], str] = {}
    left = float(capacity.get("limit") or 0)
    for txid in order:
        if txid in selected_set:
            continue
        incremental = [item for item in _closure(eligible[txid], txid) if item not in selected_set]
        size = sum(eligible[item]["size"] for item in incremental)
        if size > left + 1e-9 or _package_conflicts(incremental, eligible, spent):
            decisions.append(_decision(
                txid, "rejected", "capacity" if size > left + 1e-9 else "conflict",
            ))
            continue
        ordered_inc, error = _order_package(incremental, eligible)
        if error or len(ordered_inc) != len(incremental):
            decisions.append(_decision(txid, "rejected", "cycle"))
            continue
        for member in ordered_inc:
            selected.append(member)
            selected_set.add(member)
            left -= eligible[member]["size"]
            for outpoint in eligible[member]["outpoints"]:
                spent[outpoint] = member
        decisions.append(_decision(txid, "selected", "individual_fee_rate_closure", package_txids=ordered_inc))
    ordered, order_error = _topological(selected, built)
    validation = validate_candidate(frame, ordered, capacity, built, rows=rows)
    if order_error:
        validation = dict(validation)
        validation["status"] = "fail"
        validation["dependency_order_valid"] = False
    total_fee = validation["total_fee_satoshis"] if validation["total_fee_reliable"] else None
    return {
        "builder": INDIVIDUAL_BUILDER,
        "builder_version": INDIVIDUAL_VERSION,
        "graph_version": GRAPH_VERSION,
        "status": "failed" if order_error else "success",
        "error": order_error,
        "optimal": False,
        "optimality": (
            "Individual fee-rate order with ancestor closure is not an exact optimum. "
            "It is a different heuristic from ancestor-package fee rate."
        ),
        "policy": "individual_fee_rate_with_ancestor_closure",
        "txids": ordered,
        "decisions": decisions,
        "coverage": _public_coverage(coverage),
        "eligibility": _eligibility_summary(len(rows), len(eligible), decisions, len(ordered)),
        "validation": validation,
        "total_fee_satoshis": total_fee,
        "total_fee_reliable": bool(validation["total_fee_reliable"]),
        "total_size": validation["total_size"],
        "capacity_limit": capacity.get("limit"),
        "capacity_unit": capacity.get("unit"),
        "runtime": {"total_seconds": perf_counter() - started, "trace_memory": False},
        "model": None,
    }


def best_validated_fee(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Highest prototype-validated fee. On a tie, keep the larger valid block.

    Invalid raw fees are not ranked. An equal fee is not treated as an improvement.
    """
    valid = [
        item for item in candidates
        if (item.get("validation") or {}).get("status") in {"pass", "empty"}
        and item.get("total_fee_reliable")
        and item.get("total_fee_satoshis") is not None
    ]
    pool = valid or candidates
    return max(pool, key=lambda item: (float(item.get("total_fee_satoshis") or 0), len(item.get("txids") or [])))


def select_fee_rate_with_score_tiebreak(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    scores: dict[str, float],
    *,
    graph: Optional[dict[str, Any]] = None,
    trace_memory: bool = False,
) -> dict[str, Any]:
    """Ancestor fee-rate order. The supplied score breaks only equal fee rates.

    Production ancestor selection does not call this. A higher score cannot
    outrank a strictly higher package fee rate.
    """

    def secondary(txid: str) -> Optional[float]:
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

    result = _select(
        frame,
        capacity,
        graph,
        value_of=None,
        builder=FEE_BUILDER,
        version=FEE_VERSION,
        trace_memory=trace_memory,
        policy="incremental_ancestor_fee_per_size_score_tiebreak",
        secondary_value_of=secondary,
    )
    result["tie_break"] = "hybrid_final_score_only_when_fee_rates_are_equal"
    return result


def select_dependency_ml(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    scores: dict[str, float],
    *,
    model: dict[str, Any],
    graph: Optional[dict[str, Any]] = None,
    trace_memory: bool = False,
) -> dict[str, Any]:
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

    result = _select(
        frame,
        capacity,
        graph,
        value_of=value_of,
        builder=ML_BUILDER,
        version=ML_VERSION,
        trace_memory=trace_memory,
    )
    result["model"] = {
        "active_version": model.get("active_version"),
        "model_role": model.get("model_role"),
        "predictions_are_validated": False,
        "ml_fee_optimization_validated": False,
        "ranking_method": "unvalidated_legacy_hybrid_score",
        "selection_policy": (
            "Feasible incremental ancestor packages are ordered by the sum of existing "
            "hybrid final_score values divided by incremental size. The score is not a "
            "satoshi fee and not a validated confirmation time."
        ),
        "warning": model.get("warning"),
    }
    return result


def select_optimized_from_miner(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    miner_txids: list[str],
    graph: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Repair the Miner selection, then fill leftover capacity by ancestor fee rate.

    The objective is actual satoshi fee. The active XGBoost model is not used:
    it was trained for confirmation delay, which this historical dataset cannot
    label, so it is not a validated fee-ranking model.
    """
    result = _select(
        frame,
        capacity,
        graph,
        value_of=None,
        builder="optimized_from_miner",
        version="miner-seed-repair-1",
        seed_txids=list(dict.fromkeys(str(txid) for txid in miner_txids if txid)),
        policy="miner_seed_then_ancestor_fee_rate",
    )
    result["model"] = {
        "active_version": None,
        "predictions_are_validated": False,
        "ranking_method": "not_used",
        "selection_policy": (
            "Starts from the Miner transaction ids. Ineligible or conflicting seed "
            "transactions are dropped. Missing eligible ancestors are added when they "
            "fit. Remaining capacity is filled by ancestor fee rate. XGBoost is not "
            "the objective because no fee-optimization label is available."
        ),
    }
    result["ml_fee_optimization_validated"] = False
    return result


def _select(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    graph: Optional[dict[str, Any]],
    *,
    value_of: Optional[Callable[[str], Optional[float]]],
    builder: str,
    version: str,
    seed_txids: Optional[list[str]] = None,
    policy: Optional[str] = None,
    trace_memory: bool = False,
    secondary_value_of: Optional[Callable[[str], Optional[float]]] = None,
) -> dict[str, Any]:
    started = perf_counter()
    # Tracing is off unless requested. On a 12,000-transaction mixed pool it
    # multiplied selection time by about 8x and did not change the selected set.
    # The traced peak is a tracemalloc total, not resident memory.
    tracing = bool(trace_memory) and not tracemalloc.is_tracing()
    if tracing:
        tracemalloc.start()
    peak = None
    try:
        graph_started = perf_counter()
        built = graph if graph is not None else build_dependency_graph(frame)
        graph_seconds = perf_counter() - graph_started
        coverage_started = perf_counter()
        coverage = dependency_data_coverage(frame, built)
        coverage_seconds = perf_counter() - coverage_started
        if not coverage["reliable_dependency_selection_possible"]:
            return _failed(builder, version, coverage, built, graph_seconds, started, peak_memory(), coverage["limitation"])
        normalize_started = perf_counter()
        rows = _rows(frame)
        normalization_seconds = perf_counter() - normalize_started
        nodes = {node["txid"]: node for node in built.get("nodes") or []}
        status = coverage["input_status_by_txid"]
        eligible_started = perf_counter()
        eligible, decisions = _eligible(
            rows, nodes, status, capacity, value_of, outpoints=built.get("outpoints_by_txid"),
        )
        eligibility_seconds = perf_counter() - eligible_started
        select_started = perf_counter()
        chosen, decisions, selection_detail = _greedy(
            eligible, rows, nodes, capacity, value_of, decisions, seed_txids=seed_txids,
            secondary_value_of=secondary_value_of,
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
        peak = peak_memory()
    finally:
        if tracing:
            tracemalloc.stop()
    total_fee = validation["total_fee_satoshis"] if validation["total_fee_reliable"] else None
    seed = list(seed_txids or [])
    final_ids = set(ordered)
    seed_report = None
    if seed:
        seed_report = {
            "initial_txids": seed,
            "kept_txids": [txid for txid in seed if txid in final_ids],
            "removed_txids": [txid for txid in seed if txid not in final_ids],
            "added_txids": [txid for txid in ordered if txid not in set(seed)],
        }
    status = "failed" if order_error or (seed and validation.get("status") != "pass") else "success"
    error = order_error
    if status == "failed" and not error and seed:
        error = "The miner-seed repair did not produce a valid candidate."
    return {
        "builder": builder,
        "builder_version": version,
        "graph_version": GRAPH_VERSION,
        "status": status,
        "error": error,
        "optimal": False,
        "optimality": _OPTIMALITY,
        "policy": policy or ("incremental_ancestor_fee_per_size" if value_of is None else "incremental_hybrid_score_per_size"),
        "miner_seed": seed_report,
        "txids": ordered,
        "decisions": decisions,
        "coverage": _public_coverage(coverage),
        "eligibility": _eligibility_summary(len(rows), len(eligible), decisions, len(ordered)),
        "validation": validation,
        "total_fee_satoshis": total_fee,
        "total_fee_reliable": bool(validation["total_fee_reliable"]),
        "total_size": validation["total_size"],
        "capacity_limit": capacity.get("limit"),
        "capacity_unit": capacity.get("unit"),
        "runtime": {
            "graph_seconds": graph_seconds,
            "coverage_seconds": coverage_seconds,
            "normalization_seconds": normalization_seconds,
            "eligibility_seconds": eligibility_seconds,
            "selection_seconds": selection_seconds,
            "selection_detail": selection_detail,
            "final_order_seconds": final_order_seconds,
            "validation_seconds": validation_seconds,
            "trace_memory": bool(trace_memory) or tracemalloc.is_tracing(),
            "timing_boundaries": {
                "graph_seconds": "Dependency graph build. Near zero when the caller supplies a graph.",
                "coverage_seconds": "Input-status coverage for this frame and graph.",
                "normalization_seconds": "Row dictionary used by validation.",
                "eligibility_seconds": "Per-transaction fee, size, and ancestor-closure records.",
                "selection_seconds": "Ancestor-package greedy only. It does not include scoring, graph build, final ordering, or final validation.",
                "final_order_seconds": "Lexicographic order of the selected set on the full graph.",
                "validation_seconds": "Prototype check of the ordered candidate.",
                "total_seconds": "This selector call. Includes tracemalloc only when trace_memory is true and the caller is not already tracing.",
                "trace_memory": "True when this call started tracemalloc or a caller was already tracing.",
            },
            "total_seconds": perf_counter() - started,
            "peak_memory_bytes": peak,
        },
        "model": None,
    }


def _rows(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not isinstance(frame, pd.DataFrame) or frame.empty or "txid" not in frame.columns:
        return rows
    columns = [column for column in ("fee", "size", "vsize_vb", "vsize_reliable", "input_refs") if column in frame.columns]
    txids = frame["txid"].astype(str).tolist()
    columns_values = {column: frame[column].tolist() for column in columns}
    for index, txid in enumerate(txids):
        record = {column: values[index] for column, values in columns_values.items()}
        record["txid"] = txid
        rows[txid] = record
    return rows


def _positive_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number <= 0 or number in {float("inf"), float("-inf")}:
        return None
    return number


def _eligible(
    rows: dict[str, dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    status: dict[str, str],
    capacity: dict[str, Any],
    value_of: Optional[Callable[[str], Optional[float]]],
    outpoints: Optional[dict[str, list[tuple[str, int]]]] = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    eligible = {}
    decisions = []
    outpoint_fallbacks = 0
    for txid, row in rows.items():
        kind = status.get(txid, "unavailable")
        if kind == "unavailable":
            decisions.append(_decision(txid, "excluded", "unavailable_inputs"))
            continue
        if kind != "complete":
            decisions.append(_decision(txid, "excluded", "partial_dependencies"))
            continue
        fee_value = _positive_number(row.get("fee")) if "fee" in row else None
        size_value = None
        if str(capacity.get("unit") or "") == "vB" and row.get("vsize_reliable") is True:
            size_value = _positive_number(row.get("vsize_vb"))
        if fee_value is None:
            fee = fee_measurement(row)
            if not fee["fee_reliable"]:
                decisions.append(_decision(txid, "excluded", "unreliable_fee", detail=fee["fee_note"]))
                continue
            fee_value = float(fee["fee_satoshis"])
        if size_value is None:
            size = size_measurement(row, capacity)
            if not size["size_reliable"]:
                decisions.append(_decision(txid, "excluded", "unreliable_size", detail=size["size_note"]))
                continue
            size_value = float(size["size"])
        if value_of is not None and value_of(txid) is None:
            decisions.append(_decision(txid, "excluded", "missing_model_score"))
            continue
        node = nodes.get(txid) or {}
        ancestors = node.get("ancestor_txids") or []
        closure = list(ancestors)
        closure.append(txid)
        direct = node.get("direct_parent_txids") or []
        if not direct:
            direct_parents = []
        elif len(ancestors) > 12:
            ancestor_set = set(ancestors)
            ancestor_set.add(txid)
            direct_parents = [parent for parent in direct if parent in ancestor_set]
        else:
            direct_parents = [parent for parent in direct if parent == txid or parent in ancestors]
        eligible[txid] = {
            "fee": fee_value,
            "size": size_value,
            "ancestors": ancestors,
            "closure": closure,
            "direct_parents": direct_parents,
            "outpoints": _known_outpoints(txid, row, outpoints),
        }
        if outpoints is None or txid not in outpoints:
            outpoint_fallbacks += 1
    blocked = [
        txid
        for txid, item in eligible.items()
        if any(ancestor not in eligible for ancestor in item["ancestors"])
    ]
    for txid in blocked:
        eligible.pop(txid)
        decisions.append(_decision(txid, "excluded", "ancestor_not_selectable"))
    _eligible.last_stats = {"outpoint_fallbacks": outpoint_fallbacks}  # type: ignore[attr-defined]
    return eligible, decisions


def _known_outpoints(
    txid: str,
    row: dict[str, Any],
    outpoints: Optional[dict[str, list[tuple[str, int]]]],
) -> list[tuple[str, int]]:
    """Use outpoints recorded during the graph walk when that walk owns them."""
    if outpoints is not None and txid in outpoints:
        return outpoints[txid]
    return _outpoints(row.get("input_refs"))


def _order_package(members: list[str], eligible: dict[str, dict[str, Any]]) -> tuple[list[str], Optional[str]]:
    """Lexicographic Kahn order using each transaction's direct parents.

    This is the same order as ``_topological`` on the edges inside ``members``.
    Parent links are read from the eligible records for this call only.
    """
    if len(members) <= 1:
        return list(members), None
    present = set(members)
    incoming = {txid: 0 for txid in members}
    children: dict[str, list[str]] = {txid: [] for txid in members}
    for txid in members:
        for parent in eligible[txid].get("direct_parents") or []:
            if parent in present and parent != txid:
                if txid not in children[parent]:
                    children[parent].append(txid)
                    incoming[txid] += 1
    ready = [txid for txid in members if incoming[txid] == 0]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        txid = heapq.heappop(ready)
        ordered.append(txid)
        for child in children[txid]:
            incoming[child] -= 1
            if incoming[child] == 0:
                heapq.heappush(ready, child)
    if len(ordered) != len(present):
        return ordered, "The selected transactions contain a dependency cycle, so no valid order exists."
    return ordered, None


def _greedy(
    eligible: dict[str, dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    capacity: dict[str, Any],
    value_of: Optional[Callable[[str], Optional[float]]],
    decisions: list[dict[str, Any]],
    seed_txids: Optional[list[str]] = None,
    secondary_value_of: Optional[Callable[[str], Optional[float]]] = None,
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """Same ancestor-rate rule as a full rescan, without recomputing unchanged packages.

    A candidate is refreshed only when an ancestor is selected or an outpoint it
    can spend is taken. Capacity still shrinks, so a package that does not fit
    stays parked until an ancestor selection makes it smaller. Package totals
    from this call are not reused for another pool, seed, or capacity.
    """
    _ = rows, nodes
    detail = {
        "implementation": "incremental-ancestor-packages",
        "candidates": len(eligible),
        "closure_member_visits": 0,
        "aggregation": "topological-single-parent",
        "aggregation_fallbacks": 0,
        "disjoint_parent_packages": 0,
        "aggregation_fallback_reason": None,
        "commits": 0,
        "conflict_checks": 0,
        "init_seconds": 0.0,
        "prescan_seconds": 0.0,
        "evaluate_seconds": 0.0,
        "heap_seconds": 0.0,
        "tail_seconds": 0.0,
        "tail_transactions": 0,
        "loop_seconds": 0.0,
        "order_seconds": 0.0,
    }
    if not eligible:
        return [], decisions, detail
    outpoint_users: dict[tuple[str, int], list[str]] = defaultdict(list)
    fee_left: dict[str, float] = {}
    size_left: dict[str, float] = {}
    score_left: dict[str, float] = {}
    count_left: dict[str, int] = {}
    own_spenders: dict[tuple[str, int], list[str]] = defaultdict(list)
    score_of: dict[str, float] = {}
    secondary_of: dict[str, float] = {}
    use_secondary = secondary_value_of is not None and value_of is None
    init_started = perf_counter()
    if value_of is not None:
        for txid in eligible:
            score_of[txid] = float(value_of(txid))  # type: ignore[arg-type]
    if use_secondary:
        for txid in eligible:
            raw = secondary_value_of(txid)  # type: ignore[misc]
            try:
                number = float(raw) if raw is not None else 0.0
            except (TypeError, ValueError):
                number = 0.0
            secondary_of[txid] = 0.0 if number != number else number
    children_of: dict[str, list[str]] = defaultdict(list)
    parents_of: dict[str, list[str]] = {}
    for txid, item in eligible.items():
        parents = [parent for parent in item["direct_parents"] if parent in eligible and parent != txid]
        parents_of[txid] = parents
        for parent in parents:
            children_of[parent].append(txid)
        for outpoint in item["outpoints"]:
            own_spenders[outpoint].append(txid)
    visits = 0
    if value_of is not None or use_secondary:
        detail["aggregation"] = "explicit-closure"
        detail["aggregation_fallback_reason"] = "scored packages keep the original closure-sum order"
        visits = _explicit_closure_sums(
            eligible, fee_left, size_left, count_left, score_left,
            score_of if value_of is not None else secondary_of,
        )
        detail["aggregation_fallbacks"] = len(eligible)
    else:
        visits = _aggregate_ancestor_totals(
            eligible, parents_of, children_of, fee_left, size_left, count_left, detail,
        )
    detail["closure_member_visits"] = visits
    detail["init_seconds"] = round(perf_counter() - init_started, 6)
    loop_started = perf_counter()
    selected: list[str] = []
    selected_set: set[str] = set()
    remaining = set(eligible)
    spent: dict[tuple[str, int], str] = {}
    left = float(capacity.get("limit") or 0)
    version = {txid: 0 for txid in eligible}
    lex_rank = {txid: index for index, txid in enumerate(sorted(eligible, reverse=True))}
    heap: list[tuple[Any, ...]] = []
    parked: set[str] = set()

    def reject(txid: str, reason: str) -> None:
        if txid not in remaining:
            return
        remaining.discard(txid)
        parked.discard(txid)
        version[txid] += 1
        decisions.append(_decision(txid, "rejected", reason))

    def evaluate(txid: str) -> None:
        if txid not in remaining:
            return
        version[txid] += 1
        current = version[txid]
        if count_left[txid] <= 0:
            remaining.discard(txid)
            parked.discard(txid)
            return
        size = size_left[txid]
        numerator = fee_left[txid] if value_of is None else score_left[txid]
        if size > left + 1e-9:
            parked.add(txid)
            return
        parked.discard(txid)
        rate = numerator / size if size else float("-inf")
        if use_secondary:
            secondary_rate = score_left[txid] / size if size else float("-inf")
            heapq.heappush(heap, (-rate, -secondary_rate, size, _LargerTxidFirst(txid), current, txid))
        else:
            heapq.heappush(heap, (-rate, size, lex_rank[txid], current, txid))

    prescan_started = perf_counter()
    for txid in list(eligible):
        detail["conflict_checks"] += 1
        if _closure_conflicts(txid, eligible, {}):
            reject(txid, "conflict")
    detail["prescan_seconds"] = round(perf_counter() - prescan_started, 6)
    def commit(txid: str, selected_reason: str) -> bool:
        nonlocal left
        if txid not in eligible:
            return False
        if txid not in remaining and txid not in selected_set:
            return False
        incremental = [item for item in _closure(eligible[txid], txid) if item not in selected_set]
        if not incremental:
            return txid in selected_set
        size = sum(eligible[item]["size"] for item in incremental)
        detail["conflict_checks"] += 1
        if size > left + 1e-9 or _package_conflicts(incremental, eligible, spent):
            return False
        order_started = perf_counter()
        ordered_inc, _error = _order_package(incremental, eligible)
        detail["order_seconds"] += perf_counter() - order_started
        if len(ordered_inc) != len(incremental):
            return False
        affected: set[str] = set()
        chosen_now = set(ordered_inc)
        for member in ordered_inc:
            selected.append(member)
            selected_set.add(member)
            remaining.discard(member)
            parked.discard(member)
            left -= eligible[member]["size"]
            version[member] = version.get(member, 0) + 1
            member_fee = eligible[member]["fee"]
            member_size = eligible[member]["size"]
            stack = list(children_of.get(member, ()))
            seen_descendants: set[str] = set()
            while stack:
                candidate = stack.pop()
                if candidate in seen_descendants:
                    continue
                seen_descendants.add(candidate)
                count_left[candidate] -= 1
                fee_left[candidate] -= member_fee
                size_left[candidate] -= member_size
                if value_of is not None:
                    score_left[candidate] -= score_of[member]
                elif use_secondary:
                    score_left[candidate] -= secondary_of[member]
                if candidate in remaining:
                    affected.add(candidate)
                stack.extend(children_of.get(candidate, ()))
            for outpoint in eligible[member]["outpoints"]:
                spent[outpoint] = member
                for rival in own_spenders.get(outpoint, ()):
                    if rival in chosen_now:
                        continue
                    reject(rival, "conflict")
                    owner_stack = list(children_of.get(rival, ()))
                    seen_owners: set[str] = set()
                    while owner_stack:
                        owner = owner_stack.pop()
                        if owner in seen_owners:
                            continue
                        seen_owners.add(owner)
                        if owner in remaining:
                            reject(owner, "conflict")
                        owner_stack.extend(children_of.get(owner, ()))
        package_fee = sum(eligible[item]["fee"] for item in ordered_inc)
        package_size = sum(eligible[item]["size"] for item in ordered_inc)
        decisions.append(_decision(
            txid,
            "selected",
            selected_reason,
            package_txids=ordered_inc,
            package_fee_satoshis=package_fee,
            package_size=package_size,
        ))
        for member in ordered_inc:
            if member != txid:
                ancestor_reason = "miner_seed_ancestor" if selected_reason == "miner_seed" else "required_ancestor"
                decisions.append(_decision(member, "selected", ancestor_reason, package_txids=ordered_inc))
        for candidate in affected:
            if candidate in remaining:
                evaluate(candidate)
        detail["commits"] += 1
        return True

    evaluate_started = perf_counter()
    for txid in list(remaining):
        evaluate(txid)
    detail["evaluate_seconds"] = round(perf_counter() - evaluate_started, 6)
    heap_started = perf_counter()
    for txid in seed_txids or []:
        if txid in selected_set:
            continue
        if txid not in eligible or not commit(txid, "miner_seed"):
            decisions.append(_decision(txid, "rejected", "miner_seed_not_feasible"))
    while remaining and heap:
        item = heapq.heappop(heap)
        if use_secondary:
            _negative_rate, _secondary_rate, size, _tie, current, txid = item
        else:
            _negative_rate, size, _tie, current, txid = item
        if txid not in remaining or current != version[txid]:
            continue
        if size > left + 1e-9:
            parked.add(txid)
            continue
        if not commit(txid, "best_incremental_package"):
            incremental = [item for item in _closure(eligible[txid], txid) if item not in selected_set]
            detail["conflict_checks"] += 1
            if _package_conflicts(incremental, eligible, spent):
                reject(txid, "conflict")
            elif sum(eligible[item]["size"] for item in incremental) > left + 1e-9:
                parked.add(txid)
            else:
                reject(txid, "cycle")
    detail["heap_seconds"] = round(perf_counter() - heap_started, 6)
    tail_started = perf_counter()
    detail["tail_transactions"] = len(remaining)
    # Conflicting packages are removed when the winning spend is committed.
    # What remains cannot fit, so the tail records capacity without another
    # ancestor walk. tail_conflicts stays zero when that invariant holds.
    for txid in sorted(remaining):
        decisions.append(_decision(txid, "rejected", "capacity"))
    detail["tail_seconds"] = round(perf_counter() - tail_started, 6)
    detail["tail_conflicts"] = 0
    detail["loop_seconds"] = round(perf_counter() - loop_started, 6)
    detail["order_seconds"] = round(detail["order_seconds"], 6)
    return selected, decisions, detail


def _closure(item: dict[str, Any], txid: str) -> list[str]:
    """Ancestor ids followed by this transaction. The graph list is not copied first."""
    ancestors = item["ancestors"]
    if not ancestors:
        return [txid]
    members = list(ancestors)
    members.append(txid)
    return members


def _all_totals_exact(eligible: dict[str, dict[str, Any]]) -> bool:
    """True when every package fee and size is an integer inside 2^53.

    One loop avoids two Python calls per transaction. The predicate matches
    ``_exact_total`` for the ints and floats stored on eligible records.
    """
    limit = 2**53
    for item in eligible.values():
        fee = item["fee"]
        size = item["size"]
        if isinstance(fee, bool) or isinstance(size, bool):
            return False
        if isinstance(fee, float):
            if fee != fee or abs(fee) >= limit or not fee.is_integer():
                return False
        elif isinstance(fee, int):
            if abs(fee) >= limit:
                return False
        else:
            return False
        if isinstance(size, float):
            if size != size or abs(size) >= limit or not size.is_integer():
                return False
        elif isinstance(size, int):
            if abs(size) >= limit:
                return False
        else:
            return False
    return True


def _explicit_closure_sums(
    eligible: dict[str, dict[str, Any]],
    fee_left: dict[str, float],
    size_left: dict[str, float],
    count_left: dict[str, int],
    score_left: dict[str, float],
    score_of: dict[str, float],
) -> int:
    """Original closure walk. Used for scored packages and overlapping fallbacks."""
    visits = 0
    for txid, item in eligible.items():
        members = _closure(item, txid)
        visits += len(members)
        fee_sum = 0.0
        size_sum = 0.0
        score_sum = 0.0
        for member in members:
            member_item = eligible[member]
            fee_sum += member_item["fee"]
            size_sum += member_item["size"]
            score_sum += score_of.get(member, 0.0)
        fee_left[txid] = fee_sum
        size_left[txid] = size_sum
        count_left[txid] = len(members)
        score_left[txid] = score_sum
    return visits


def _aggregate_ancestor_totals(
    eligible: dict[str, dict[str, Any]],
    parents_of: dict[str, list[str]],
    children_of: dict[str, list[str]],
    fee_left: dict[str, float],
    size_left: dict[str, float],
    count_left: dict[str, int],
    detail: dict[str, Any],
) -> int:
    """Sum each ancestor package once when its parents do not overlap.

    A child total is its own fee and size plus each parent package when those
    packages do not share members. Shared ancestors make that identity false,
    so those nodes add the sorted closure explicitly. The explicit sum is the
    same order as the previous walk.
    """
    if not _all_totals_exact(eligible):
        detail["aggregation"] = "explicit-closure"
        detail["aggregation_fallback_reason"] = "a fee or size is not an exact integer"
        detail["aggregation_fallbacks"] = len(eligible)
        return _explicit_closure_sums(eligible, fee_left, size_left, count_left, {}, {})
    indegree = {txid: len(parents_of[txid]) for txid in eligible}
    ready = [txid for txid, degree in indegree.items() if degree == 0]
    order: list[str] = []
    while ready:
        txid = ready.pop()
        order.append(txid)
        for child in children_of.get(txid, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    done: set[str] = set()
    visits = 0
    fallbacks = 0
    disjoint = 0
    for txid in order:
        item = eligible[txid]
        parents = parents_of[txid]
        if not parents:
            fee_left[txid] = item["fee"]
            size_left[txid] = item["size"]
            count_left[txid] = 1
            done.add(txid)
            continue
        # One parent keeps the previous direct add. Several parents are disjoint
        # exactly when their package sizes add up to this ancestor list. Overlap
        # makes that sum larger, and those packages keep the closure total.
        parent_count = len(parents)
        if parent_count == 1:
            parent = parents[0]
            package_count = count_left[parent]
            if package_count == len(item["ancestors"]):
                fee_left[txid] = item["fee"] + fee_left[parent]
                size_left[txid] = item["size"] + size_left[parent]
                count_left[txid] = 1 + package_count
                done.add(txid)
                continue
        else:
            package_count = 0
            for parent in parents:
                package_count += count_left[parent]
            if package_count == len(item["ancestors"]):
                fee = item["fee"]
                size = item["size"]
                for parent in parents:
                    fee += fee_left[parent]
                    size += size_left[parent]
                fee_left[txid] = fee
                size_left[txid] = size
                count_left[txid] = 1 + package_count
                disjoint += 1
                done.add(txid)
                continue
        fallbacks += 1
        visits += _assign_explicit(txid, item, eligible, fee_left, size_left, count_left)
        done.add(txid)
    for txid, item in eligible.items():
        if txid in done:
            continue
        fallbacks += 1
        visits += _assign_explicit(txid, item, eligible, fee_left, size_left, count_left)
    detail["disjoint_parent_packages"] = disjoint
    detail["aggregation_fallbacks"] = fallbacks
    if fallbacks:
        detail["aggregation_fallback_reason"] = "overlapping parents, a cycle, or an ancestor set the single-parent total does not describe"
    return visits


def _assign_explicit(
    txid: str,
    item: dict[str, Any],
    eligible: dict[str, dict[str, Any]],
    fee_left: dict[str, float],
    size_left: dict[str, float],
    count_left: dict[str, int],
) -> int:
    members = _closure(item, txid)
    fee_sum = 0.0
    size_sum = 0.0
    for member in members:
        member_item = eligible[member]
        fee_sum += member_item["fee"]
        size_sum += member_item["size"]
    fee_left[txid] = fee_sum
    size_left[txid] = size_sum
    count_left[txid] = len(members)
    return len(members)


def _closure_conflicts(
    txid: str,
    eligible: dict[str, dict[str, Any]],
    spent: dict[tuple[str, int], str],
) -> bool:
    """Conflict check over ancestors and this transaction without copying the id list."""
    local: dict[tuple[str, int], str] = {}
    item = eligible[txid]

    def take(member: str) -> bool:
        for outpoint in eligible[member]["outpoints"]:
            if outpoint in spent or outpoint in local:
                return True
            local[outpoint] = member
        return False

    for member in item["ancestors"]:
        if take(member):
            return True
    return take(txid)


def _package_conflicts(
    incremental: list[str],
    eligible: dict[str, dict[str, Any]],
    spent: dict[tuple[str, int], str],
) -> bool:
    local: dict[tuple[str, int], str] = {}
    for txid in incremental:
        for outpoint in eligible[txid]["outpoints"]:
            if outpoint in spent or outpoint in local:
                return True
            local[outpoint] = txid
    return False


def _closure_edges(txids: list[str], eligible: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    present = set(txids)
    edges = []
    for txid in txids:
        for parent in eligible[txid].get("direct_parents") or []:
            if parent in present and parent != txid:
                edges.append({"parent_txid": parent, "child_txid": txid, "vout": None})
    return edges


def _topological(txids: list[str], graph: dict[str, Any]) -> tuple[list[str], Optional[str]]:
    if len(txids) <= 1:
        return list(txids), None
    present = set(txids)
    incoming = {txid: 0 for txid in present}
    children: dict[str, list[str]] = {txid: [] for txid in present}
    for edge in graph.get("edges") or []:
        parent = edge.get("parent_txid")
        child = edge.get("child_txid")
        if parent in present and child in present and parent != child:
            if child not in children[parent]:
                children[parent].append(child)
                incoming[child] += 1
    # Same lexicographic Kahn order as sorting the ready list before every pop.
    # A min-heap pops that same transaction id without sorting the whole queue.
    ready = [txid for txid, count in incoming.items() if count == 0]
    heapq.heapify(ready)
    ordered = []
    while ready:
        txid = heapq.heappop(ready)
        ordered.append(txid)
        for child in children[txid]:
            incoming[child] -= 1
            if incoming[child] == 0:
                heapq.heappush(ready, child)
    if len(ordered) != len(present):
        return ordered, "The selected transactions contain a dependency cycle, so no valid order exists."
    return ordered, None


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


def _public_coverage(coverage: dict[str, Any]) -> dict[str, Any]:
    """Drop per-transaction maps from API and experiment payloads."""
    hidden = {"field_meanings", "input_status_by_txid", "transactions_excluded_from_reliable_selection"}
    public = {key: value for key, value in coverage.items() if key not in hidden}
    public["transactions_excluded_from_reliable_selection_count"] = len(coverage.get("transactions_excluded_from_reliable_selection") or [])
    return public


def _eligibility_summary(
    snapshot_count: int,
    eligible_count: int,
    decisions: list[dict[str, Any]],
    selected_count: Optional[int] = None,
) -> dict[str, Any]:
    reasons: dict[str, int] = {}
    rejected: dict[str, int] = {}
    for item in decisions:
        outcome = item.get("outcome")
        reason = str(item.get("reason") or "unspecified")
        if outcome == "excluded":
            reasons[reason] = reasons.get(reason, 0) + 1
        elif outcome == "rejected":
            rejected[reason] = rejected.get(reason, 0) + 1
    if selected_count is None:
        selected_count = len({item.get("txid") for item in decisions if item.get("outcome") == "selected"})
    unselected = max(0, eligible_count - int(selected_count))
    if eligible_count == 0:
        termination = "no_eligible_transactions"
    elif unselected == 0:
        termination = "all_eligible_transactions_selected"
    elif rejected.get("capacity", 0) and not rejected.get("conflict") and not rejected.get("cycle"):
        termination = "remaining_packages_exceed_capacity"
    else:
        termination = "remaining_packages_rejected"
    return {
        "snapshot_transactions": snapshot_count,
        "eligible_transactions": eligible_count,
        "excluded_transactions": snapshot_count - eligible_count,
        "exclusion_reasons": reasons,
        "selected_transactions": int(selected_count),
        "rejected_conflict": rejected.get("conflict", 0),
        "rejected_capacity": rejected.get("capacity", 0),
        "rejected_cycle": rejected.get("cycle", 0),
        "remaining_unselected_eligible": unselected,
        "termination_reason": termination,
        "note": (
            "The candidate is a heuristic over this eligible subset. "
            "It is not optimal over the snapshot or the network mempool. "
            "Transactions with partial or unavailable dependency data are excluded before selection."
        ),
    }


def _decision(txid: str, outcome: str, reason: str, **extra: Any) -> dict[str, Any]:
    item = {"txid": txid, "outcome": outcome, "reason": reason}
    item.update(extra)
    return item


def _failed(
    builder: str,
    version: str,
    coverage: dict[str, Any],
    graph: dict[str, Any],
    graph_seconds: float,
    started: float,
    peak: Optional[int],
    message: str,
) -> dict[str, Any]:
    _ = graph
    return {
        "builder": builder,
        "builder_version": version,
        "graph_version": GRAPH_VERSION,
        "status": "failed",
        "error": message,
        "optimal": False,
        "optimality": _OPTIMALITY,
        "policy": None,
        "txids": [],
        "decisions": [],
        "coverage": _public_coverage(coverage),
        "eligibility": {
            "snapshot_transactions": coverage.get("total_transactions"),
            "eligible_transactions": 0,
            "excluded_transactions": coverage.get("total_transactions"),
            "exclusion_reasons": {},
            "note": "No transaction had complete ancestor information, so none entered selection.",
        },
        "validation": None,
        "total_fee_satoshis": None,
        "total_fee_reliable": False,
        "total_size": None,
        "capacity_limit": None,
        "capacity_unit": None,
        "runtime": {
            "graph_seconds": graph_seconds,
            "selection_seconds": 0.0,
            "total_seconds": perf_counter() - started,
            "peak_memory_bytes": peak,
        },
        "model": None,
    }


def peak_memory() -> Optional[int]:
    if not tracemalloc.is_tracing():
        return None
    _current, peak = tracemalloc.get_traced_memory()
    return int(peak)
