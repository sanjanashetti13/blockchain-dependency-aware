"""AI-seeded ancestor selection plus a bounded fee-increasing local repair.

The seed is the existing dependency-aware hybrid-score selector. Repair may
replace selected transactions with another dependency-complete package only
when the new set has a strictly higher total fee and still passes the same
capacity, dependency, and conflict checks. This is a heuristic. It does not
claim an optimum.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Optional

from candidate_validation import validate_candidate
from data_contract import GRAPH_VERSION, dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import (
    ML_VERSION,
    _OPTIMALITY,
    _eligibility_summary,
    _eligible,
    _package_conflicts,
    _public_coverage,
    _rows,
    _topological,
    select_dependency_ml,
)

BUILDER = "hybrid_repair"
VERSION = "hybrid-local-repair-1"
POLICY = "ai_seed_local_fee_repair"
DEFAULT_MAX_ITERATIONS = 25
DEFAULT_MAX_CANDIDATES = 40
DEFAULT_MAX_DROP_PACKAGES = 12
DEFAULT_TIME_LIMIT_SECONDS = 20.0
DEFAULT_PATIENCE = 1


def incremental_package(
    head: str,
    selected: set[str],
    eligible: dict[str, dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Fee and size of a dependency closure, excluding ancestors already selected.

    Returns None when the closure is not entirely eligible. An ancestor that is
    already selected contributes nothing to the incremental fee or size.
    """
    item = eligible.get(head)
    if item is None:
        return None
    closure = set(item["closure"])
    if any(txid not in eligible for txid in closure):
        return None
    added = closure - selected
    return {
        "closure": sorted(closure),
        "added": sorted(added),
        "incremental_fee_satoshis": sum(float(eligible[txid]["fee"]) for txid in added),
        "incremental_size": sum(float(eligible[txid]["size"]) for txid in added),
        "already_selected": sorted(closure & selected),
    }


def select_hybrid_repair(
    frame,
    capacity: dict[str, Any],
    scores: dict[str, float],
    *,
    model: dict[str, Any],
    graph: Optional[dict[str, Any]] = None,
    limits: Optional[dict[str, Any]] = None,
    seed_txids: Optional[list[str]] = None,
    engine: str = "cached",
    adaptive: bool = False,
    trace_memory: bool = True,
) -> dict[str, Any]:
    """Build an AI package block, then accept only fee-increasing feasible repairs.

    ``engine="original"`` keeps the first repair implementation for comparison.
    ``engine="cached"`` uses the same acceptance rule with package totals cached
    for the current selection. ``adaptive=True`` shrinks the search budget as
    the pool grows unless a limit is set explicitly.
    """
    if engine not in {"original", "cached"}:
        raise ValueError("engine must be 'original' or 'cached'.")
    started = perf_counter()
    bounds = _limits(limits, pool_size=len(frame) if hasattr(frame, "__len__") else None, adaptive=adaptive)
    seed_started = perf_counter()
    seeded = _seed(frame, capacity, scores, model, graph, seed_txids, trace_memory=trace_memory)
    seed_seconds = perf_counter() - seed_started
    if seeded.get("status") != "success":
        seeded = dict(seeded)
        seeded["builder"] = BUILDER
        seeded["builder_version"] = VERSION
        seeded["policy"] = POLICY
        seeded["optimal"] = False
        seeded["repair"] = _repair_report(bounds, 0, 0, 0, None, None, "seed_not_successful", False)
        runtime = dict(seeded.get("runtime") or {})
        runtime["seed_seconds"] = seed_seconds
        runtime["repair_seconds"] = 0.0
        runtime["timing_scope"] = _timing_scope(bool(seed_txids))
        seeded["runtime"] = runtime
        return seeded

    built = graph if graph is not None else build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, built)
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    eligible, _decisions = _eligible(rows, nodes, coverage["input_status_by_txid"], capacity, _value_of(scores))
    current = [str(txid) for txid in seeded.get("txids") or []]
    current_fee = _fee(current, eligible)
    repair_started = perf_counter()
    repair_fn = _repair if engine == "original" else _repair_cached
    repaired, report = repair_fn(current, eligible, built, frame, rows, capacity, scores, bounds, current_fee)
    repair_seconds = perf_counter() - repair_started
    report["engine"] = engine
    report["adaptive"] = adaptive
    ordered, order_error = _topological(repaired, built)
    validation = validate_candidate(frame, ordered, capacity, built, rows=rows)
    if order_error or validation.get("status") not in {"pass", "empty"}:
        ordered = current
        validation = validate_candidate(frame, ordered, capacity, built, rows=rows)
        report = dict(report)
        report["reverted_to_seed"] = True
        report["stopped_reason"] = "final_validation_failed"
    result = dict(seeded)
    result.update({
        "builder": BUILDER,
        "builder_version": VERSION,
        "graph_version": GRAPH_VERSION,
        "status": "success" if validation.get("status") in {"pass", "empty"} else "failed",
        "error": None if validation.get("status") in {"pass", "empty"} else "The repaired candidate failed validation.",
        "optimal": False,
        "optimality": _OPTIMALITY,
        "policy": POLICY,
        "txids": ordered,
        "validation": validation,
        "total_fee_satoshis": validation.get("total_fee_satoshis") if validation.get("total_fee_reliable") else None,
        "total_fee_reliable": bool(validation.get("total_fee_reliable")),
        "total_size": validation.get("total_size"),
        "eligibility": _eligibility_summary(len(rows), len(eligible), result.get("decisions") or [], len(ordered)),
        "coverage": _public_coverage(coverage),
        "repair": report,
        "seed_builder_version": seeded.get("builder_version") or ML_VERSION,
        "runtime": _runtime(seeded, seed_seconds, repair_seconds, bool(seed_txids), started),
    })
    result["runtime"]["repair_validation_seconds"] = report.get("validation_seconds")
    result["runtime"]["repair_validations"] = report.get("validations")
    result["runtime"]["engine"] = engine
    result["runtime"]["adaptive"] = adaptive
    return result


def _seed(frame, capacity, scores, model, graph, seed_txids: Optional[list[str]], *, trace_memory: bool = True) -> dict[str, Any]:
    if seed_txids:
        built = graph if graph is not None else build_dependency_graph(frame)
        ordered, order_error = _topological([str(txid) for txid in seed_txids], built)
        validation = validate_candidate(frame, ordered, capacity, built, rows=_rows(frame))
        if not order_error and validation.get("status") in {"pass", "empty"}:
            return {
                "builder": "dependency_ml",
                "builder_version": ML_VERSION,
                "status": "success",
                "txids": ordered,
                "validation": validation,
                "total_fee_satoshis": validation.get("total_fee_satoshis"),
                "total_fee_reliable": bool(validation.get("total_fee_reliable")),
                "total_size": validation.get("total_size"),
                "decisions": [],
                "model": model,
                "runtime": {"peak_memory_bytes": None, "selection_seconds": 0.0, "total_seconds": 0.0},
                "seed_source": "provided_ai_selection",
            }
    seeded = select_dependency_ml(frame, capacity, scores, model=model, graph=graph, trace_memory=trace_memory)
    seeded["seed_source"] = "dependency_ml"
    return seeded


def _idle_stop(idle: int, reason: str, patience: int, bounds: dict[str, Any]) -> tuple[bool, str]:
    """Stop after patience or an explicit run of iterations with no accepted fee increase."""
    if reason == "time_limit":
        return False, reason
    if idle >= patience:
        return True, "no_improving_candidate"
    stagnation = bounds.get("stagnation_attempts")
    if stagnation is not None and idle >= int(stagnation):
        return True, "stagnation"
    return False, reason


def _repair(
    selected: list[str],
    eligible: dict[str, dict[str, Any]],
    graph: dict[str, Any],
    frame,
    rows: dict[str, dict[str, Any]],
    capacity: dict[str, Any],
    scores: dict[str, float],
    bounds: dict[str, Any],
    initial_fee: float,
) -> tuple[list[str], dict[str, Any]]:
    current = list(selected)
    accepted = 0
    rejected = 0
    reason = "no_improving_candidate"
    deadline = perf_counter() + float(bounds["time_limit_seconds"])
    children: dict[str, list[str]] = {txid: [] for txid in eligible}
    for txid, item in eligible.items():
        for parent in item["direct_parents"]:
            if parent in children:
                children[parent].append(txid)
    limit = float(capacity.get("limit") or 0)
    patience = max(1, int(bounds.get("patience", DEFAULT_PATIENCE)))
    idle = 0
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    validation_seconds = 0.0
    validations = 0
    trajectory = [{"event": "seed", "fee_satoshis": initial_fee}]
    best_fee = float(initial_fee)
    best_ids = list(current)
    for _iteration in range(int(bounds["max_iterations"])):
        if perf_counter() >= deadline:
            reason = "time_limit"
            break
        chosen = None
        chosen_fee = _fee(current, eligible)
        considered = 0
        for head in _candidate_order(eligible, set(current), scores):
            if considered >= int(bounds["max_candidates"]) or perf_counter() >= deadline:
                if perf_counter() >= deadline:
                    reason = "time_limit"
                break
            considered += 1
            proposal = _proposal(head, set(current), eligible, children, limit, int(bounds.get("max_drop_packages", DEFAULT_MAX_DROP_PACKAGES)))
            if proposal is None:
                rejected += 1
                continue
            ordered, order_error = _topological(sorted(proposal), graph)
            if order_error:
                rejected += 1
                continue
            started_validation = perf_counter()
            validation = validate_candidate(frame, ordered, capacity, graph, rows=rows, nodes=nodes)
            validation_seconds += perf_counter() - started_validation
            validations += 1
            fee = float(validation.get("total_fee_satoshis") or 0)
            if validation.get("status") not in {"pass", "empty"} or fee <= chosen_fee + 1e-9:
                rejected += 1
                continue
            chosen = ordered
            chosen_fee = fee
        if chosen is None:
            idle += 1
            stop, reason = _idle_stop(idle, reason, patience, bounds)
            if stop:
                break
            continue
        idle = 0
        if chosen_fee > best_fee + 1e-9:
            best_fee = float(chosen_fee)
            best_ids = list(chosen)
            trajectory.append({"event": "accepted", "fee_satoshis": best_fee, "iteration": _iteration + 1})
        current = list(best_ids)
        accepted += 1
        reason = "iteration_limit" if accepted >= int(bounds["max_iterations"]) else "no_improving_candidate"
    report_bounds = dict(bounds)
    report_bounds["_fee_trajectory"] = trajectory
    report_bounds["_best_fee_satoshis"] = best_fee
    return list(best_ids), _repair_report(
        report_bounds,
        accepted,
        rejected,
        len(best_ids),
        initial_fee,
        best_fee,
        reason,
        False,
        validation_seconds,
        validations,
    )


def _proposal(
    head: str,
    selected: set[str],
    eligible: dict[str, dict[str, Any]],
    children: dict[str, list[str]],
    limit: float,
    max_drop_packages: int = DEFAULT_MAX_DROP_PACKAGES,
) -> Optional[set[str]]:
    package = incremental_package(head, selected, eligible)
    if package is None:
        return None
    added = set(package["added"])
    if not added:
        return None
    if _package_conflicts(sorted(added), eligible, {}):
        return None
    needed = set(package["closure"])
    removed_conflicts: set[str] = set()
    spent = {}
    for txid in selected:
        for outpoint in eligible.get(txid, {}).get("outpoints") or []:
            spent.setdefault(outpoint, txid)
    for txid in added:
        for outpoint in eligible[txid]["outpoints"]:
            owner = spent.get(outpoint)
            if owner and owner not in needed:
                removed_conflicts.add(owner)
    removed_conflicts.update(_descendants(removed_conflicts, selected, added, children))
    if removed_conflicts & needed:
        return None
    best: Optional[set[str]] = None
    best_fee = _fee(sorted(selected), eligible)
    for extra in _drop_options(selected, needed, children, eligible, max_drop_packages):
        removed = (removed_conflicts | extra) - needed
        proposed = (selected - removed) | added
        if any(txid not in eligible for txid in proposed):
            continue
        if sum(float(eligible[txid]["size"]) for txid in proposed) > limit + 1e-9:
            continue
        if _package_conflicts(sorted(proposed), eligible, {}):
            continue
        fee = _fee(sorted(proposed), eligible)
        if fee > best_fee + 1e-9 and (best is None or fee > _fee(sorted(best), eligible) + 1e-9):
            best = proposed
            best_fee = fee
    return best


def _drop_options(
    selected: set[str],
    needed: set[str],
    children: dict[str, list[str]],
    eligible: dict[str, dict[str, Any]],
    max_drop_packages: int = DEFAULT_MAX_DROP_PACKAGES,
) -> list[set[str]]:
    """Removal sets for one candidate: nothing, one cheap package, or everything else.

    At most twelve individual packages are tried, cheapest fee first, plus the
    single option that drops every selected transaction outside the new closure.
    """
    options = [set()]
    outside = {txid for txid in selected if txid not in needed}
    options.append(set(outside))
    roots = sorted(outside, key=lambda txid: (float(eligible[txid]["fee"]), txid))[: max(0, int(max_drop_packages))]
    seen: set[frozenset[str]] = {frozenset(), frozenset(outside)}
    for root in roots:
        removed = {root}
        removed.update(_descendants({root}, selected, needed, children))
        removed -= needed
        frozen = frozenset(removed)
        if frozen in seen:
            continue
        seen.add(frozen)
        options.append(removed)
    return options


def _descendants(
    roots: set[str],
    selected: set[str],
    protected: set[str],
    children: dict[str, list[str]],
) -> set[str]:
    found: set[str] = set()
    stack = list(roots)
    while stack:
        parent = stack.pop()
        for child in children.get(parent) or []:
            if child in selected and child not in protected and child not in found:
                found.add(child)
                stack.append(child)
    return found


def _candidate_order(
    eligible: dict[str, dict[str, Any]],
    selected: set[str],
    scores: dict[str, float],
) -> list[str]:
    def key(txid: str) -> tuple[float, str]:
        try:
            score = float(scores.get(txid, 0.0))
        except (TypeError, ValueError):
            score = 0.0
        if score != score:
            score = 0.0
        return (-score, txid)

    return sorted((txid for txid in eligible if txid not in selected), key=key)


def _fee(txids: list[str], eligible: dict[str, dict[str, Any]]) -> float:
    return sum(float(eligible[txid]["fee"]) for txid in txids if txid in eligible)


def _value_of(scores: dict[str, float]):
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

    return value_of


def _limits(
    limits: Optional[dict[str, Any]],
    pool_size: Optional[int] = None,
    adaptive: bool = False,
) -> dict[str, Any]:
    supplied = dict(limits or {})
    defaults = _adaptive_defaults(pool_size) if adaptive else {
        "max_iterations": DEFAULT_MAX_ITERATIONS,
        "max_candidates": DEFAULT_MAX_CANDIDATES,
        "max_drop_packages": DEFAULT_MAX_DROP_PACKAGES,
        "time_limit_seconds": DEFAULT_TIME_LIMIT_SECONDS,
        "patience": DEFAULT_PATIENCE,
        "stagnation_attempts": None,
    }
    for key, value in defaults.items():
        supplied.setdefault(key, value)
    return {
        "max_iterations": int(supplied["max_iterations"]),
        "max_candidates": int(supplied["max_candidates"]),
        "max_drop_packages": int(supplied["max_drop_packages"]),
        "time_limit_seconds": float(supplied["time_limit_seconds"]),
        "patience": int(supplied["patience"]),
        "stagnation_attempts": None if supplied.get("stagnation_attempts") is None else int(supplied["stagnation_attempts"]),
        "budget_basis": "pool_size_tier" if adaptive else "explicit_or_default",
    }


def _adaptive_defaults(pool_size: Optional[int]) -> dict[str, Any]:
    """Smaller search for larger pools. Constraints are unchanged."""
    count = 0 if pool_size is None else int(pool_size)
    if count >= 75_000:
        iterations, candidates, drops, seconds = 3, 8, 4, 8.0
    elif count >= 20_000:
        iterations, candidates, drops, seconds = 5, 12, 6, 12.0
    elif count >= 5_000:
        iterations, candidates, drops, seconds = 8, 16, 8, 15.0
    else:
        iterations, candidates, drops, seconds = (
            DEFAULT_MAX_ITERATIONS,
            DEFAULT_MAX_CANDIDATES,
            DEFAULT_MAX_DROP_PACKAGES,
            DEFAULT_TIME_LIMIT_SECONDS,
        )
    return {
        "max_iterations": iterations,
        "max_candidates": candidates,
        "max_drop_packages": drops,
        "time_limit_seconds": seconds,
        "patience": DEFAULT_PATIENCE,
        "stagnation_attempts": DEFAULT_PATIENCE,
    }


def _repair_report(
    bounds: dict[str, Any],
    accepted: int,
    rejected: int,
    selected_count: int,
    initial_fee: Optional[float],
    final_fee: Optional[float],
    stopped_reason: str,
    reverted: bool,
    validation_seconds: float = 0.0,
    validations: int = 0,
) -> dict[str, Any]:
    return {
        "max_iterations": bounds["max_iterations"],
        "max_candidates": bounds["max_candidates"],
        "max_drop_packages": bounds.get("max_drop_packages", DEFAULT_MAX_DROP_PACKAGES),
        "time_limit_seconds": bounds["time_limit_seconds"],
        "patience": bounds.get("patience", DEFAULT_PATIENCE),
        "stagnation_attempts": bounds.get("stagnation_attempts"),
        "budget_basis": bounds.get("budget_basis", "explicit_or_default"),
        "accepted": accepted,
        "rejected": rejected,
        "selected_count": selected_count,
        "initial_fee_satoshis": initial_fee,
        "final_fee_satoshis": final_fee,
        "stopped_reason": stopped_reason,
        "reverted_to_seed": reverted,
        "validation_seconds": round(validation_seconds, 6),
        "validations": validations,
        "fee_trajectory": list(bounds.get("_fee_trajectory") or []),
        "best_fee_satoshis": bounds.get("_best_fee_satoshis"),
        "candidates_considered": bounds.get("_candidates_considered"),
        "feasible_candidates": bounds.get("_feasible_candidates"),
        "candidate_generation_seconds": bounds.get("_candidate_generation_seconds"),
        "acceptance_rule": "A repair is kept only when total fees strictly increase and validation status is pass or empty.",
        "optimal": False,
        "optimality": "Heuristic. A time limit returns the best feasible block found so far and does not establish an optimum.",
    }


def _runtime(seeded: dict[str, Any], seed_seconds: float, repair_seconds: float, reused_seed: bool, started: float) -> dict[str, Any]:
    base = dict(seeded.get("runtime") or {})
    base["seed_seconds"] = round(seed_seconds, 6)
    base["repair_seconds"] = round(repair_seconds, 6)
    base["selection_seconds"] = round(seed_seconds + repair_seconds, 6)
    base["total_seconds"] = round(perf_counter() - started, 6)
    base["timing_scope"] = _timing_scope(reused_seed)
    base["seed_reused"] = reused_seed
    base["timing_boundaries"] = {
        "seed_seconds": "Ancestor-package seed selection, or validation of a supplied seed.",
        "repair_seconds": "Local repair loop, including candidate validation.",
        "selection_seconds": "seed_seconds plus repair_seconds.",
        "total_seconds": "select_hybrid_repair wall time. Excludes graph construction when a graph is supplied and excludes scoring done by the caller.",
        "peak_memory_bytes": "tracemalloc peak from the seed selector when it started tracing. Not process RSS.",
    }
    return base


def _timing_scope(reused_seed: bool) -> str:
    if reused_seed:
        return (
            "Repair loop only. The seed transaction IDs were supplied by the existing AI builder "
            "and were not selected again. Graph construction is excluded when a graph is supplied."
        )
    return (
        "AI package selection plus the local-repair loop. Graph construction is excluded when a "
        "graph is supplied. This is not an end-to-end API time."
    )


def _repair_cached(
    selected: list[str],
    eligible: dict[str, dict[str, Any]],
    graph: dict[str, Any],
    frame,
    rows: dict[str, dict[str, Any]],
    capacity: dict[str, Any],
    scores: dict[str, float],
    bounds: dict[str, Any],
    initial_fee: float,
) -> tuple[list[str], dict[str, Any]]:
    """Same acceptance rule as _repair, with closure totals reused until the selection changes."""
    current = list(selected)
    accepted = 0
    rejected = 0
    reason = "no_improving_candidate"
    deadline = perf_counter() + float(bounds["time_limit_seconds"])
    children: dict[str, list[str]] = {txid: [] for txid in eligible}
    for txid, item in eligible.items():
        for parent in item["direct_parents"]:
            if parent in children:
                children[parent].append(txid)
    limit = float(capacity.get("limit") or 0)
    patience = max(1, int(bounds.get("patience", DEFAULT_PATIENCE)))
    idle = 0
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    ranked = _candidate_order(eligible, set(), scores)
    fees = {txid: float(item["fee"]) for txid, item in eligible.items()}
    sizes = {txid: float(item["size"]) for txid, item in eligible.items()}
    validation_seconds = 0.0
    validations = 0
    trajectory = [{"event": "seed", "fee_satoshis": initial_fee}]
    best_fee = float(initial_fee)
    best_ids = list(current)
    candidate_generation_seconds = 0.0
    candidates_considered = 0
    feasible_candidates = 0
    for _iteration in range(int(bounds["max_iterations"])):
        if perf_counter() >= deadline:
            reason = "time_limit"
            break
        selected_set = set(current)
        totals = _closure_totals(eligible, selected_set, fees, sizes)
        current_fee = sum(fees[txid] for txid in current if txid in fees)
        current_size = sum(sizes[txid] for txid in current if txid in sizes)
        spent = _spent_index(selected_set, eligible)
        found: list[tuple[float, int, set[str]]] = []
        considered = 0
        for head in ranked:
            if head in selected_set:
                continue
            if considered >= int(bounds["max_candidates"]) or perf_counter() >= deadline:
                if perf_counter() >= deadline:
                    reason = "time_limit"
                break
            considered += 1
            candidates_considered += 1
            generation_started = perf_counter()
            proposal = _proposal_cached(
                head,
                selected_set,
                eligible,
                children,
                limit,
                int(bounds.get("max_drop_packages", DEFAULT_MAX_DROP_PACKAGES)),
                totals,
                fees,
                sizes,
                current_fee,
                current_size,
                spent,
            )
            candidate_generation_seconds += perf_counter() - generation_started
            if proposal is None:
                rejected += 1
                continue
            local_fee, proposed = proposal
            if local_fee <= current_fee + 1e-9:
                rejected += 1
                continue
            feasible_candidates += 1
            found.append((local_fee, considered, proposed))
        found.sort(key=lambda item: (-item[0], item[1]))
        chosen = None
        chosen_fee = current_fee
        for local_fee, _order, proposed in found:
            if local_fee <= chosen_fee + 1e-9:
                break
            ordered, order_error = _topological(sorted(proposed), graph)
            if order_error:
                rejected += 1
                continue
            started_validation = perf_counter()
            validation = validate_candidate(frame, ordered, capacity, graph, rows=rows, nodes=nodes)
            validation_seconds += perf_counter() - started_validation
            validations += 1
            fee = float(validation.get("total_fee_satoshis") or 0)
            if validation.get("status") not in {"pass", "empty"} or fee <= chosen_fee + 1e-9:
                rejected += 1
                continue
            chosen = ordered
            chosen_fee = fee
            if fee + 1e-6 >= local_fee:
                break
        if chosen is None:
            idle += 1
            stop, reason = _idle_stop(idle, reason, patience, bounds)
            if stop:
                break
            continue
        idle = 0
        if chosen_fee > best_fee + 1e-9:
            best_fee = float(chosen_fee)
            best_ids = list(chosen)
            trajectory.append({"event": "accepted", "fee_satoshis": best_fee, "iteration": _iteration + 1})
        current = list(best_ids)
        accepted += 1
        reason = "iteration_limit" if accepted >= int(bounds["max_iterations"]) else "no_improving_candidate"
    report_bounds = dict(bounds)
    report_bounds["_fee_trajectory"] = trajectory
    report_bounds["_best_fee_satoshis"] = best_fee
    report_bounds["_candidate_generation_seconds"] = round(candidate_generation_seconds, 6)
    report_bounds["_candidates_considered"] = candidates_considered
    report_bounds["_feasible_candidates"] = feasible_candidates
    return list(best_ids), _repair_report(
        report_bounds,
        accepted,
        rejected,
        len(best_ids),
        initial_fee,
        best_fee,
        reason,
        False,
        validation_seconds,
        validations,
    )


def _closure_totals(
    eligible: dict[str, dict[str, Any]],
    selected: set[str],
    fees: dict[str, float],
    sizes: dict[str, float],
) -> dict[str, tuple[float, float, float, float, set[str]]]:
    totals = {}
    for txid, item in eligible.items():
        closure = set(item["closure"])
        fee = 0.0
        size = 0.0
        selected_fee = 0.0
        selected_size = 0.0
        for member in closure:
            member_fee = fees[member]
            member_size = sizes[member]
            fee += member_fee
            size += member_size
            if member in selected:
                selected_fee += member_fee
                selected_size += member_size
        totals[txid] = (fee, size, selected_fee, selected_size, closure)
    return totals


def _spent_index(selected: set[str], eligible: dict[str, dict[str, Any]]) -> dict[tuple[str, int], str]:
    spent: dict[tuple[str, int], str] = {}
    for txid in selected:
        for outpoint in eligible.get(txid, {}).get("outpoints") or []:
            spent.setdefault(outpoint, txid)
    return spent


def _proposal_cached(
    head: str,
    selected: set[str],
    eligible: dict[str, dict[str, Any]],
    children: dict[str, list[str]],
    limit: float,
    max_drop_packages: int,
    totals: dict[str, tuple[float, float, float, float, set[str]]],
    fees: dict[str, float],
    sizes: dict[str, float],
    current_fee: float,
    current_size: float,
    spent: dict[tuple[str, int], str],
) -> Optional[tuple[float, set[str]]]:
    package = totals.get(head)
    if package is None:
        return None
    closure_fee, closure_size, selected_fee, selected_size, closure = package
    added = closure - selected
    if not added:
        return None
    if _package_conflicts(list(added), eligible, {}):
        return None
    removed_conflicts: set[str] = set()
    for txid in added:
        for outpoint in eligible[txid]["outpoints"]:
            owner = spent.get(outpoint)
            if owner and owner not in closure:
                removed_conflicts.add(owner)
    removed_conflicts.update(_descendants(removed_conflicts, selected, added, children))
    if removed_conflicts & closure:
        return None
    added_fee = closure_fee - selected_fee
    added_size = closure_size - selected_size
    best: Optional[set[str]] = None
    best_fee = current_fee
    for extra in _drop_options(selected, closure, children, eligible, max_drop_packages):
        removed = (removed_conflicts | extra) - closure
        proposed_size = current_size - sum(sizes[txid] for txid in removed) + added_size
        if proposed_size > limit + 1e-9:
            continue
        proposed = (selected - removed) | added
        if any(txid not in eligible for txid in proposed):
            continue
        if _package_conflicts(list(proposed), eligible, {}):
            continue
        proposed_fee = current_fee - sum(fees[txid] for txid in removed) + added_fee
        if proposed_fee > best_fee + 1e-9:
            best = proposed
            best_fee = proposed_fee
    if best is None:
        return None
    return best_fee, best
