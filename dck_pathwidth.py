"""Pathwidth dynamic program for MaxDCK.

This is the journal algorithm of Meybodi, Goharshady, Hooshmandasl, and
Shakiba, Journal of Combinatorial Optimization 49 (2025),
DOI 10.1007/s10878-024-01249-0, Section 6, Theorem 5.

A nice path decomposition has no join bags. The transitions implemented
here are only the paper's leaf, introduce, and forget cases:

- leaf: dp[empty, kappa] = 0
- introduce sigma:
    reject M when a dependency or conflict in the bag is violated, or when
    the bag selection weighs more than kappa;
    otherwise dp[b, M, kappa] = dp[child, M without sigma, kappa - W(sigma)] + V(sigma)
    if sigma is selected, and dp[child, M, kappa] otherwise
- forget sigma: dp[b, M, kappa] = max(dp[child, M, kappa], dp[child, M with sigma, kappa])
- answer: maximum dp[root, M, k]

The objective is the sum of transaction fees. A greedy selection is never
returned from this module.
"""

from __future__ import annotations

from time import perf_counter, process_time
from typing import Any, Optional

import tracemalloc

from candidate_validation import validate_candidate
from data_contract import GRAPH_VERSION, dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import _eligible, _rows
from path_decomposition import (
    EXACT_LAYOUT_MAX_VERTICES,
    decomposition_width,
    minimum_path_decomposition,
    nice_path_decomposition,
    path_union_decomposition,
    undirected_edge,
    validate_path_decomposition,
)


SOLVER_VERSION = "pathwidth-maxdck-journal-theorem5-1"
SENTINEL = -10**18
DEFAULT_STATE_LIMIT = 2_000_000
DEFAULT_TIME_LIMIT_SECONDS = 5.0


def solve_max_dck(
    instance: dict[str, Any],
    bags: Optional[list[list[str]]] = None,
    *,
    state_limit: int = DEFAULT_STATE_LIMIT,
    time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
) -> dict[str, Any]:
    """Solve one integer MaxDCK instance on one path decomposition."""
    started = perf_counter()
    error = _validate_instance(instance)
    if error:
        return _stopped("malformed", error, started)
    items = list(instance["items"])
    if not items:
        return _empty_success(int(instance["capacity"]), started)
    dependencies = [(str(left), str(right)) for left, right in instance["dependencies"]]
    conflicts = [undirected_edge(str(left), str(right)) for left, right in instance["conflicts"]]
    edges = [undirected_edge(left, right) for left, right in dependencies] + conflicts
    decomposition_started = perf_counter()
    found = _resolve_decomposition(items, edges, bags)
    decomposition_seconds = perf_counter() - decomposition_started
    if found.get("status") != "ready":
        result = _stopped(str(found["status"]), str(found["reason"]), started)
        result["runtime"]["decomposition_seconds"] = decomposition_seconds
        result["decomposition"] = {
            "method": None,
            "width": None,
            "minimum_width_proven": False,
            "bags": None,
            "nice_bags": None,
            "note": "No path decomposition was produced. Width was not estimated.",
        }
        return result
    ready_bags = found["bags"]
    check = validate_path_decomposition(items, edges, ready_bags)
    if check:
        result = _stopped("malformed", check, started)
        result["runtime"]["decomposition_seconds"] = decomposition_seconds
        return result
    steps = nice_path_decomposition(ready_bags)
    width = decomposition_width(ready_bags)
    capacity = int(instance["capacity"])
    estimate = _state_estimate(steps, capacity)
    if estimate > int(state_limit):
        result = _stopped(
            "unsupported",
            (
                f"The nice path decomposition needs about {estimate} DP states "
                f"at capacity {capacity} and width {width}, above the limit of {state_limit}. "
                "No solution was computed."
            ),
            started,
        )
        result["runtime"]["decomposition_seconds"] = decomposition_seconds
        result["decomposition"] = _decomposition_report(found, ready_bags, steps, width)
        return result
    tracing = not tracemalloc.is_tracing()
    if tracing:
        tracemalloc.start()
    try:
        solved = _dynamic_program(
            instance,
            steps,
            dependencies,
            conflicts,
            time_limit_seconds,
            process_time(),
        )
    finally:
        _current, peak = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, None)
        if tracing and tracemalloc.is_tracing():
            tracemalloc.stop()
    total = perf_counter() - started
    report = _decomposition_report(found, ready_bags, steps, width)
    runtime = {
        "decomposition_seconds": round(decomposition_seconds, 6),
        "dp_seconds": None if solved.get("dp_seconds") is None else round(float(solved["dp_seconds"]), 6),
        "total_seconds": round(total, 6),
        "peak_traced_bytes": peak,
        "state_count": solved.get("state_count"),
        "state_limit": int(state_limit),
        "time_limit_seconds": float(time_limit_seconds),
    }
    if solved["status"] != "success":
        return {
            "status": solved["status"],
            "reason": solved["reason"],
            "optimal": False,
            "exactness": solved["status"],
            "txids": [],
            "total_fee_satoshis": None,
            "total_size": None,
            "solver_version": SOLVER_VERSION,
            "decomposition": report,
            "runtime": runtime,
        }
    return {
        "status": "success",
        "reason": None,
        "optimal": True,
        "exactness": "exact",
        "txids": solved["txids"],
        "total_fee_satoshis": solved["total_fee_satoshis"],
        "total_size": solved["total_size"],
        "solver_version": SOLVER_VERSION,
        "objective": "sum of transaction fees",
        "paper_theorem": "Theorem 5, nice path decomposition, no join bags",
        "decomposition": report,
        "runtime": runtime,
        "capacity": capacity,
    }


def select_pathwidth_exact(
    frame,
    capacity: dict[str, Any],
    graph: Optional[dict[str, Any]] = None,
    *,
    state_limit: int = DEFAULT_STATE_LIMIT,
    time_limit_seconds: float = DEFAULT_TIME_LIMIT_SECONDS,
) -> dict[str, Any]:
    """Run MaxDCK on the eligible integer snapshot set.

    The dependency graph is read and not modified. A transaction that spends
    one outpoint more than once is removed, with any descendant that requires
    it, before the DP. Duplicate snapshot ids are not solved: the graph keeps
    the last row, and that collapsed row is not reported as an exact optimum.
    Non-integer sizes or an impractical state count produce an explicit
    non-exact status.
    """
    started = perf_counter()
    built = graph if graph is not None else build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, built)
    if not coverage.get("reliable_dependency_selection_possible"):
        return _frame_result(
            "unsupported",
            str(coverage.get("limitation") or "Dependency data is not reliable enough for an exact instance."),
            [],
            None,
            None,
            False,
            coverage,
            built,
            None,
            started,
        )
    duplicate_ids = sorted({
        str(issue.get("txid"))
        for issue in built.get("issues") or []
        if issue.get("type") == "duplicate_txid" and issue.get("txid")
    })
    if duplicate_ids:
        return _frame_result(
            "unsupported",
            (
                "Duplicate transaction ids are a snapshot boundary issue. "
                "The graph keeps the last row and does not prove which row is the transaction, "
                "so this call does not claim an exact MaxDCK optimum. "
                f"Duplicate ids: {duplicate_ids}."
            ),
            [],
            None,
            None,
            False,
            coverage,
            built,
            None,
            started,
        )
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    eligible, decisions = _eligible(rows, nodes, coverage["input_status_by_txid"], capacity, None)
    instance, transform_error, removed = _instance_from_eligible(eligible, built, capacity)
    decisions.extend(removed)
    eligible_count = len(instance.get("items") or []) if not transform_error else len(eligible)
    if transform_error:
        result = _frame_result("unsupported", transform_error, [], None, None, False, coverage, built, decisions, started)
        result["eligibility"] = _eligibility_summary(len(rows), eligible_count)
        return result
    solved = solve_max_dck(
        instance,
        state_limit=state_limit,
        time_limit_seconds=time_limit_seconds,
    )
    if solved["status"] != "success":
        result = _frame_result(
            solved["status"],
            solved.get("reason"),
            [],
            None,
            None,
            False,
            coverage,
            built,
            decisions,
            started,
            solved,
        )
        result["eligibility"] = _eligibility_summary(len(rows), eligible_count)
        return result
    ordered, order_error = _topological(solved["txids"], instance["dependencies"])
    validation = validate_candidate(frame, ordered, capacity, built, rows=rows)
    exact = (
        not order_error
        and validation.get("status") in {"pass", "empty"}
        and validation.get("conflict_free") is True
        and validation.get("within_capacity") is True
        and int(round(float(validation.get("total_fee_satoshis") or 0))) == int(solved["total_fee_satoshis"])
    )
    status = "success" if exact else "incomplete"
    reason = None if exact else (order_error or "The reconstructed candidate failed an independent check.")
    result = _frame_result(
        status,
        reason,
        ordered if exact else [],
        solved["total_fee_satoshis"] if exact else None,
        solved["total_size"] if exact else None,
        exact,
        coverage,
        built,
        decisions,
        started,
        solved,
        validation,
    )
    result["eligibility"] = _eligibility_summary(len(rows), eligible_count)
    return result


def _eligibility_summary(snapshot_count: int, eligible_count: int) -> dict[str, Any]:
    return {
        "snapshot_transactions": int(snapshot_count),
        "eligible_transactions": int(eligible_count),
        "excluded_transactions": int(snapshot_count) - int(eligible_count),
        "note": (
            "An exact result is the maximum fee over this eligible integer subset. "
            "It is not an optimum over unresolved transactions or the network mempool."
        ),
    }


def _dynamic_program(
    instance: dict[str, Any],
    steps: list[dict[str, object]],
    dependencies: list[tuple[str, str]],
    conflicts: list[tuple[str, str]],
    time_limit_seconds: float,
    marked: float,
) -> dict[str, Any]:
    fee = {str(key): int(value) for key, value in instance["fee"].items()}
    weight = {str(key): int(value) for key, value in instance["weight"].items()}
    capacity = int(instance["capacity"])
    previous = [0] * (capacity + 1)
    previous_vertices: tuple[str, ...] = ()
    choices: list[Optional[bytearray]] = []
    state_count = 0
    dp_started = perf_counter()
    for step in steps:
        if _cpu_budget_exceeded(marked, time_limit_seconds):
            return {
                "status": "incomplete",
                "reason": (
                    f"Stopped after the CPU time budget of {time_limit_seconds} seconds. "
                    "No partial solution is returned."
                ),
                "dp_seconds": perf_counter() - dp_started,
                "state_count": state_count,
            }
        vertices = tuple(step["vertices"])  # type: ignore[arg-type]
        kind = str(step["kind"])
        vertex = None if step["vertex"] is None else str(step["vertex"])
        index = {name: bit for bit, name in enumerate(vertices)}
        count = 1 << len(vertices)
        current = [SENTINEL] * (count * (capacity + 1))
        choice = bytearray(count * (capacity + 1))
        bag = set(vertices)
        dependency_bits = [
            (index[left], index[right])
            for left, right in dependencies
            if left in bag and right in bag
        ]
        conflict_bits = [
            (index[left], index[right])
            for left, right in conflicts
            if left in bag and right in bag
        ]
        subset_weight = [0] * count
        subset_fee = [0] * count
        for mask in range(count):
            total_weight = 0
            total_fee = 0
            for bit, name in enumerate(vertices):
                if mask & (1 << bit):
                    total_weight += weight[name]
                    total_fee += fee[name]
            subset_weight[mask] = total_weight
            subset_fee[mask] = total_fee
        if kind == "leaf":
            for kappa in range(capacity + 1):
                current[kappa] = 0
        elif kind == "introduce":
            introduced = str(vertex)
            bit = index[introduced]
            introduced_weight = weight[introduced]
            introduced_fee = fee[introduced]
            for mask in range(count):
                selected = (mask & (1 << bit)) != 0
                child_mask = _project(mask, vertices, previous_vertices)
                for kappa in range(capacity + 1):
                    if (kappa & 1023) == 0 and _cpu_budget_exceeded(marked, time_limit_seconds):
                        return _timed_out(time_limit_seconds, dp_started, state_count)
                    slot = mask * (capacity + 1) + kappa
                    if _violates(mask, dependency_bits, conflict_bits) or subset_weight[mask] > kappa:
                        current[slot] = SENTINEL
                        continue
                    if selected:
                        reduced = kappa - introduced_weight
                        if reduced < 0:
                            current[slot] = SENTINEL
                        else:
                            current[slot] = previous[child_mask * (capacity + 1) + reduced] + introduced_fee
                    else:
                        current[slot] = previous[child_mask * (capacity + 1) + kappa]
        elif kind == "forget":
            forgotten = str(vertex)
            forgotten_bit = previous_vertices.index(forgotten)
            for mask in range(count):
                child_without = _project(mask, vertices, previous_vertices)
                child_with = child_without | (1 << forgotten_bit)
                for kappa in range(capacity + 1):
                    if (kappa & 1023) == 0 and _cpu_budget_exceeded(marked, time_limit_seconds):
                        return _timed_out(time_limit_seconds, dp_started, state_count)
                    slot = mask * (capacity + 1) + kappa
                    without = previous[child_without * (capacity + 1) + kappa]
                    with_vertex = previous[child_with * (capacity + 1) + kappa]
                    if with_vertex > without:
                        current[slot] = with_vertex
                        choice[slot] = 1
                    else:
                        current[slot] = without
                        choice[slot] = 0
        else:
            return {
                "status": "malformed",
                "reason": f"Unsupported bag kind {kind}. Join bags are not part of the pathwidth algorithm.",
                "dp_seconds": perf_counter() - dp_started,
                "state_count": state_count,
            }
        state_count += count * (capacity + 1)
        choices.append(choice if kind == "forget" else None)
        previous = current
        previous_vertices = vertices
        _ = subset_fee
    root_vertices = tuple(steps[-1]["vertices"])  # type: ignore[arg-type]
    root_count = 1 << len(root_vertices)
    best_value = SENTINEL
    best_mask = 0
    for mask in range(root_count):
        value = previous[mask * (capacity + 1) + capacity]
        if value > best_value:
            best_value = value
            best_mask = mask
    if best_value <= SENTINEL // 2:
        return {
            "status": "incomplete",
            "reason": "The dynamic program produced no finite value at the root.",
            "dp_seconds": perf_counter() - dp_started,
            "state_count": state_count,
        }
    selected = _reconstruct(steps, choices, best_mask, capacity, weight)
    total_size = sum(weight[txid] for txid in selected)
    total_fee = sum(fee[txid] for txid in selected)
    if total_fee != best_value or total_size > capacity:
        return {
            "status": "incomplete",
            "reason": "Reconstructed fees or size do not match the DP value.",
            "dp_seconds": perf_counter() - dp_started,
            "state_count": state_count,
        }
    return {
        "status": "success",
        "txids": selected,
        "total_fee_satoshis": int(total_fee),
        "total_size": int(total_size),
        "dp_seconds": perf_counter() - dp_started,
        "state_count": state_count,
    }


def _cpu_budget_exceeded(cpu_marked: float, time_limit_seconds: float) -> bool:
    """The budget is process CPU time, not wall-clock time.

    A wall-clock limit expires when the machine is busy even though the DP has
    done less work. A non-positive limit still stops before any solution.
    """
    if time_limit_seconds <= 0:
        return True
    return process_time() - cpu_marked > time_limit_seconds


def _timed_out(time_limit_seconds: float, dp_started: float, state_count: int) -> dict[str, Any]:
    return {
        "status": "incomplete",
        "reason": (
            f"Stopped after the CPU time budget of {time_limit_seconds} seconds. "
            "No partial solution is returned."
        ),
        "dp_seconds": perf_counter() - dp_started,
        "state_count": state_count,
    }


def _violates(mask: int, dependencies: list[tuple[int, int]], conflicts: list[tuple[int, int]]) -> bool:
    for dependent, prerequisite in dependencies:
        if mask & (1 << dependent) and not mask & (1 << prerequisite):
            return True
    for left, right in conflicts:
        if mask & (1 << left) and mask & (1 << right):
            return True
    return False


def _project(mask: int, source: tuple[str, ...], target: tuple[str, ...]) -> int:
    target_index = {name: bit for bit, name in enumerate(target)}
    projected = 0
    for bit, name in enumerate(source):
        if mask & (1 << bit) and name in target_index:
            projected |= 1 << target_index[name]
    return projected


def _reconstruct(
    steps: list[dict[str, object]],
    choices: list[Optional[bytearray]],
    mask: int,
    kappa: int,
    weight: dict[str, int],
) -> list[str]:
    selected: list[str] = []
    full_capacity = kappa
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        kind = str(step["kind"])
        vertices = tuple(step["vertices"])  # type: ignore[arg-type]
        previous_vertices = tuple(steps[index - 1]["vertices"]) if index else ()
        if kind == "introduce":
            vertex = str(step["vertex"])
            bit = vertices.index(vertex)
            if mask & (1 << bit):
                selected.append(vertex)
                kappa -= weight[vertex]
            mask = _project(mask, vertices, previous_vertices)
        elif kind == "forget":
            vertex = str(step["vertex"])
            row = choices[index]
            if row is None:
                continue
            span = full_capacity + 1
            included = row[mask * span + kappa] == 1
            mask = _project(mask, vertices, previous_vertices)
            if included:
                mask |= 1 << previous_vertices.index(vertex)
        if kappa < 0:
            break
    return selected


def _resolve_decomposition(
    items: list[str],
    edges: list[tuple[str, str]],
    bags: Optional[list[list[str]]],
) -> dict[str, Any]:
    if bags is not None:
        return {"status": "ready", "bags": bags, "method": "supplied", "minimum_width": False}
    paths = path_union_decomposition(items, edges)
    if paths is not None:
        return {"status": "ready", "bags": paths["bags"], "method": paths["method"], "minimum_width": True}
    searched = minimum_path_decomposition(items, edges)
    if searched is None:
        return {
            "status": "unsupported",
            "reason": (
                f"No path decomposition was supplied, the conflict-dependency graph is not a disjoint union of paths, "
                f"and exact layout search stops after {EXACT_LAYOUT_MAX_VERTICES} vertices "
                f"(this graph has {len(items)}). Width was not estimated."
            ),
        }
    return {
        "status": "ready",
        "bags": searched["bags"],
        "method": searched["method"],
        "minimum_width": True,
    }


def _state_estimate(steps: list[dict[str, object]], capacity: int) -> int:
    total = 0
    for step in steps:
        vertices = step["vertices"]
        width = len(vertices) if isinstance(vertices, tuple) else 0
        total += (1 << width) * (capacity + 1)
    return total


def _decomposition_report(
    found: dict[str, Any],
    bags: list[list[str]],
    steps: list[dict[str, object]],
    width: int,
) -> dict[str, Any]:
    return {
        "method": found.get("method"),
        "width": width,
        "minimum_width_proven": bool(found.get("minimum_width")),
        "path_bags": len(bags),
        "nice_bags": len(steps),
        "note": (
            "Optimality is with respect to the DCK instance and this valid decomposition. "
            "A minimum pathwidth is claimed only when minimum_width_proven is true."
        ),
    }


def _validate_instance(instance: dict[str, Any]) -> Optional[str]:
    if not isinstance(instance, dict):
        return "The DCK instance is not an object."
    items = instance.get("items")
    if not isinstance(items, list) or any(not isinstance(item, str) or not item for item in items):
        return "Items must be a list of transaction ids."
    if len(items) != len(set(items)):
        return "Duplicate transaction ids."
    present = set(items)
    fee = instance.get("fee")
    weight = instance.get("weight")
    if not isinstance(fee, dict) or not isinstance(weight, dict):
        return "Fee and weight maps are required."
    for item in items:
        if item not in fee or item not in weight:
            return f"Missing fee or weight for {item}."
        if isinstance(fee[item], bool) or isinstance(weight[item], bool):
            return f"Fee and weight for {item} must be integers."
        if not _integral(fee[item]) or not _integral(weight[item]):
            return f"Fee and weight for {item} must be integers. Non-integer sizes are unsupported."
        if int(weight[item]) < 0:
            return f"Negative weight for {item}."
    if not _integral(instance.get("capacity")) or int(instance["capacity"]) < 0:
        return "Capacity must be a non-negative integer."
    for pair in instance.get("dependencies") or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return "A dependency must be a dependent/prerequisite pair."
        dependent, prerequisite = str(pair[0]), str(pair[1])
        if dependent == prerequisite:
            return "A transaction cannot depend on itself."
        if dependent not in present or prerequisite not in present:
            return "A dependency endpoint is outside the instance."
    for pair in instance.get("conflicts") or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return "A conflict must be a pair of transaction ids."
        left, right = str(pair[0]), str(pair[1])
        if left == right:
            return "A transaction cannot conflict with itself."
        if left not in present or right not in present:
            return "A conflict endpoint is outside the instance."
    return None


def _instance_from_eligible(
    eligible: dict[str, dict[str, Any]],
    graph: dict[str, Any],
    capacity: dict[str, Any],
) -> tuple[dict[str, Any], Optional[str], list[dict[str, str]]]:
    limit = capacity.get("limit")
    if not _integral(limit) or int(limit) < 0:
        return {}, "Block capacity must be a non-negative integer for the pathwidth DP.", []
    repeaters = {
        txid
        for txid, item in eligible.items()
        if _has_repeated_outpoint(item.get("outpoints"))
    }
    blocked = set(repeaters)
    changed = True
    while changed:
        changed = False
        for txid, item in eligible.items():
            if txid in blocked:
                continue
            if any(parent in blocked for parent in item.get("direct_parents") or []):
                blocked.add(txid)
                changed = True
    removed = [
        {
            "txid": txid,
            "outcome": "excluded",
            "reason": "repeated_outpoint" if txid in repeaters else "depends_on_repeated_outpoint",
        }
        for txid in sorted(blocked)
    ]
    items = sorted(txid for txid in eligible if txid not in blocked)
    fee: dict[str, int] = {}
    weight: dict[str, int] = {}
    for txid in items:
        item_fee = eligible[txid]["fee"]
        item_size = eligible[txid]["size"]
        if not _integral(item_fee) or not _integral(item_size):
            return {}, (
                f"{txid} has a non-integer fee or virtual size. "
                "The published DP indexes integer capacity and was not run."
            ), removed
        if int(item_size) < 0:
            return {}, f"{txid} has a negative size.", removed
        fee[txid] = int(item_fee)
        weight[txid] = int(item_size)
    eligible_set = set(items)
    dependencies = []
    for txid in items:
        for parent in eligible[txid].get("direct_parents") or []:
            if parent in eligible_set:
                dependencies.append((txid, str(parent)))
    conflicts = []
    for group in graph.get("conflicts") or []:
        members = [txid for txid in group.get("txids") or [] if txid in eligible_set]
        for left_index, left in enumerate(members):
            for right in members[left_index + 1:]:
                conflicts.append(undirected_edge(str(left), str(right)))
    return {
        "items": items,
        "fee": fee,
        "weight": weight,
        "dependencies": dependencies,
        "conflicts": conflicts,
        "capacity": int(limit),
    }, None, removed


def _has_repeated_outpoint(outpoints: Any) -> bool:
    if not isinstance(outpoints, list):
        return False
    return len(outpoints) != len(set(outpoints))


def _integral(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return value.is_integer()
    return False


def _topological(txids: list[str], dependencies: list[tuple[str, str]]) -> tuple[list[str], Optional[str]]:
    present = set(txids)
    incoming = {txid: 0 for txid in present}
    children: dict[str, list[str]] = {txid: [] for txid in present}
    for dependent, prerequisite in dependencies:
        if dependent in present and prerequisite in present:
            children[prerequisite].append(dependent)
            incoming[dependent] += 1
    ready = sorted(txid for txid, count in incoming.items() if count == 0)
    ordered = []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for child in sorted(children[current]):
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
                ready.sort()
    if len(ordered) != len(present):
        return [], "The selected set has a dependency cycle, so it has no valid inclusion order."
    return ordered, None


def _empty_success(capacity: int, started: float) -> dict[str, Any]:
    return {
        "status": "success",
        "reason": None,
        "optimal": True,
        "exactness": "exact",
        "txids": [],
        "total_fee_satoshis": 0,
        "total_size": 0,
        "solver_version": SOLVER_VERSION,
        "objective": "sum of transaction fees",
        "paper_theorem": "Theorem 5, nice path decomposition, no join bags",
        "decomposition": {"method": "empty", "width": 0, "minimum_width_proven": True, "path_bags": 0, "nice_bags": 1},
        "runtime": {
            "decomposition_seconds": 0.0,
            "dp_seconds": 0.0,
            "total_seconds": round(perf_counter() - started, 6),
            "peak_traced_bytes": 0,
            "state_count": capacity + 1,
        },
        "capacity": capacity,
    }


def _stopped(status: str, reason: str, started: float) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "optimal": False,
        "exactness": status,
        "txids": [],
        "total_fee_satoshis": None,
        "total_size": None,
        "solver_version": SOLVER_VERSION,
        "decomposition": None,
        "runtime": {"total_seconds": round(perf_counter() - started, 6)},
    }


def _frame_result(
    status: str,
    reason: Optional[str],
    txids: list[str],
    fee: Optional[int],
    size: Optional[int],
    optimal: bool,
    coverage: dict[str, Any],
    graph: dict[str, Any],
    decisions: Optional[list[dict[str, Any]]],
    started: float,
    solved: Optional[dict[str, Any]] = None,
    validation: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    runtime = dict((solved or {}).get("runtime") or {})
    runtime["total_seconds"] = round(perf_counter() - started, 6)
    return {
        "builder": "pathwidth_exact",
        "builder_version": SOLVER_VERSION,
        "graph_version": GRAPH_VERSION,
        "status": status,
        "error": reason,
        "reason": reason,
        "optimal": optimal,
        "exactness": "exact" if optimal else status,
        "optimality": (
            "Exact MaxDCK optimum for the eligible integer instance under the recorded path decomposition."
            if optimal
            else "Not an exact result. No greedy substitute was returned."
        ),
        "policy": "pathwidth_max_dck",
        "txids": txids,
        "total_fee_satoshis": fee,
        "total_fee_reliable": fee is not None,
        "total_size": size,
        "validation": validation,
        "coverage": coverage,
        "eligibility": {
            "eligible_transactions": None if solved is None else solved.get("eligible_transactions"),
        },
        "decisions": decisions or [],
        "decomposition": None if solved is None else solved.get("decomposition"),
        "runtime": runtime,
        "consensus_validation": False,
        "graph_scope": graph.get("scope"),
    }

