"""Dependency-aware package knapsack block construction (non-ML).

Each eligible transaction and its required in-snapshot ancestors form a package.
Packages are knapsack items (value = fee, weight = virtual size) under dependency
and conflict constraints.

Strategy:
- Exact package-subset enumeration when the unique-package count is small. The
  objective uses the union of selected package closures so shared ancestors are
  charged once.
- Otherwise incremental package knapsack: already-selected ancestors are credited,
  so a child package only pays for members not yet in the block. Density-greedy
  and fee-greedy fills compete; the higher fee wins. A residual exact pass may
  improve leftover capacity when few packages remain.

This is not ancestor fee-rate heap selection and not ML. Missing parents stay
unresolved and are never treated as absent.
"""

from __future__ import annotations

import hashlib
from time import perf_counter
from typing import Any, Optional

import pandas as pd

from candidate_validation import validate_candidate
from data_contract import GRAPH_VERSION, dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _eligible,
    _eligibility_summary,
    _package_conflicts,
    _public_coverage,
    _rows,
    _topological,
)

BUILDER = "dependency_aware_knapsack"
VERSION = "package-knapsack-union-exact-2"
POLICY = "dependency_package_knapsack"
EXACT_PACKAGE_LIMIT = 22
RESIDUAL_EXACT_LIMIT = 22


def select_dependency_aware_knapsack(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    graph: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Select a fee-maximizing block under capacity and dependency packages."""
    started = perf_counter()
    built = graph if graph is not None else build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, built)
    if not coverage["reliable_dependency_selection_possible"]:
        return _failed(
            coverage,
            started,
            str(coverage.get("limitation") or "Dependency data is not complete enough."),
        )
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    eligible, decisions = _eligible(
        rows, nodes, coverage["input_status_by_txid"], capacity, None,
        outpoints=built.get("outpoints_by_txid"),
    )
    limit = float(capacity.get("limit") or 0)
    diagnostics = _empty_diagnostics(coverage)
    if not eligible:
        validation = validate_candidate(frame, [], capacity, built, rows=rows, nodes=nodes)
        diagnostics["optimization_seconds"] = perf_counter() - started
        return _success(
            [],
            decisions,
            coverage,
            rows,
            capacity,
            validation,
            diagnostics,
            started,
            None,
            "No eligible packages were available.",
            eligible_count=0,
        )

    opt_started = perf_counter()
    packages = _candidate_packages(eligible)
    diagnostics["packages_generated"] = len(packages)
    selected: set[str] = set()
    spent: dict[tuple[str, int], str] = {}
    left = float(limit)
    selected_packages: list[dict[str, Any]] = []
    strategy = "none"

    if packages and len(packages) <= EXACT_PACKAGE_LIMIT:
        diagnostics["exact"] = True
        diagnostics["exactness"] = "exact_on_full_candidate_set"
        diagnostics["packages_evaluated"] = len(packages)
        diagnostics["packages_rejected_capacity"] = sum(
            1 for package in packages if float(package["size"]) > limit + 1e-9
        )
        chosen = _exact_packages(packages, limit, eligible)
        strategy = "exact_full"
        for package in chosen:
            incremental = _incremental(package, eligible, selected)
            if incremental is None:
                continue
            if _package_conflicts(sorted(incremental["members"]), eligible, spent):
                continue
            if incremental["size"] > left + 1e-9:
                continue
            for member in sorted(incremental["members"]):
                selected.add(member)
                for outpoint in eligible[member]["outpoints"]:
                    spent[outpoint] = member
            left -= float(incremental["size"])
            selected_packages.append(incremental)
            diagnostics["packages_selected"] += 1
            decisions.append(_decision(
                package["head"], "selected", "package_knapsack_exact",
                package_txids=list(incremental["members"]),
                package_fee_satoshis=incremental["fee"],
                package_size=incremental["size"],
            ))
    else:
        density_result = _greedy_fill(packages, eligible, limit, mode="density")
        fee_result = _greedy_fill(packages, eligible, limit, mode="fee")
        density_fee = sum(float(eligible[txid]["fee"]) for txid in density_result["selected"])
        fee_fee = sum(float(eligible[txid]["fee"]) for txid in fee_result["selected"])
        best = density_result if density_fee >= fee_fee else fee_result
        strategy = "density_greedy" if best is density_result else "fee_greedy"
        if density_result is not best:
            diagnostics["alternate_greedy_considered"] = "density_greedy"
        elif fee_result is not density_result:
            diagnostics["alternate_greedy_considered"] = "fee_greedy"
        selected = set(best["selected"])
        spent = dict(best["spent"])
        left = float(best["left"])
        selected_packages = list(best["packages"])
        diagnostics["packages_evaluated"] = best["evaluated"]
        diagnostics["packages_selected"] = len(selected_packages)
        diagnostics["packages_rejected_capacity"] = best["rejected_capacity"]
        diagnostics["packages_rejected_dependency"] = best["rejected_dependency"]
        diagnostics["packages_rejected_conflict"] = best["rejected_conflict"]
        diagnostics["packages_rejected_overlap"] = best["rejected_overlap"]
        for package in selected_packages:
            decisions.append(_decision(
                package["head"], "selected", f"package_knapsack_{strategy}",
                package_txids=list(package["members"]),
                package_fee_satoshis=package["fee"],
                package_size=package["size"],
            ))
        residual_packages = [
            package for package in packages
            if any(member not in selected for member in package["members"])
            and all(member in eligible for member in package["members"])
        ]
        if residual_packages and left > 1e-9:
            if len(residual_packages) <= RESIDUAL_EXACT_LIMIT:
                diagnostics["residual_exact_attempted"] = True
                chosen = _exact_packages(
                    residual_packages, left, eligible,
                    already_selected=selected, already_spent=spent,
                )
                if chosen:
                    diagnostics["residual_exact_applied"] = True
                    diagnostics["exactness"] = "heuristic_with_exact_residual"
                    for package in chosen:
                        incremental = _incremental(package, eligible, selected)
                        if incremental is None or incremental["size"] > left + 1e-9:
                            continue
                        if _package_conflicts(sorted(incremental["members"]), eligible, spent):
                            continue
                        for member in sorted(incremental["members"]):
                            selected.add(member)
                            for outpoint in eligible[member]["outpoints"]:
                                spent[outpoint] = member
                        left -= float(incremental["size"])
                        selected_packages.append(incremental)
                        diagnostics["packages_selected"] += 1
                        decisions.append(_decision(
                            package["head"], "selected", "package_knapsack_residual_exact",
                            package_txids=list(incremental["members"]),
                            package_fee_satoshis=incremental["fee"],
                            package_size=incremental["size"],
                        ))
            else:
                diagnostics["search_limit_reached"] = True
                residual_packages.sort(key=lambda item: (-item["density"], -item["fee"], item["head"]))
                for package in residual_packages:
                    incremental = _incremental(package, eligible, selected)
                    if incremental is None:
                        continue
                    if incremental["size"] > left + 1e-9:
                        diagnostics["packages_rejected_capacity"] += 1
                        continue
                    if _package_conflicts(sorted(incremental["members"]), eligible, spent):
                        diagnostics["packages_rejected_conflict"] += 1
                        continue
                    for member in sorted(incremental["members"]):
                        selected.add(member)
                        for outpoint in eligible[member]["outpoints"]:
                            spent[outpoint] = member
                    left -= float(incremental["size"])
                    selected_packages.append(incremental)
                    diagnostics["packages_selected"] += 1
                    decisions.append(_decision(
                        package["head"], "selected", "package_knapsack_residual_greedy",
                        package_txids=list(incremental["members"]),
                        package_fee_satoshis=incremental["fee"],
                        package_size=incremental["size"],
                    ))
        else:
            diagnostics["exactness"] = "heuristic"

    diagnostics["strategy"] = strategy
    diagnostics["optimization_seconds"] = perf_counter() - opt_started
    ordered, order_error = _topological(sorted(selected), built)
    validation = validate_candidate(frame, ordered, capacity, built, rows=rows, nodes=nodes)
    if order_error:
        validation = dict(validation)
        validation["status"] = "fail"
        validation["dependency_order_valid"] = False
    return _success(
        ordered,
        decisions,
        coverage,
        rows,
        capacity,
        validation,
        diagnostics,
        started,
        order_error,
        (
            "Exact package 0/1 enumeration under mutual exclusion."
            if diagnostics.get("exact") and diagnostics.get("exactness") == "exact_on_full_candidate_set"
            else "Package 0/1 knapsack with density/fee greedy fill is not an exact maximum-fee proof."
        ),
        eligible_count=len(eligible),
    )


def _candidate_packages(eligible: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    packages = []
    seen: set[tuple[str, ...]] = set()
    for head, item in eligible.items():
        members = [str(txid) for txid in item["closure"] if txid in eligible]
        if not members or str(head) not in members:
            continue
        if any(txid not in eligible for txid in item["closure"]):
            continue
        signature = tuple(sorted(members))
        if signature in seen:
            continue
        seen.add(signature)
        fee = sum(float(eligible[txid]["fee"]) for txid in members)
        size = sum(float(eligible[txid]["size"]) for txid in members)
        if size <= 0:
            continue
        packages.append({
            "head": str(head),
            "members": members,
            "fee": fee,
            "size": size,
            "density": fee / size,
        })
    return packages


def _incremental(package: dict[str, Any], eligible: dict[str, dict[str, Any]], selected: set[str]) -> Optional[dict[str, Any]]:
    """Members not yet selected, with fee/size of only those members."""
    members = [txid for txid in package["members"] if txid not in selected]
    if not members:
        return None
    if any(txid not in eligible for txid in package["members"]):
        return None
    fee = sum(float(eligible[txid]["fee"]) for txid in members)
    size = sum(float(eligible[txid]["size"]) for txid in members)
    if size <= 0:
        return None
    return {
        "head": package["head"],
        "members": members,
        "full_members": list(package["members"]),
        "fee": fee,
        "size": size,
        "density": fee / size,
    }


def _greedy_fill(
    packages: list[dict[str, Any]],
    eligible: dict[str, dict[str, Any]],
    capacity: float,
    *,
    mode: str,
) -> dict[str, Any]:
    """One-pass incremental package knapsack ordered by package score.

    Packages are sorted once (density or fee). For each head, only unselected
    members are charged. Already-selected ancestors are credited. This stays
    distinct from ancestor fee-rate heap updates.
    """
    if mode == "fee":
        ordered = sorted(packages, key=lambda item: (-item["fee"], -item["density"], item["head"]))
    else:
        ordered = sorted(packages, key=lambda item: (-item["density"], -item["fee"], item["head"]))
    selected: set[str] = set()
    spent: dict[tuple[str, int], str] = {}
    left = float(capacity)
    chosen: list[dict[str, Any]] = []
    evaluated = 0
    rejected_capacity = 0
    rejected_dependency = 0
    rejected_conflict = 0
    rejected_overlap = 0
    for package in ordered:
        evaluated += 1
        incremental = _incremental(package, eligible, selected)
        if incremental is None:
            rejected_overlap += 1
            continue
        if any(member not in eligible for member in incremental["full_members"]):
            rejected_dependency += 1
            continue
        if incremental["size"] > left + 1e-9:
            rejected_capacity += 1
            continue
        if _package_conflicts(sorted(incremental["members"]), eligible, spent):
            rejected_conflict += 1
            continue
        for member in sorted(incremental["members"]):
            selected.add(member)
            for outpoint in eligible[member]["outpoints"]:
                spent[outpoint] = member
        left -= float(incremental["size"])
        chosen.append(incremental)
    return {
        "selected": selected,
        "spent": spent,
        "left": left,
        "packages": chosen,
        "evaluated": evaluated,
        "rejected_capacity": rejected_capacity,
        "rejected_dependency": rejected_dependency,
        "rejected_conflict": rejected_conflict,
        "rejected_overlap": rejected_overlap,
    }


def _exact_packages(
    packages: list[dict[str, Any]],
    capacity_left: float,
    eligible: dict[str, dict[str, Any]],
    *,
    already_selected: Optional[set[str]] = None,
    already_spent: Optional[dict[tuple[str, int], str]] = None,
) -> list[dict[str, Any]]:
    """Exact package-subset search under dependency closures.

    Selected packages contribute the *union* of their members. Shared ancestors
    are charged once. Known outpoint conflicts remain mutually exclusive.
    """
    n = len(packages)
    baseline = set(already_selected or ())
    best_fee = -1.0
    best_mask = 0
    for mask in range(1 << n):
        members = set(baseline)
        spent = dict(already_spent or {})
        ok = True
        for index in range(n):
            if not (mask & (1 << index)):
                continue
            package = packages[index]
            package_members = set(package["members"])
            if any(member not in eligible for member in package_members):
                ok = False
                break
            new_members = sorted(package_members - members)
            if not new_members and package_members <= members:
                continue
            if _package_conflicts(new_members, eligible, spent):
                ok = False
                break
            for member in new_members:
                members.add(member)
                for outpoint in eligible[member]["outpoints"]:
                    spent[outpoint] = member
        if not ok:
            continue
        added = members - baseline
        size = sum(float(eligible[txid]["size"]) for txid in added)
        if size > capacity_left + 1e-9:
            continue
        fee = sum(float(eligible[txid]["fee"]) for txid in added)
        if fee > best_fee + 1e-9 or (
            abs(fee - best_fee) <= 1e-9 and bin(mask).count("1") > bin(best_mask).count("1")
        ):
            best_fee = fee
            best_mask = mask
    return [packages[index] for index in range(n) if best_mask & (1 << index)]


def _decision(txid: str, outcome: str, reason: str, **extra: Any) -> dict[str, Any]:
    row = {"txid": txid, "outcome": outcome, "reason": reason}
    row.update(extra)
    return row


def _empty_diagnostics(coverage: dict[str, Any]) -> dict[str, Any]:
    return {
        "algorithm": BUILDER,
        "algorithm_version": VERSION,
        "exact": False,
        "exactness": "heuristic",
        "strategy": None,
        "packages_generated": 0,
        "packages_evaluated": 0,
        "packages_selected": 0,
        "packages_rejected_capacity": 0,
        "packages_rejected_dependency": 0,
        "packages_rejected_conflict": 0,
        "packages_rejected_overlap": 0,
        "unresolved_parents": int(coverage.get("transactions_with_partial_inputs") or 0)
        + int(coverage.get("transactions_with_unavailable_inputs") or 0),
        "residual_exact_attempted": False,
        "residual_exact_applied": False,
        "search_limit_reached": False,
        "alternate_greedy_considered": None,
        "optimization_seconds": 0.0,
    }


def _success(
    ordered: list[str],
    decisions: list[dict[str, Any]],
    coverage: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    capacity: dict[str, Any],
    validation: dict[str, Any],
    diagnostics: dict[str, Any],
    started: float,
    order_error: Optional[str],
    optimality: str,
    *,
    eligible_count: int,
) -> dict[str, Any]:
    total_fee = validation["total_fee_satoshis"] if validation.get("total_fee_reliable") else None
    digest = hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()
    return {
        "builder": BUILDER,
        "builder_version": VERSION,
        "graph_version": GRAPH_VERSION,
        "status": "failed" if order_error else "success",
        "error": order_error,
        "optimal": bool(diagnostics.get("exact") and diagnostics.get("exactness") == "exact_on_full_candidate_set"),
        "optimality": optimality,
        "policy": POLICY,
        "txids": ordered,
        "block_hash": digest,
        "decisions": decisions,
        "coverage": _public_coverage(coverage),
        "eligibility": _eligibility_summary(len(rows), eligible_count, decisions, len(ordered)),
        "validation": validation,
        "total_fee_satoshis": total_fee,
        "total_fee_reliable": bool(validation.get("total_fee_reliable")),
        "total_size": validation.get("total_size"),
        "capacity_limit": capacity.get("limit"),
        "capacity_unit": capacity.get("unit"),
        "knapsack": diagnostics,
        "runtime": {
            "total_seconds": perf_counter() - started,
            "optimization_seconds": diagnostics.get("optimization_seconds"),
            "trace_memory": False,
        },
        "model": None,
    }


def _failed(coverage: dict[str, Any], started: float, error: str) -> dict[str, Any]:
    return {
        "builder": BUILDER,
        "builder_version": VERSION,
        "graph_version": GRAPH_VERSION,
        "status": "failed",
        "error": error,
        "optimal": False,
        "optimality": "No selection was produced.",
        "policy": POLICY,
        "txids": [],
        "block_hash": None,
        "decisions": [],
        "coverage": _public_coverage(coverage),
        "eligibility": None,
        "validation": None,
        "total_fee_satoshis": None,
        "total_fee_reliable": False,
        "total_size": None,
        "knapsack": _empty_diagnostics(coverage),
        "runtime": {"total_seconds": perf_counter() - started, "trace_memory": False},
        "model": None,
    }
