"""Bounded fee-improving local search from the ancestor fee-rate block.

The ancestor heap is not modified. A move is accepted only when prototype
validation passes and the validated fee is strictly higher. The result is
never claimed to be optimal.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
from time import perf_counter
from typing import Any, Optional

import pandas as pd

from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _LargerTxidFirst,
    _eligible,
    _package_conflicts,
    _rows,
    _topological,
    select_dependency_fee_rate,
)
from hybrid_optimizer import incremental_package

BUILDER = "fee_improving_local_search"
VERSION = "ancestor-seed-bounded-swap-3"

# Fixed before the pilot. Not adjusted after seeing fees.
MAX_ACCEPTED = 3
MAX_CANDIDATES_PER_ROUND = 12
MAX_DROPS = 4
MAX_EVALUATED = 48
TIME_LIMIT_SECONDS = 8.0


def select_fee_improving_local_search(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    graph: Optional[dict[str, Any]] = None,
    scores: Optional[dict[str, float]] = None,
    proposal: str = "fee_rate",
    move_ranker: Optional[Any] = None,
    order_full_batch: bool = False,
    max_accepted: int = MAX_ACCEPTED,
    max_candidates_per_round: int = MAX_CANDIDATES_PER_ROUND,
    max_drops: int = MAX_DROPS,
    max_evaluated: int = MAX_EVALUATED,
    runtime_budget_seconds: float = TIME_LIMIT_SECONDS,
    pair_removal: bool = False,
    baseline_result: Optional[dict[str, Any]] = None,
    incumbent: Optional[dict[str, Any]] = None,
    beam_width: int = 0,
) -> dict[str, Any]:
    """Start from ancestor fee-rate and accept only strict validated fee increases.

    ``pair_removal`` adds swaps that drop a pair of the same four capacity-swap
    roots. It is off by default and its proposals count toward ``max_evaluated``.
    """
    started = perf_counter()
    built = graph if graph is not None else build_dependency_graph(frame)
    baseline_started = perf_counter()
    if baseline_result is not None:
        baseline = baseline_result
        baseline_seconds = 0.0
    else:
        baseline = select_dependency_fee_rate(frame, capacity, graph=built, trace_memory=False)
        baseline_seconds = perf_counter() - baseline_started
    validation = baseline.get("validation") or {}
    baseline_ok = baseline.get("status") == "success" and validation.get("status") in {"pass", "empty"}
    baseline_fee = validation.get("total_fee_satoshis") if baseline_ok and validation.get("total_fee_reliable") else None
    initial_ids = [str(txid) for txid in baseline.get("txids") or []]
    ancestor_ids = list(initial_ids)
    ancestor_fee = None if baseline_fee is None else float(baseline_fee)
    ancestor_validation = validation
    started_from_supplied_incumbent = False
    incumbent_builder = baseline.get("builder")
    incumbent_builder_version = baseline.get("builder_version")
    if incumbent is not None and ancestor_fee is not None:
        incumbent_validation = incumbent.get("validation") or {}
        incumbent_ok = incumbent.get("status") == "success" and incumbent_validation.get("status") in {"pass", "empty"}
        incumbent_fee = incumbent_validation.get("total_fee_satoshis") if incumbent_ok and incumbent_validation.get("total_fee_reliable") else None
        incumbent_ids = [str(txid) for txid in incumbent.get("txids") or []]
        if incumbent_fee is not None and (
            float(incumbent_fee) > ancestor_fee + 1e-9
            or (abs(float(incumbent_fee) - ancestor_fee) <= 1e-9 and len(incumbent_ids) > len(ancestor_ids))
        ):
            initial_ids = incumbent_ids
            baseline_fee = float(incumbent_fee)
            validation = incumbent_validation
            started_from_supplied_incumbent = True
            incumbent_builder = incumbent.get("builder")
            incumbent_builder_version = incumbent.get("builder_version")
    if not baseline_ok or baseline_fee is None:
        return _result(
            initial_ids,
            baseline,
            baseline_seconds,
            started,
            stop_reason="baseline_invalid",
            search=_empty_search(proposal),
            improved=False,
        )
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    coverage = baseline.get("coverage") or {}
    status = {}
    # Eligibility uses the same capacity column as the baseline selector.
    from data_contract import dependency_data_coverage

    coverage_full = dependency_data_coverage(frame, built)
    eligible, _decisions = _eligible(
        rows, nodes, coverage_full["input_status_by_txid"], capacity, None,
        outpoints=built.get("outpoints_by_txid"),
    )
    children: dict[str, list[str]] = {txid: [] for txid in eligible}
    for txid, item in eligible.items():
        for parent in item.get("direct_parents") or []:
            if parent in children:
                children[parent].append(txid)
    search = _search(
        frame,
        built,
        rows,
        nodes,
        eligible,
        children,
        capacity,
        initial_ids,
        float(baseline_fee),
        scores or {},
        proposal=proposal,
        max_accepted=max(0, int(max_accepted)),
        max_candidates_per_round=max(0, int(max_candidates_per_round)),
        max_drops=max(0, int(max_drops)),
        max_evaluated=max(0, int(max_evaluated)),
        runtime_budget_seconds=float(runtime_budget_seconds),
        move_ranker=move_ranker,
        order_full_batch=bool(order_full_batch),
        pair_removal=bool(pair_removal),
        beam_width=max(0, int(beam_width)),
    )
    ordered = search.pop("txids")
    digest = hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()
    final_validation = search.pop("validation")
    reliable = bool(final_validation.get("total_fee_reliable")) and final_validation.get("status") in {"pass", "empty"}
    fee = float(final_validation["total_fee_satoshis"]) if reliable else None
    if fee is None or fee + 1e-9 < float(baseline_fee):
        ordered = list(initial_ids)
        final_validation = validation
        fee = float(baseline_fee)
        reliable = True
        digest = hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()
        search["stop_reason"] = "reverted_to_baseline"
    search["started_from_supplied_incumbent"] = started_from_supplied_incumbent
    search["incumbent_builder"] = incumbent_builder
    search["incumbent_builder_version"] = incumbent_builder_version
    search["ancestor_fee_satoshis"] = ancestor_fee
    return {
        "builder": BUILDER,
        "builder_version": VERSION,
        "status": "success",
        "error": None,
        "optimal": False,
        "optimality": "Fee-improving local search is not an exact maximum-fee proof.",
        "proposal": proposal,
        "txids": ordered,
        "block_hash": digest,
        "validation": final_validation,
        "total_fee_satoshis": fee,
        "total_fee_reliable": reliable,
        "total_size": final_validation.get("total_size"),
        "baseline": {
            "txids": ancestor_ids,
            "block_hash": hashlib.sha256("\n".join(ancestor_ids).encode("utf-8")).hexdigest(),
            "total_fee_satoshis": ancestor_fee,
            "total_size": ancestor_validation.get("total_size"),
            "validation_status": ancestor_validation.get("status"),
            "call_seconds": baseline_seconds,
        },
        "search": search,
        "started_from_supplied_incumbent": started_from_supplied_incumbent,
        "incumbent_builder": incumbent_builder,
        "incumbent_builder_version": incumbent_builder_version,
        "search_changed_block": bool(search.get("accepted_improvements")),
        "runtime": {
            "baseline_seconds": baseline_seconds,
            "generation_seconds": search.get("generation_seconds"),
            "evaluation_seconds": search.get("evaluation_seconds"),
            "validation_seconds": search.get("validation_seconds"),
            "search_seconds": search.get("search_seconds"),
            "total_seconds": perf_counter() - started,
            "trace_memory": False,
            "peak_memory_bytes": None,
        },
        "coverage_note": coverage.get("limitation"),
    }


def _search(
    frame,
    graph,
    rows,
    nodes,
    eligible,
    children,
    capacity,
    initial_ids: list[str],
    baseline_fee: float,
    scores: dict[str, float],
    *,
    proposal: str,
    max_accepted: int,
    max_candidates_per_round: int,
    max_drops: int,
    max_evaluated: int,
    runtime_budget_seconds: float,
    move_ranker: Optional[Any] = None,
    order_full_batch: bool = False,
    pair_removal: bool = False,
    beam_width: int = 0,
) -> dict[str, Any]:
    started = perf_counter()
    deadline = started if runtime_budget_seconds <= 0 else started + runtime_budget_seconds
    selected = set(initial_ids)
    best_ids = list(initial_ids)
    best_fee = float(baseline_fee)
    best_validation = None
    accepted = 0
    generated = 0
    heads_considered = 0
    evaluated = 0
    feasible = 0
    invalid = 0
    rejected_equal_or_worse = 0
    generation_seconds = 0.0
    evaluation_seconds = 0.0
    move_counts = {"add": 0, "conflict_replace": 0, "capacity_swap": 0, "pair_capacity_swap": 0}
    generated_by_move = {"add": 0, "conflict_replace": 0, "capacity_swap": 0, "pair_capacity_swap": 0}
    evaluated_by_move = {"add": 0, "conflict_replace": 0, "capacity_swap": 0, "pair_capacity_swap": 0}
    guidance_errors: list[str] = []
    guidance_applied = False
    scored_batches = 0
    guidance_seconds: Optional[float] = None
    trajectory = [{"event": "baseline", "fee_satoshis": best_fee}]
    seen_candidates: set[tuple[str, ...]] = set()
    duplicates_skipped = 0
    skip_stats = {
        "skipped_fee_not_higher": 0,
        "skipped_capacity": 0,
        "skipped_dependency": 0,
        "skipped_conflict": 0,
        "proposals_attempted": 0,
        "proposals_rejected_before_evaluation": 0,
    }
    stop = "no_feasible_candidates"
    limit = float(capacity.get("limit") or 0)
    heads_attempted = 0
    if max_evaluated <= 0:
        stop = "candidate_budget_exhausted"
    elif runtime_budget_seconds <= 0:
        stop = "time_limit"
    else:
        # Leave wall time for validation. Head scans must not consume the whole budget.
        generation_deadline = started + max(0.5, float(runtime_budget_seconds) * 0.55)
        while accepted < max_accepted:
            if perf_counter() >= deadline:
                stop = "time_limit"
                break
            if evaluated >= max_evaluated:
                stop = "candidate_budget_exhausted"
                break
            gen_started = perf_counter()
            remaining = float(limit) - sum(float(eligible[txid]["size"]) for txid in selected if txid in eligible)
            max_group = _max_root_group_size(selected, eligible, children)
            # Size shortlist holes from one root and from several cheap roots.
            single_room = _max_root_group_size(selected, eligible, children)
            multi_room = _eviction_room(selected, eligible, children, max(1, int(max_drops)))
            shortlist = _pending_package_shortlist(
                eligible, selected, remaining, single_room, multi_room, max(128, max_candidates_per_round * 8),
            )
            heads = _heads_from_shortlist(
                shortlist, remaining, max(single_room, multi_room), max_candidates_per_round, scores, proposal,
            )
            proposals = []
            head_deadline = min(generation_deadline, started + max(0.35, float(runtime_budget_seconds) * 0.35))
            for head in heads:
                over_cap = (not order_full_batch) and evaluated + len(proposals) >= max_evaluated
                if over_cap or perf_counter() >= head_deadline:
                    break
                heads_attempted += 1
                proposals.extend(_proposals_for_head(
                    head, selected, eligible, children, limit, max_drops, best_fee,
                    pair_removal=pair_removal, stats=skip_stats,
                ))
            # Always leave a slice for residual/refill exchanges even if head assembly was heavy.
            if beam_width > 0 and perf_counter() < deadline:
                proposals.extend(_beam_refill_proposals(
                    selected, eligible, children, limit, best_fee, beam_width, skip_stats,
                    shortlist=shortlist,
                ))
            if perf_counter() < deadline:
                proposals.extend(_one_for_one_proposals(
                    selected, eligible, children, limit, best_fee, max(beam_width, 8), skip_stats,
                    shortlist=shortlist,
                ))
            generation_seconds += perf_counter() - gen_started
            rank_started = perf_counter()
            proposals, guidance_error = _order_proposals(proposals, move_ranker)
            if move_ranker is not None:
                elapsed = perf_counter() - rank_started
                guidance_seconds = elapsed if guidance_seconds is None else guidance_seconds + elapsed
            if guidance_error:
                guidance_errors.append(guidance_error)
                guidance_applied = False
            elif move_ranker is not None and proposals and not guidance_errors:
                guidance_applied = True
                scored_batches += 1
            heads_considered += len(heads)
            generated += len(proposals)
            for item in proposals:
                generated_by_move[item["move"]] = generated_by_move.get(item["move"], 0) + 1
            improved = False
            round_best = None
            must_eval = min(len(proposals), max(0, max_evaluated - evaluated), 8) if proposals else 0
            for item in proposals:
                if evaluated >= max_evaluated:
                    stop = "candidate_budget_exhausted"
                    break
                if must_eval <= 0 and perf_counter() >= deadline:
                    stop = "time_limit"
                    break
                signature = tuple(sorted(str(txid) for txid in item["txids"]))
                if signature in seen_candidates:
                    duplicates_skipped += 1
                    continue
                seen_candidates.add(signature)
                ordered, order_error = _topological(sorted(item["txids"]), graph)
                evaluated += 1
                if must_eval > 0:
                    must_eval -= 1
                evaluated_by_move[item["move"]] = evaluated_by_move.get(item["move"], 0) + 1
                if order_error:
                    invalid += 1
                    continue
                eval_started = perf_counter()
                validation = validate_candidate(frame, ordered, capacity, graph, rows=rows, nodes=nodes)
                evaluation_seconds += perf_counter() - eval_started
                status = validation.get("status")
                fee = validation.get("total_fee_satoshis")
                reliable = bool(validation.get("total_fee_reliable")) and status in {"pass", "empty"}
                if not reliable or fee is None:
                    invalid += 1
                    continue
                feasible += 1
                if float(fee) <= best_fee + 1e-9:
                    rejected_equal_or_worse += 1
                    continue
                if round_best is None or float(fee) > round_best["fee"]:
                    round_best = {"fee": float(fee), "txids": ordered, "validation": validation, "move": item["move"]}
                    improved = True
            if stop in {"candidate_budget_exhausted", "time_limit"} and not improved:
                break
            if round_best is None:
                if evaluated == 0:
                    stop = "no_feasible_candidates"
                else:
                    stop = "no_improving_candidate"
                break
            best_fee = round_best["fee"]
            best_ids = list(round_best["txids"])
            best_validation = round_best["validation"]
            selected = set(best_ids)
            accepted += 1
            move_counts[round_best["move"]] = move_counts.get(round_best["move"], 0) + 1
            trajectory.append({"event": "accepted", "fee_satoshis": best_fee, "move": round_best["move"]})
            if accepted >= max_accepted:
                stop = "accepted_limit"
                break
        if guidance_errors and accepted == 0 and generated == 0 and move_ranker is not None:
            stop = "model_failure_fallback"
        elif accepted > 0 and stop not in {"accepted_limit", "time_limit", "candidate_budget_exhausted"}:
            stop = "search_completed"
    if best_validation is None:
        best_validation = validate_candidate(frame, best_ids, capacity, graph, rows=rows, nodes=nodes)
    zero_reason = None
    if generated == 0 and evaluated == 0:
        if stop == "no_improving_candidate":
            stop = "no_feasible_candidates"
        zero_reason = (
            "No proposal passed the accounting-fee prefilter, so none was sent to the prototype validator. "
            f"Proposals attempted: {skip_stats['proposals_attempted']}. "
            f"Rejected before evaluation: {skip_stats['proposals_rejected_before_evaluation']}. "
            f"Heads listed: {heads_considered}. Heads attempted: {heads_attempted}. "
            f"Skipped because the fee was not higher: {skip_stats['skipped_fee_not_higher']}. "
            f"Skipped for capacity: {skip_stats['skipped_capacity']}. "
            f"Skipped for dependency closure: {skip_stats['skipped_dependency']}. "
            f"Skipped for a known conflict: {skip_stats['skipped_conflict']}. "
            "candidates_generated counts only proposals whose accounting fee exceeded the incumbent and that fit."
        )
    return {
        "txids": best_ids,
        "validation": best_validation,
        "proposal": proposal,
        "stop_reason": stop,
        "pair_removal": bool(pair_removal),
        "proposals_attempted": skip_stats["proposals_attempted"],
        "proposals_rejected_before_evaluation": skip_stats["proposals_rejected_before_evaluation"],
        "candidates_generated": generated,
        "generated_by_move": generated_by_move,
        "heads_considered": heads_considered,
        "heads_attempted": heads_attempted,
        "candidates_evaluated": evaluated,
        "unique_candidates_evaluated": len(seen_candidates),
        "evaluated_by_move": evaluated_by_move,
        "feasible_moves": feasible,
        "invalid_moves": invalid,
        "rejected_not_strictly_better": rejected_equal_or_worse,
        "duplicates_skipped": duplicates_skipped,
        "skipped_fee_not_higher": skip_stats["skipped_fee_not_higher"],
        "skipped_capacity": skip_stats["skipped_capacity"],
        "skipped_dependency": skip_stats["skipped_dependency"],
        "skipped_conflict": skip_stats["skipped_conflict"],
        "skip_reason_total": (
            skip_stats["skipped_fee_not_higher"]
            + skip_stats["skipped_capacity"]
            + skip_stats["skipped_dependency"]
            + skip_stats["skipped_conflict"]
        ),
        "zero_candidate_reason": zero_reason,
        "beam_width": int(beam_width),
        "accepted_improvements": accepted,
        "accepted_by_move": move_counts,
        "fee_trajectory": trajectory,
        "best_fee_satoshis": best_fee,
        "matches_baseline": accepted == 0,
        "guidance_seconds": guidance_seconds,
        "ml_guidance_applied": bool(guidance_applied and scored_batches and not guidance_errors),
        "guidance_error": guidance_errors[0] if guidance_errors else (
            "The fee-delta model was loaded, but no proposal batch was scored because no proposal passed the prefilter."
            if move_ranker is not None and scored_batches == 0 and generated == 0 else (
                "The fee-delta model was loaded, but no proposal batch was scored."
                if move_ranker is not None and scored_batches == 0 else None
            )
        ),
        "generation_seconds": generation_seconds,
        "evaluation_seconds": evaluation_seconds,
        "validation_seconds": evaluation_seconds,
        "search_seconds": perf_counter() - started,
    }


def _order_proposals(proposals: list[dict[str, Any]], move_ranker: Optional[Any]) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Sort one generated batch. A ranker failure leaves the batch unchanged."""
    if move_ranker is None or not proposals:
        return proposals, None
    try:
        scored = [(float(move_ranker(item)), item) for item in proposals]
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        return proposals, f"{type(exc).__name__}: {exc}"
    if any(score != score or score in {float("inf"), float("-inf")} for score, _item in scored):
        return proposals, "The move ranker returned a non-finite score."
    scored.sort(key=lambda pair: (-pair[0], pair[1]["move"], tuple(sorted(pair[1]["txids"]))))
    return [item for _score, item in scored], None


def _heads(eligible, selected: set[str], scores: dict[str, float], proposal: str) -> list[str]:
    pending = [txid for txid in eligible if txid not in selected]

    def fee_rate(txid: str) -> float:
        size = float(eligible[txid]["size"])
        if size <= 0:
            return float("-inf")
        return float(eligible[txid]["fee"]) / size

    def score_of(txid: str) -> float:
        try:
            number = float(scores.get(txid, 0.0))
        except (TypeError, ValueError):
            return 0.0
        if number != number:
            return 0.0
        return number

    if proposal == "ml_score":
        return sorted(pending, key=lambda txid: (-score_of(txid), _LargerTxidFirst(txid)))
    return sorted(pending, key=lambda txid: (-fee_rate(txid), _LargerTxidFirst(txid)))


def _heads_by_incremental_fee(eligible, selected: set[str], limit_n: int) -> list[str]:
    """Unselected packages with the largest incremental fee, not the highest fee rate.

    A full block with 1 vB left never adds these packages. They are the swaps
    the fee-rate head list can miss.
    """
    scored = []
    for txid, item in eligible.items():
        if txid in selected:
            continue
        added = [member for member in item["closure"] if member not in selected]
        if not added:
            continue
        fee = sum(float(eligible[member]["fee"]) for member in added if member in eligible)
        scored.append((fee, str(txid)))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [txid for _fee, txid in scored[: max(0, int(limit_n))]]


def _incremental_size(txid: str, eligible, selected: set[str]) -> float:
    item = eligible.get(txid)
    if item is None:
        return float("inf")
    added = [member for member in item["closure"] if member not in selected and member in eligible]
    if not added:
        return float("inf")
    return sum(float(eligible[member]["size"]) for member in added)


def _selected_root_groups(selected: set[str], eligible, children) -> list[set[str]]:
    groups = []
    for txid in selected:
        if txid not in eligible:
            continue
        parents = eligible[txid].get("direct_parents") or []
        if any(parent in selected for parent in parents):
            continue
        group = {txid}
        group.update(_descendants({txid}, selected, children))
        if group:
            groups.append(group)
    return groups


def _group_fee(group: set[str], eligible) -> float:
    return sum(float(eligible[txid]["fee"]) for txid in group if txid in eligible)


def _group_size(group: set[str], eligible) -> float:
    return sum(float(eligible[txid]["size"]) for txid in group if txid in eligible)


def _max_root_group_size(selected: set[str], eligible, children) -> float:
    groups = _selected_root_groups(selected, eligible, children)
    if not groups:
        return 0.0
    return max(_group_size(group, eligible) for group in groups)


def _eviction_room(selected: set[str], eligible, children, max_groups: int) -> float:
    """Virtual size freed by dropping up to ``max_groups`` cheapest selected root groups."""
    groups = _selected_root_groups(selected, eligible, children)
    if not groups:
        return 0.0
    groups.sort(key=lambda group: (
        _group_fee(group, eligible) / _group_size(group, eligible) if _group_size(group, eligible) else float("inf"),
        _group_fee(group, eligible),
        tuple(sorted(group)),
    ))
    return float(sum(_group_size(group, eligible) for group in groups[: max(1, int(max_groups))]))


def _pending_package_shortlist(
    eligible,
    selected: set[str],
    remaining: float,
    single_room: float,
    multi_room: float | None = None,
    limit_n: int = 64,
) -> list[dict[str, Any]]:
    """One pass over eligible packages. Prefer residual-fit and size-feasible swaps.

    High absolute fee alone is not enough: a 375-sat package that needs 2,000 vB
    will miss a 30-sat package that fits a 300 vB hole after dropping one root.
    """
    fit: list[dict[str, Any]] = []
    single: list[dict[str, Any]] = []
    multi: list[dict[str, Any]] = []
    single_hole = remaining + max(0.0, float(single_room))
    multi_hole = remaining + max(0.0, float(single_room if multi_room is None else multi_room))
    if multi_hole < single_hole:
        multi_hole = single_hole
    for txid, item in eligible.items():
        if txid in selected:
            continue
        added = [member for member in item["closure"] if member not in selected]
        if not added or any(member not in eligible for member in added):
            continue
        size = sum(float(eligible[member]["size"]) for member in added)
        if size <= 0:
            continue
        fee = sum(float(eligible[member]["fee"]) for member in added)
        row = {
            "txid": str(txid),
            "fee": fee,
            "size": size,
            "rate": fee / size,
            "closure": set(item["closure"]),
            "added": set(added),
        }
        if size <= remaining + 1e-9:
            fit.append(row)
        if size <= single_hole + 1e-9:
            single.append(row)
        elif size <= multi_hole + 1e-9:
            multi.append(row)
    fit.sort(key=lambda row: (-row["rate"], -row["fee"], row["txid"]))
    single_by_fee = sorted(single, key=lambda row: (-row["fee"], -row["rate"], row["txid"]))
    single_by_rate = sorted(single, key=lambda row: (-row["rate"], -row["fee"], row["txid"]))
    multi_by_fee = sorted(multi, key=lambda row: (-row["fee"], -row["rate"], row["txid"]))
    keep = max(0, int(limit_n))
    slice_n = max(1, keep // 4) if keep else 0
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _take(rows: list[dict[str, Any]], count: int) -> None:
        for row in rows:
            if len(merged) >= keep or count <= 0:
                return
            if row["txid"] in seen:
                continue
            merged.append(row)
            seen.add(row["txid"])
            count -= 1

    _take(fit, slice_n)
    _take(single_by_fee, slice_n)
    _take(single_by_rate, slice_n)
    _take(multi_by_fee, keep - len(merged))
    _take(single_by_fee + single_by_rate + multi_by_fee + fit, keep - len(merged))
    return merged


def _heads_from_shortlist(shortlist, remaining: float, max_group: float, limit_n: int, scores, proposal: str) -> list[str]:
    """Order a precomputed shortlist: residual fit, then swaps, then score/fee-rate."""
    fit = [row for row in shortlist if row["size"] <= remaining + 1e-9]
    swap = [row for row in shortlist if remaining + 1e-9 < row["size"] <= remaining + max_group + 1e-9]
    ordered: list[str] = []
    seen: set[str] = set()
    for row in fit + swap:
        if row["txid"] not in seen:
            ordered.append(row["txid"])
            seen.add(row["txid"])
    if proposal == "ml_score":
        def score_of(txid: str) -> float:
            try:
                number = float(scores.get(txid, 0.0))
            except (TypeError, ValueError):
                return 0.0
            if number != number:
                return 0.0
            return number
        rest = sorted(
            (row for row in shortlist if row["txid"] not in seen),
            key=lambda row: (-score_of(row["txid"]), _LargerTxidFirst(row["txid"])),
        )
    else:
        rest = [row for row in shortlist if row["txid"] not in seen]
    for row in rest:
        ordered.append(row["txid"])
        if len(ordered) >= max(1, int(limit_n)):
            break
    return ordered[: max(1, int(limit_n))]


def _heads_fitting_remaining(eligible, selected: set[str], remaining: float) -> list[str]:
    """Unselected packages that fit in leftover capacity, highest fee rate first."""
    shortlist = _pending_package_shortlist(eligible, selected, remaining, 0.0, 0.0, 64)
    return [row["txid"] for row in shortlist if row["size"] <= remaining + 1e-9]


def _heads_for_one_for_one(eligible, selected: set[str], children, remaining: float, limit_n: int) -> list[str]:
    """Unselected packages that beat at least one selected root group and fit that hole."""
    max_group = _max_root_group_size(selected, eligible, children)
    shortlist = _pending_package_shortlist(eligible, selected, remaining, max_group, max_group, max(32, int(limit_n) * 2))
    return [row["txid"] for row in shortlist if row["size"] > remaining + 1e-9][: max(0, int(limit_n))]


def _one_for_one_proposals(selected, eligible, children, limit, best_fee, cap, stats, shortlist: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    """Replace one selected root group with one higher-fee package that fits the hole."""
    remaining = float(limit) - sum(float(eligible[txid]["size"]) for txid in selected if txid in eligible)
    groups = _selected_root_groups(selected, eligible, children)
    groups.sort(key=lambda group: (
        _group_fee(group, eligible) / _group_size(group, eligible) if _group_size(group, eligible) else float("inf"),
        _group_fee(group, eligible),
        tuple(sorted(group)),
    ))
    found = []
    # Cheapest selected roots first. Scan eligible packages that fit each hole; a global
    # high-fee shortlist misses small improving replacements (e.g. +1 sat for +1 vB).
    for group in groups[: max(8, int(cap) * 4)]:
        extra = set(group)
        hole = remaining + _group_size(extra, eligible)
        group_fee = _group_fee(extra, eligible)
        best = None
        for txid, item in eligible.items():
            if txid in selected or txid in extra:
                continue
            added = [member for member in item["closure"] if member not in selected and member not in extra]
            if not added or any(member not in eligible for member in added):
                continue
            size = sum(float(eligible[member]["size"]) for member in added)
            if size <= 0 or size > hole + 1e-9:
                continue
            fee = sum(float(eligible[member]["fee"]) for member in added)
            if fee <= group_fee + 1e-9:
                continue
            if best is None or fee > best["fee"]:
                best = {"added": set(added), "closure": set(item["closure"]), "fee": fee}
        if best is None:
            continue
        item = _assemble(selected, best["added"], best["closure"], set(), extra, eligible, limit, best_fee, "capacity_swap", stats)
        if item is not None:
            found.append(item)
        if len(found) >= cap:
            break
    return found


def _beam_refill_proposals(selected, eligible, children, limit, best_fee, beam_width, stats, shortlist: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    """Remove one low-rate selected package and refill the hole with several packages.

    This is a bounded beam of one-for-many exchanges. It is off unless beam_width
    is positive. Incoming packages are those that fit the hole after the removal.
    A proposal is returned only when its accounting fee is higher.
    """
    groups = _selected_root_groups(selected, eligible, children)
    groups.sort(key=lambda group: (
        _group_fee(group, eligible) / _group_size(group, eligible) if _group_size(group, eligible) else float("inf"),
        _group_fee(group, eligible),
        tuple(sorted(group)),
    ))
    found = []
    for group in groups[:beam_width]:
        base = set(selected) - group
        hole = float(limit) - sum(float(eligible[txid]["size"]) for txid in base if txid in eligible)
        ranked = []
        package_rows = shortlist or []
        if not package_rows:
            for txid, item in eligible.items():
                if txid in base or txid in group:
                    continue
                members = [member for member in item["closure"] if member not in base and member not in group and member in eligible]
                if not members:
                    continue
                fee = sum(float(eligible[member]["fee"]) for member in members)
                size = sum(float(eligible[member]["size"]) for member in members)
                if size <= 0 or size > hole + 1e-9:
                    continue
                ranked.append((fee / size, fee, str(txid)))
        else:
            for row in package_rows:
                if row["txid"] in base or row["txid"] in group:
                    continue
                members = [member for member in row["added"] if member not in base and member not in group and member in eligible]
                if not members:
                    continue
                fee = sum(float(eligible[member]["fee"]) for member in members)
                size = sum(float(eligible[member]["size"]) for member in members)
                if size <= 0 or size > hole + 1e-9:
                    continue
                ranked.append((fee / size, fee, str(row["txid"])))
        ranked.sort(key=lambda row: (-row[0], -row[1], row[2]))
        chosen: set[str] = set()
        for _rate, _fee, txid in ranked:
            package = incremental_package(txid, base | chosen, eligible)
            if package is None or not package["added"]:
                _bump(stats, "skipped_dependency")
                continue
            added = set(package["added"])
            added_size = float(package["incremental_size"])
            used = sum(float(eligible[member]["size"]) for member in chosen)
            if added_size > hole - used + 1e-9:
                continue
            if _package_conflicts(sorted(added), eligible, {}):
                _bump(stats, "skipped_conflict")
                continue
            chosen |= added
        proposed = base | chosen
        if not chosen or proposed == selected:
            continue
        fee = sum(float(eligible[txid]["fee"]) for txid in proposed if txid in eligible)
        _bump(stats, "proposals_attempted")
        if fee <= float(best_fee) + 1e-9:
            _bump(stats, "skipped_fee_not_higher")
            _bump(stats, "proposals_rejected_before_evaluation")
            continue
        size = sum(float(eligible[txid]["size"]) for txid in proposed if txid in eligible)
        if size > float(limit) + 1e-9:
            _bump(stats, "skipped_capacity")
            _bump(stats, "proposals_rejected_before_evaluation")
            continue
        removed = set(group)
        added_only = chosen
        added_fee = sum(float(eligible[txid]["fee"]) for txid in added_only)
        added_size = sum(float(eligible[txid]["size"]) for txid in added_only)
        selected_size = sum(float(eligible[txid]["size"]) for txid in selected if txid in eligible)
        found.append({
            "txids": proposed,
            "move": "beam_refill",
            "accounting_fee": fee,
            "features": {
                "move_add": 0,
                "move_conflict_replace": 0,
                "move_capacity_swap": 1,
                "added_fee": added_fee,
                "added_size": added_size,
                "added_fee_rate": 0.0 if added_size <= 0 else added_fee / added_size,
                "added_count": int(len(added_only)),
                "closure_count": int(len(added_only)),
                "removed_count": int(len(removed)),
                "removed_fee": float(_group_fee(group, eligible)),
                "conflict_count": 0,
                "remaining_capacity": float(limit - selected_size),
                "selected_count": int(len(selected)),
            },
        })
    return found


def _bump(stats: Optional[dict[str, int]], key: str) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + 1


def _proposals_for_head(head, selected, eligible, children, limit, max_drops, best_fee, pair_removal: bool = False, stats: Optional[dict[str, int]] = None) -> list[dict[str, Any]]:
    package = incremental_package(head, selected, eligible)
    if package is None or not package["added"]:
        _bump(stats, "proposals_attempted")
        _bump(stats, "skipped_dependency")
        _bump(stats, "proposals_rejected_before_evaluation")
        return []
    added = set(package["added"])
    closure = set(package["closure"])
    if _package_conflicts(sorted(added), eligible, {}):
        _bump(stats, "proposals_attempted")
        _bump(stats, "skipped_conflict")
        _bump(stats, "proposals_rejected_before_evaluation")
        return []
    spent: dict[tuple[str, int], str] = {}
    for txid in selected:
        for outpoint in eligible[txid]["outpoints"]:
            spent.setdefault(outpoint, txid)
    conflicts: set[str] = set()
    for txid in added:
        for outpoint in eligible[txid]["outpoints"]:
            owner = spent.get(outpoint)
            if owner and owner not in closure:
                conflicts.add(owner)
    conflicts.update(_descendants(conflicts, selected, children))
    if conflicts & closure:
        _bump(stats, "proposals_attempted")
        _bump(stats, "skipped_conflict")
        _bump(stats, "proposals_rejected_before_evaluation")
        return []
    found = []
    base = _assemble(selected, added, closure, conflicts, set(), eligible, limit, best_fee, "add" if not conflicts else "conflict_replace", stats)
    if base is not None:
        found.append(base)
    outside = [txid for txid in selected if txid not in closure and txid not in conflicts]
    roots = sorted(outside, key=lambda txid: (float(eligible[txid]["fee"]), txid))[:max_drops]
    for root in roots:
        extra = {root}
        extra.update(_descendants({root}, selected, children))
        item = _assemble(selected, added, closure, conflicts, extra, eligible, limit, best_fee, "capacity_swap", stats)
        if item is not None:
            found.append(item)
    if pair_removal:
        # Same four roots, in their fee-then-txid order. Pairs follow that order.
        for left, right in combinations(roots, 2):
            extra = {left, right}
            extra.update(_descendants(extra, selected, children))
            item = _assemble(selected, added, closure, conflicts, extra, eligible, limit, best_fee, "pair_capacity_swap", stats)
            if item is not None:
                found.append(item)
    gap = _gap_removal(selected, added, closure, conflicts, eligible, children, limit, max_drops)
    if gap:
        item = _assemble(selected, added, closure, conflicts, gap, eligible, limit, best_fee, "capacity_swap", stats)
        if item is not None:
            found.append(item)
    unique = []
    seen: set[tuple[str, ...]] = set()
    for item in found:
        signature = tuple(sorted(str(txid) for txid in item["txids"]))
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(item)
    return unique


def _gap_removal(selected, added, closure, conflicts, eligible, children, limit, max_drops) -> Optional[set[str]]:
    """Drop the cheapest selected groups that free enough room for this package.

    One selected transaction whose size covers the shortfall is preferred over
    dropping several dust transactions that do not. Groups are a selected root
    plus its selected descendants, excluding the incoming closure.
    """
    added_size = sum(float(eligible[txid]["size"]) for txid in added if txid not in selected)
    removed_size = sum(float(eligible[txid]["size"]) for txid in conflicts if txid in selected)
    selected_size = sum(float(eligible[txid]["size"]) for txid in selected)
    size_after = selected_size - removed_size + added_size
    if size_after <= float(limit) + 1e-9:
        return None
    need = size_after - float(limit)
    groups = []
    for txid in selected:
        if txid in closure or txid in conflicts:
            continue
        parents = eligible[txid].get("direct_parents") or []
        if any(parent in selected and parent not in closure and parent not in conflicts for parent in parents):
            continue
        group = {txid}
        group.update(_descendants({txid}, selected, children))
        group -= closure
        group -= conflicts
        if group:
            groups.append(group)

    def group_fee(group: set[str]) -> float:
        return sum(float(eligible[txid]["fee"]) for txid in group)

    def group_size(group: set[str]) -> float:
        return sum(float(eligible[txid]["size"]) for txid in group)

    singles = [group for group in groups if group_size(group) + 1e-9 >= need]
    if singles:
        return min(singles, key=lambda group: (group_fee(group), tuple(sorted(group))))
    groups.sort(key=lambda group: (
        group_fee(group) / group_size(group) if group_size(group) else float("inf"),
        group_fee(group),
        tuple(sorted(group)),
    ))
    extra: set[str] = set()
    freed = 0.0
    used = 0
    for group in groups:
        if used >= max_drops:
            break
        extra |= group
        freed += group_size(group)
        used += 1
        if freed + 1e-9 >= need:
            return extra
    return None


def _assemble(selected, added, closure, conflicts, extra, eligible, limit, best_fee, move, stats: Optional[dict[str, int]] = None) -> Optional[dict[str, Any]]:
    _bump(stats, "proposals_attempted")
    removed = (conflicts | extra) - closure
    proposed = (selected - removed) | added
    if any(txid not in eligible for txid in proposed):
        _bump(stats, "skipped_dependency")
        _bump(stats, "proposals_rejected_before_evaluation")
        return None
    size = sum(float(eligible[txid]["size"]) for txid in proposed)
    if size > limit + 1e-9:
        _bump(stats, "skipped_capacity")
        _bump(stats, "proposals_rejected_before_evaluation")
        return None
    if _package_conflicts(sorted(proposed), eligible, {}):
        _bump(stats, "skipped_conflict")
        _bump(stats, "proposals_rejected_before_evaluation")
        return None
    fee = sum(float(eligible[txid]["fee"]) for txid in proposed)
    if fee <= best_fee + 1e-9:
        _bump(stats, "skipped_fee_not_higher")
        _bump(stats, "proposals_rejected_before_evaluation")
        return None
    removed_count = len((conflicts | extra) - closure)
    added_fee = sum(float(eligible[txid]["fee"]) for txid in added)
    added_size = sum(float(eligible[txid]["size"]) for txid in added)
    selected_size = sum(float(eligible[txid]["size"]) for txid in selected)
    return {
        "txids": proposed,
        "move": move,
        "accounting_fee": fee,
        "features": {
            "move_add": int(move == "add"),
            "move_conflict_replace": int(move == "conflict_replace"),
            "move_capacity_swap": int(move == "capacity_swap"),
            "added_fee": added_fee,
            "added_size": added_size,
            "added_fee_rate": 0.0 if added_size <= 0 else added_fee / added_size,
            "added_count": int(len(added)),
            "closure_count": int(len(closure)),
            "removed_count": int(removed_count),
            "removed_fee": float(sum(float(eligible[txid]["fee"]) for txid in removed)),
            "conflict_count": int(len(conflicts)),
            "remaining_capacity": float(limit - selected_size),
            "selected_count": int(len(selected)),
        },
    }


def _descendants(roots: set[str], selected: set[str], children: dict[str, list[str]]) -> set[str]:
    found: set[str] = set()
    stack = list(roots)
    while stack:
        parent = stack.pop()
        for child in children.get(parent) or []:
            if child in selected and child not in found:
                found.add(child)
                stack.append(child)
    return found


def _empty_search(proposal: str) -> dict[str, Any]:
    return {
        "proposal": proposal,
        "stop_reason": "baseline_invalid",
        "proposals_attempted": 0,
        "proposals_rejected_before_evaluation": 0,
        "candidates_generated": 0,
        "candidates_evaluated": 0,
        "feasible_moves": 0,
        "invalid_moves": 0,
        "rejected_not_strictly_better": 0,
        "accepted_improvements": 0,
        "pair_removal": False,
        "accepted_by_move": {"add": 0, "conflict_replace": 0, "capacity_swap": 0, "pair_capacity_swap": 0},
        "generated_by_move": {"add": 0, "conflict_replace": 0, "capacity_swap": 0, "pair_capacity_swap": 0},
        "evaluated_by_move": {"add": 0, "conflict_replace": 0, "capacity_swap": 0, "pair_capacity_swap": 0},
        "fee_trajectory": [],
        "best_fee_satoshis": None,
        "matches_baseline": True,
        "ml_guidance_applied": False,
        "guidance_seconds": None,
        "guidance_error": None,
        "generation_seconds": 0.0,
        "evaluation_seconds": 0.0,
        "validation_seconds": 0.0,
        "search_seconds": 0.0,
    }


def _result(initial_ids, baseline, baseline_seconds, started, *, stop_reason, search, improved) -> dict[str, Any]:
    del improved
    validation = baseline.get("validation")
    return {
        "builder": BUILDER,
        "builder_version": VERSION,
        "status": "failed",
        "error": baseline.get("error") or "Ancestor fee-rate did not produce a validated block.",
        "optimal": False,
        "optimality": "No local search was run.",
        "proposal": search.get("proposal"),
        "txids": [],
        "block_hash": None,
        "validation": validation,
        "total_fee_satoshis": None,
        "total_fee_reliable": False,
        "total_size": None,
        "baseline": {
            "txids": initial_ids,
            "total_fee_satoshis": None,
            "validation_status": None if not validation else validation.get("status"),
            "call_seconds": baseline_seconds,
        },
        "search": {**search, "stop_reason": stop_reason},
        "runtime": {
            "baseline_seconds": baseline_seconds,
            "generation_seconds": 0.0,
            "evaluation_seconds": 0.0,
            "validation_seconds": 0.0,
            "search_seconds": 0.0,
            "total_seconds": perf_counter() - started,
            "trace_memory": False,
            "peak_memory_bytes": None,
        },
    }


MOVE_FEATURE_COLUMNS = (
    "move_add",
    "move_conflict_replace",
    "move_capacity_swap",
    "added_fee",
    "added_size",
    "added_fee_rate",
    "added_count",
    "closure_count",
    "removed_count",
    "removed_fee",
    "conflict_count",
    "remaining_capacity",
    "selected_count",
)


def enumerate_baseline_moves(frame: pd.DataFrame, capacity: dict[str, Any], *, include_non_improving: bool = False) -> dict[str, Any]:
    """Label moves the local search can propose from the ancestor block.

    By default the accounting filter drops a proposal whose pre-validation fee
    is not strictly higher. ``include_non_improving`` keeps those proposals for
    training labels. A proposal that then fails validation is recorded as
    invalid and is not marked beneficial. The live search does not pass this flag.
    """
    from data_contract import dependency_data_coverage

    built = build_dependency_graph(frame)
    baseline = select_dependency_fee_rate(frame, capacity, graph=built)
    validation = baseline.get("validation") or {}
    ok = baseline.get("status") == "success" and validation.get("status") in {"pass", "empty"}
    fee = validation.get("total_fee_satoshis") if ok and validation.get("total_fee_reliable") else None
    if not ok or fee is None:
        return {"status": "baseline_invalid", "moves": [], "baseline_fee": None}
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
    limit = float(capacity.get("limit") or 0)
    moves = []
    fee_floor = float("-inf") if include_non_improving else float(fee)
    for head in _heads(eligible, selected, {}, "fee_rate"):
        for item in _proposals_for_head(head, selected, eligible, children, limit, 4, fee_floor):
            ordered, order_error = _topological(sorted(item["txids"]), built)
            checked = None if order_error else validate_candidate(frame, ordered, capacity, built, rows=rows, nodes=nodes)
            reliable = bool(checked) and checked.get("status") in {"pass", "empty"} and checked.get("total_fee_reliable")
            validated = float(checked["total_fee_satoshis"]) if reliable and checked.get("total_fee_satoshis") is not None else None
            delta = None if validated is None else validated - float(fee)
            moves.append({
                "head": head,
                "move": item["move"],
                "txids": sorted(str(txid) for txid in item["txids"]),
                "features": item["features"],
                "valid": bool(reliable and delta is not None),
                "validated_fee_delta": delta,
                "beneficial": bool(delta is not None and delta > 1e-9),
            })
    return {
        "status": "ok",
        "baseline_fee": float(fee),
        "baseline_txids": sorted(selected),
        "moves": moves,
    }
