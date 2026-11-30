"""Metrics for the Strict Fee-Rate versus Improved AI dashboard.

Ancestor fee-rate can still build the internal incumbent. These figures compare
only the two blocks the dashboard shows. Missing inputs stay null.
"""

from __future__ import annotations

import math
import numbers
import statistics
from typing import Any, Optional

from data_contract import fee_measurement, size_measurement


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number


def validated_fee(block: Optional[dict[str, Any]]) -> Optional[float]:
    if not isinstance(block, dict):
        return None
    if block.get("fee_is_valid_revenue") is not True:
        return None
    return _number(block.get("valid_fee_satoshis"))


def fee_difference(baseline: Optional[float], candidate: Optional[float]) -> dict[str, Optional[float]]:
    if baseline is None or candidate is None:
        return {"absolute_satoshis": None, "percent": None}
    if baseline == 0:
        return {"absolute_satoshis": candidate - baseline, "percent": None}
    return {
        "absolute_satoshis": candidate - baseline,
        "percent": 100.0 * (candidate - baseline) / baseline,
    }


def fee_per_virtual_byte(fee: Optional[float], size: Optional[float]) -> Optional[float]:
    if fee is None or size is None or size <= 0:
        return None
    return fee / size


def utilization_percent(size: Optional[float], limit: Optional[float]) -> Optional[float]:
    if size is None or limit is None or limit <= 0:
        return None
    return 100.0 * size / limit


def selection_ratio_percent(selected: Optional[int], eligible: Optional[int]) -> Optional[float]:
    if selected is None or eligible is None or eligible <= 0:
        return None
    return 100.0 * selected / eligible


def transaction_overlap(left: list[str], right: list[str]) -> dict[str, Any]:
    left_set = {str(txid) for txid in left if txid}
    right_set = {str(txid) for txid in right if txid}
    shared = left_set & right_set
    union = left_set | right_set
    only_left = left_set - right_set
    only_right = right_set - left_set
    if not union:
        jaccard = None
        overlap_percent = None
    else:
        jaccard = len(shared) / len(union)
        overlap_percent = 100.0 * len(shared) / len(union)
    return {
        "shared": len(shared),
        "only_strict": len(only_left),
        "only_ai": len(only_right),
        "union": len(union),
        "overlap_percent": overlap_percent,
        "jaccard": jaccard,
        "same_block": left_set == right_set,
    }


def _median(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return float(statistics.median(values))


def _top_fee_share(fees: list[float], fraction: float = 0.10) -> dict[str, Optional[float]]:
    """Share of total individual fees from the highest-fee fraction of selected transactions.

    Rank by individual fee in satoshis, not by fee rate. Requires at least 10
    selected transactions with a reliable fee. Missing fees are omitted, not zero.
    """
    if len(fees) < 10:
        return {"count": None, "fee_satoshis": None, "percent": None}
    ranked = sorted(fees, reverse=True)
    count = max(1, int(math.ceil(len(ranked) * fraction)))
    top = ranked[:count]
    total = sum(ranked)
    return {
        "count": float(count),
        "fee_satoshis": float(sum(top)),
        "percent": None if total <= 0 else 100.0 * sum(top) / total,
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return _number(value)
    return value


def block_card_metrics(
    *,
    txids: list[str],
    rows: dict[str, dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    validation: Optional[dict[str, Any]],
    snapshot_count: Optional[int],
    eligible_count: Optional[int],
    excluded_by_reason: Optional[dict[str, int]],
    coverage_by_txid: Optional[dict[str, str]],
    capacity: Optional[dict[str, Any]],
    conflict_groups: Optional[int],
    validated_fee_satoshis: Optional[float],
    total_size: Optional[float],
    duration_seconds: Optional[float],
    snapshot_id: Optional[str] = None,
    captured_at: Optional[str] = None,
    data_source: Optional[str] = None,
) -> dict[str, Any]:
    """One statistics pass over the selected transaction list. Missing inputs stay null."""
    selected = [str(txid) for txid in txids if txid]
    selected_set = set(selected)
    duplicates = len(selected) - len(selected_set)
    validation = validation if isinstance(validation, dict) else {}
    coverage_by_txid = coverage_by_txid or {}
    excluded_by_reason = excluded_by_reason or {}
    capacity = capacity or {}
    limit = _number(capacity.get("limit"))
    fees: list[float] = []
    sizes: list[float] = []
    rates: list[float] = []
    complete_metadata = 0
    missing_rows = 0
    for txid in selected:
        row = rows.get(txid)
        if row is None:
            missing_rows += 1
            continue
        fee = fee_measurement(row)
        size = size_measurement(row, capacity)
        fee_ok = bool(fee.get("fee_reliable")) and fee.get("fee_satoshis") is not None
        size_ok = bool(size.get("size_reliable")) and size.get("size") is not None
        if fee_ok:
            fees.append(float(fee["fee_satoshis"]))
        if size_ok:
            sizes.append(float(size["size"]))
        if fee_ok and size_ok and float(size["size"]) > 0:
            rates.append(float(fee["fee_satoshis"]) / float(size["size"]))
            complete_metadata += 1
    selected_count = len(selected_set)
    fee_total = _number(validated_fee_satoshis)
    measured_size = _number(total_size)
    if measured_size is None and sizes and len(sizes) == selected_count - missing_rows:
        measured_size = float(sum(sizes))
    size_total = measured_size
    duration_seconds = _number(duration_seconds)
    average_fee = None if fee_total is None or selected_count <= 0 else fee_total / selected_count
    average_size = None if size_total is None or selected_count <= 0 else size_total / selected_count
    top = _top_fee_share(fees)
    nodes_found = 0
    unique_parents = 0
    with_parent = 0
    with_child = 0
    known_parent_relationships = 0
    in_block_edges = 0
    complete_closure = 0
    unresolved_ancestor_txs = 0
    missing_parent_refs = 0
    for txid in selected_set:
        node = nodes.get(txid)
        if not isinstance(node, dict):
            continue
        nodes_found += 1
        in_block_parents = [parent for parent in (node.get("direct_parent_txids") or []) if parent in selected_set]
        in_block_children = [child for child in (node.get("child_txids") or []) if child in selected_set]
        in_block_edges += len(in_block_parents)
        if in_block_parents:
            with_parent += 1
        if in_block_children:
            with_child += 1
            unique_parents += 1
        if any(isinstance(parent, dict) and parent.get("role") in {"in_snapshot", "confirmed"} for parent in (node.get("parents") or [])):
            known_parent_relationships += 1
        unresolved = 0
        for parent in node.get("parents") or []:
            if not isinstance(parent, dict):
                continue
            if parent.get("role") == "unresolved":
                unresolved += 1
        ancestors = [str(item) for item in (node.get("ancestor_txids") or [])]
        ancestors_missing = [item for item in ancestors if item not in selected_set]
        missing_parent_refs += unresolved
        if unresolved:
            unresolved_ancestor_txs += 1
        elif not ancestors_missing:
            complete_closure += 1
    parent_child_supported = nodes_found > 0
    known_coverage = 0
    complete_coverage = 0
    for txid in selected_set:
        status = coverage_by_txid.get(txid)
        if status is None:
            continue
        known_coverage += 1
        if status == "complete":
            complete_coverage += 1
    verified_percent = None if known_coverage <= 0 else 100.0 * complete_coverage / known_coverage
    excluded_snapshot = None
    if snapshot_count is not None and eligible_count is not None:
        excluded_snapshot = int(snapshot_count) - int(eligible_count)
    unresolved_excluded = int(excluded_by_reason.get("partial") or 0) + int(excluded_by_reason.get("unavailable") or 0)
    eligible_not_selected = None
    if eligible_count is not None:
        eligible_not_selected = max(0, int(eligible_count) - selected_count)
    remaining = None if limit is None or size_total is None else limit - size_total
    order_violations = validation.get("order_violations")
    conflicts = validation.get("conflicts")
    undetermined = validation.get("undetermined_dependency_txids")
    utilization = utilization_percent(size_total, limit)
    unavailable: dict[str, str] = {}
    if utilization is None:
        unavailable["utilization_percent"] = (
            "Capacity limit is missing or not positive."
            if limit is None or limit <= 0
            else "Selected virtual size is missing."
        )
    if snapshot_count is None:
        unavailable["snapshot_transactions"] = "The compare response did not include the frozen snapshot size."
    if eligible_count is None:
        unavailable["eligible_transactions"] = "The compare response did not include the complete-dependency eligible count."
    if fee_total is None:
        unavailable["average_fee_per_selected_transaction_satoshis"] = "Validated fee is missing, so an average is not reported."
        unavailable["aggregate_fee_rate_sat_per_vb"] = "Validated fee is missing."
    elif size_total is None or size_total <= 0:
        unavailable["aggregate_fee_rate_sat_per_vb"] = "Selected virtual size is missing or not positive."
    if not rates:
        unavailable["individual_fee_rate_median_sat_per_vb"] = (
            "No selected transaction had both a reliable fee and a reliable positive virtual size."
            if selected_count
            else "The block has no selected transactions."
        )
    if top["percent"] is None:
        unavailable["top_fee_transactions_percent"] = (
            "Needs at least 10 selected transactions with a reliable fee."
            if len(fees) < 10
            else "Reliable selected fees sum to zero."
        )
    if not parent_child_supported:
        unavailable["parent_child"] = "Selected transactions have no dependency-graph nodes, so parent/child counts are not inferred."
    payload = {
        "selected_transactions": selected_count,
        "duplicate_transaction_ids": duplicates if selected else int(validation.get("duplicate_count") or 0),
        "validated_fee_satoshis": fee_total,
        "total_virtual_size": size_total,
        "capacity_limit": limit,
        "capacity_unit": capacity.get("unit") or "vB",
        "remaining_virtual_size": remaining,
        "utilization_percent": utilization,
        "duration_seconds": duration_seconds,
        "snapshot_transactions": snapshot_count,
        "eligible_transactions": eligible_count,
        "excluded_from_snapshot": excluded_snapshot,
        "eligible_not_selected": eligible_not_selected,
        "selection_ratio_percent": selection_ratio_percent(selected_count, eligible_count),
        "unresolved_dependency_exclusions": unresolved_excluded,
        "complete_metadata_transactions": complete_metadata,
        "selected_rows_missing": missing_rows,
        "average_fee_per_selected_transaction_satoshis": average_fee,
        "aggregate_fee_rate_sat_per_vb": fee_per_virtual_byte(fee_total, size_total),
        "individual_fee_rate_median_sat_per_vb": _median(rates),
        "individual_fee_rate_min_sat_per_vb": None if not rates else min(rates),
        "individual_fee_rate_max_sat_per_vb": None if not rates else max(rates),
        "individual_fee_rate_count": len(rates),
        "top_fee_transactions_count": None if top["count"] is None else int(top["count"]),
        "top_fee_transactions_satoshis": top["fee_satoshis"],
        "top_fee_transactions_percent": top["percent"],
        "top_fee_rule": "Highest 10% of selected transactions by individual fee in satoshis, not by fee rate. Requires at least 10 selected transactions with a reliable fee.",
        "average_virtual_size": average_size,
        "min_virtual_size": None if not sizes else min(sizes),
        "max_virtual_size": None if not sizes else max(sizes),
        "below_size_threshold_count": None,
        "size_threshold_note": "No selected-transaction size threshold is configured in this project.",
        "packages_selected": None,
        "average_package_size": None,
        "average_package_fee_rate_sat_per_vb": None,
        "package_note": "This builder publishes a transaction list. It does not attach explicit package objects, so package count and package fee rate are unavailable.",
        "snapshot_id": snapshot_id,
        "captured_at": captured_at,
        "data_source": data_source,
        "considered_transactions": eligible_count,
        "parent_child_supported": parent_child_supported,
        "known_parent_relationships": known_parent_relationships if parent_child_supported else None,
        "in_block_parent_child_edges": in_block_edges if parent_child_supported else None,
        "unique_parent_transactions_included": unique_parents if parent_child_supported else None,
        "transactions_with_parent_in_block": with_parent if parent_child_supported else None,
        "transactions_with_child_in_block": with_child if parent_child_supported else None,
        "complete_ancestor_closure": complete_closure if parent_child_supported else None,
        "unresolved_ancestor_transactions": unresolved_ancestor_txs if parent_child_supported else None,
        "missing_parent_references": missing_parent_refs if parent_child_supported else None,
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "parent_ordering_violations": None if order_violations is None else len(order_violations),
        "conflict_violations": None if conflicts is None else len(conflicts),
        "known_conflict_groups": conflict_groups,
        "undetermined_dependency_transactions": None if undetermined is None else len(undetermined),
        "verified_dependency_percent": verified_percent,
        "conflict_coverage_note": (
            "Conflict-group count was not measured for this snapshot."
            if conflict_groups is None
            else "No conflict groups were recorded in this snapshot, so a passing conflict check does not prove the mempool had no double-spends."
            if conflict_groups == 0
            else "Known conflicts recorded on this snapshot are enforced. Incomplete conflict data is not treated as proof that no other conflicts exist."
        ),
        "consensus_validation": False,
        "validation_status": validation.get("status"),
        "exclusion_reasons": dict(excluded_by_reason),
        "unavailable_reasons": unavailable,
    }
    return _jsonable(payload)


def _set_fee(txids: set[str], fee_by_txid: Optional[dict[str, Any]]) -> Optional[float]:
    if not fee_by_txid:
        return None
    total = 0.0
    for txid in txids:
        fee = _number((fee_by_txid.get(txid) or {}).get("fee") if isinstance(fee_by_txid.get(txid), dict) else fee_by_txid.get(txid))
        if fee is None:
            return None
        total += fee
    return total


def versus_strict_metrics(
    strict: dict[str, Any],
    improved: dict[str, Any],
    *,
    fee_by_txid: Optional[dict[str, Any]] = None,
    only_candidate_key: str = "only_ai",
) -> dict[str, Any]:
    """Fee and set differences of a candidate block versus Strict Fee-Rate."""
    return versus_baseline_metrics(
        strict,
        improved,
        fee_by_txid=fee_by_txid,
        only_candidate_key=only_candidate_key,
    )


def versus_baseline_metrics(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    fee_by_txid: Optional[dict[str, Any]] = None,
    only_candidate_key: str = "only_ai",
) -> dict[str, Any]:
    baseline_ids = {str(txid) for txid in (baseline.get("txids") or []) if txid}
    candidate_ids = {str(txid) for txid in (candidate.get("txids") or []) if txid}
    overlap = transaction_overlap(list(baseline.get("txids") or []), list(candidate.get("txids") or []))
    only_baseline_ids = baseline_ids - candidate_ids
    only_candidate_ids = candidate_ids - baseline_ids
    shared_ids = baseline_ids & candidate_ids
    baseline_fee = validated_fee(baseline)
    candidate_fee = validated_fee(candidate)
    delta = fee_difference(baseline_fee, candidate_fee)
    baseline_count = (baseline.get("card_metrics") or {}).get("selected_transactions")
    candidate_count = (candidate.get("card_metrics") or {}).get("selected_transactions")
    if baseline_count is None:
        baseline_count = len(baseline.get("txids") or [])
    if candidate_count is None:
        candidate_count = len(candidate.get("txids") or [])
    baseline_size = _number((baseline.get("card_metrics") or {}).get("total_virtual_size"))
    if baseline_size is None:
        baseline_size = _number(baseline.get("total_size"))
    candidate_size = _number((candidate.get("card_metrics") or {}).get("total_virtual_size"))
    if candidate_size is None:
        candidate_size = _number(candidate.get("total_size"))
    baseline_util = _number((baseline.get("card_metrics") or {}).get("utilization_percent"))
    candidate_util = _number((candidate.get("card_metrics") or {}).get("utilization_percent"))
    similarity = None if overlap["jaccard"] is None else 100.0 * overlap["jaccard"]
    payload = {
        "fee_difference_satoshis": delta["absolute_satoshis"],
        "fee_difference_percent": delta["percent"],
        "transaction_count_difference": None if baseline_count is None or candidate_count is None else int(candidate_count) - int(baseline_count),
        "virtual_size_difference": None if baseline_size is None or candidate_size is None else candidate_size - baseline_size,
        "utilization_difference_points": None if baseline_util is None or candidate_util is None else candidate_util - baseline_util,
        "shared": overlap["shared"],
        "only_strict": overlap["only_strict"],
        only_candidate_key: overlap["only_ai"],
        "only_strict_fee_satoshis": _set_fee(only_baseline_ids, fee_by_txid),
        f"{only_candidate_key}_fee_satoshis": _set_fee(only_candidate_ids, fee_by_txid),
        "shared_fee_satoshis": _set_fee(shared_ids, fee_by_txid),
        "added_versus_strict": overlap["only_ai"],
        "removed_versus_strict": overlap["only_strict"],
        "jaccard": overlap["jaccard"],
        "similarity_percent": similarity,
        "same_block": overlap["same_block"],
    }
    if only_candidate_key != "only_ai":
        payload["only_ai"] = overlap["only_ai"]
        payload["only_ai_fee_satoshis"] = payload.get(f"{only_candidate_key}_fee_satoshis")
    return payload


def three_way_transaction_sets(
    strict: dict[str, Any],
    knapsack: dict[str, Any],
    improved: dict[str, Any],
    *,
    fee_by_txid: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    strict_ids = {str(txid) for txid in (strict.get("txids") or []) if txid}
    knapsack_ids = {str(txid) for txid in (knapsack.get("txids") or []) if txid}
    ai_ids = {str(txid) for txid in (improved.get("txids") or []) if txid}
    shared_all = strict_ids & knapsack_ids & ai_ids
    return {
        "shared_all_three": len(shared_all),
        "shared_all_three_fee_satoshis": _set_fee(shared_all, fee_by_txid),
        "only_strict": len(strict_ids - knapsack_ids - ai_ids),
        "only_knapsack": len(knapsack_ids - strict_ids - ai_ids),
        "only_improved_ai": len(ai_ids - strict_ids - knapsack_ids),
        "strict_and_knapsack_not_ai": len((strict_ids & knapsack_ids) - ai_ids),
        "strict_and_ai_not_knapsack": len((strict_ids & ai_ids) - knapsack_ids),
        "knapsack_and_ai_not_strict": len((knapsack_ids & ai_ids) - strict_ids),
        "union": len(strict_ids | knapsack_ids | ai_ids),
    }


def search_outcome(search: Optional[dict[str, Any]]) -> str:
    """Name the search state from recorded counts, not from the final fee."""
    if not isinstance(search, dict):
        return "unavailable"
    generated = search.get("generated")
    evaluated = search.get("evaluated")
    accepted = search.get("accepted")
    invalid = search.get("invalid")
    stop = str(search.get("stop_reason") or "")
    if generated == 0 and evaluated == 0:
        return "no_candidates_generated"
    if isinstance(generated, int) and generated > 0 and evaluated == 0:
        return "generated_not_evaluated"
    if isinstance(evaluated, int) and evaluated > 0 and invalid == evaluated:
        return "evaluated_none_feasible"
    if isinstance(evaluated, int) and evaluated > 0 and accepted == 0:
        return "evaluated_none_improved"
    if stop in {"time_limit", "candidate_budget", "candidate_budget_exhausted"} and accepted == 0:
        return "budget_exhausted"
    if isinstance(accepted, int) and accepted > 0:
        return "accepted_improving_moves"
    return "unavailable"


def build_primary_comparison(
    *,
    strict: dict[str, Any],
    improved: dict[str, Any],
    eligible: Optional[int],
    capacity_limit: Optional[float],
    search: Optional[dict[str, Any]],
    graph_seconds: Optional[float],
    conflict_groups: Optional[int],
) -> dict[str, Any]:
    strict_fee = validated_fee(strict)
    ai_fee = validated_fee(improved)
    strict_size = _number(strict.get("total_size"))
    ai_size = _number(improved.get("total_size"))
    strict_count = strict.get("tx_count")
    if strict_count is None:
        strict_count = len(strict.get("txids") or [])
    ai_count = improved.get("tx_count")
    if ai_count is None:
        ai_count = len(improved.get("txids") or [])
    delta = fee_difference(strict_fee, ai_fee)
    strict_seconds = _number(strict.get("duration_seconds"))
    ai_seconds = _number(improved.get("duration_seconds"))
    seconds_delta = None if strict_seconds is None or ai_seconds is None else ai_seconds - strict_seconds
    per_extra_second = None
    if delta["absolute_satoshis"] is not None and seconds_delta is not None and seconds_delta > 0:
        per_extra_second = delta["absolute_satoshis"] / seconds_delta
    overlap = transaction_overlap(list(strict.get("txids") or []), list(improved.get("txids") or []))
    return {
        "algorithms": ["strict_fee_rate", "improved_ai"],
        "ancestor_fee_rate_in_primary_comparison": False,
        "strict_validated_fee_satoshis": strict_fee,
        "ai_validated_fee_satoshis": ai_fee,
        "fee_difference_satoshis": delta["absolute_satoshis"],
        "fee_difference_percent": delta["percent"],
        "strict_fee_per_virtual_byte": fee_per_virtual_byte(strict_fee, strict_size),
        "ai_fee_per_virtual_byte": fee_per_virtual_byte(ai_fee, ai_size),
        "fee_difference_per_extra_second": per_extra_second,
        "fee_per_extra_second_note": "Validated fee difference divided by the extra seconds the AI card took. Unavailable when the AI was not slower.",
        "strict_transaction_count": strict_count,
        "ai_transaction_count": ai_count,
        "transaction_count_difference": None if strict_count is None or ai_count is None else int(ai_count) - int(strict_count),
        "strict_virtual_size": strict_size,
        "ai_virtual_size": ai_size,
        "virtual_size_difference": None if strict_size is None or ai_size is None else ai_size - strict_size,
        "capacity_limit": capacity_limit,
        "strict_remaining_virtual_size": None if capacity_limit is None or strict_size is None else capacity_limit - strict_size,
        "ai_remaining_virtual_size": None if capacity_limit is None or ai_size is None else capacity_limit - ai_size,
        "strict_utilization_percent": utilization_percent(strict_size, capacity_limit),
        "ai_utilization_percent": utilization_percent(ai_size, capacity_limit),
        "eligible_transactions": eligible,
        "strict_selection_ratio_percent": selection_ratio_percent(None if strict_count is None else int(strict_count), eligible),
        "ai_selection_ratio_percent": selection_ratio_percent(None if ai_count is None else int(ai_count), eligible),
        "selection_ratio_note": "Selected count divided by the complete-dependency eligible set used by both algorithms.",
        "overlap": overlap,
        "search_outcome": search_outcome(search),
        "runtime": {
            "snapshot_loading_seconds": None,
            "candidate_preparation_seconds": None,
            "graph_seconds": graph_seconds,
            "strict_selection_seconds": _number((strict.get("runtime") or {}).get("selection_seconds")),
            "ai_selection_seconds": _number((improved.get("runtime") or {}).get("selection_seconds")),
            "candidate_generation_seconds": _number((search or {}).get("generation_seconds")) if isinstance(search, dict) else None,
            "ml_inference_seconds": _number((search or {}).get("guidance_seconds")) if isinstance(search, dict) else None,
            "local_search_seconds": _number((search or {}).get("search_seconds")) if isinstance(search, dict) else _number((improved.get("runtime") or {}).get("local_search_seconds")),
            "final_validation_seconds": None,
            "strict_total_seconds": strict_seconds,
            "ai_total_seconds": ai_seconds,
            "note": "Null stages are not timed separately. Local-search seconds already include candidate generation and model inference, so those rows are a breakdown, not extra time. Card totals include shared graph construction once each.",
        },
        "conflict_groups": conflict_groups,
        "conflict_note": (
            "Conflict-group count was not measured for this snapshot."
            if conflict_groups is None
            else "No conflict groups were recorded in this snapshot, so a passing conflict check does not prove the mempool had no conflicts."
            if conflict_groups == 0
            else "Known conflicts recorded on this snapshot are enforced. Incomplete conflict data is not treated as proof that no other conflicts exist."
        ),
        "consensus_validation": False,
    }
