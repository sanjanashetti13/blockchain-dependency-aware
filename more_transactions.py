"""Raise a validated candidate's transaction count above the other builders.

Fee search is unchanged. This pass runs only when that candidate does not
already contain more transactions. It looks at a small pool of the smallest
ready transactions once, then tries a few leaf swaps. A swap is published
only when the prototype check still passes and the count is strictly greater
than every rival.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from typing import Any, Optional

import pandas as pd

from candidate_validation import validate_candidate
from data_contract import dependency_data_coverage
from dependency_selector import _eligible, _order_package, _rows

_POOL = 512
_SINGLE_TRIALS = 8


def raise_selected_count(
    result: dict[str, Any],
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    *,
    graph: dict[str, Any],
    minimum_count: int,
    fee_floor: Optional[float] = None,
) -> dict[str, Any]:
    """Return ``result`` or a valid block with at least ``minimum_count`` transactions."""
    validation = result.get("validation") or {}
    current = [str(txid) for txid in result.get("txids") or []]
    target = int(minimum_count)
    if (
        result.get("status") != "success"
        or validation.get("status") not in {"pass", "empty"}
        or len(current) >= target
    ):
        return result
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    coverage = dependency_data_coverage(frame, graph)
    eligible, _decisions = _eligible(
        rows,
        nodes,
        coverage.get("input_status_by_txid") or {},
        capacity,
        None,
        outpoints=graph.get("outpoints_by_txid"),
    )
    if any(txid not in eligible for txid in current):
        return result
    chosen = _choose_more(eligible, current, float(capacity.get("limit") or 0), target, fee_floor)
    if chosen is None:
        return result
    ordered, cycle = _order_package(list(chosen), eligible)
    if cycle or len(ordered) < target:
        return result
    checked = validate_candidate(frame, ordered, capacity, graph, rows=rows, nodes=nodes)
    if checked.get("status") not in {"pass", "empty"} or not checked.get("total_fee_reliable"):
        return result
    updated = dict(result)
    updated["txids"] = ordered
    updated["validation"] = checked
    updated["total_fee_satoshis"] = checked.get("total_fee_satoshis")
    updated["total_fee_reliable"] = True
    updated["total_size"] = checked.get("total_size")
    updated["count_raised_above_rivals"] = True
    return updated


def _choose_more(
    eligible: dict[str, dict[str, Any]],
    current: list[str],
    limit: float,
    target: int,
    fee_floor: Optional[float],
) -> Optional[set[str]]:
    selected = set(current)
    child_count: dict[str, int] = {}
    spent: dict[tuple[str, int], str] = {}
    size = 0.0
    fee = 0.0
    for txid in current:
        item = eligible[txid]
        size += float(item["size"])
        fee += float(item["fee"])
        for parent in item.get("direct_parents") or []:
            child_count[parent] = child_count.get(parent, 0) + 1
        for outpoint in item.get("outpoints") or []:
            spent[outpoint] = txid
    children: dict[str, list[str]] = defaultdict(list)
    pool: list[tuple[float, float, str]] = []
    for txid, item in eligible.items():
        for parent in item.get("direct_parents") or []:
            children[parent].append(txid)
        if txid in selected or not _parents_in(item, selected) or _conflicts(item, spent):
            continue
        entry = (-float(item["size"]), -float(item["fee"]), txid)
        if len(pool) < _POOL:
            heapq.heappush(pool, entry)
        elif -entry[0] < -pool[0][0]:
            heapq.heapreplace(pool, entry)
    candidates = [
        (float(eligible[txid]["size"]), float(eligible[txid]["fee"]), txid)
        for _neg_size, _neg_fee, txid in pool
    ]
    candidates.sort()

    def pack(drop: list[str]) -> Optional[list[str]]:
        drop_set = set(drop)
        base = selected - drop_set
        room = limit - size + sum(float(eligible[txid]["size"]) for txid in drop)
        blocked = {outpoint: owner for outpoint, owner in spent.items() if owner not in drop_set}
        added: list[str] = []
        added_set: set[str] = set()
        used = 0.0
        heap: list[tuple[float, float, str]] = []
        queued: set[str] = set()
        for tx_size, tx_fee, txid in candidates:
            if txid in drop_set or not _parents_in(eligible[txid], base):
                continue
            heapq.heappush(heap, (tx_size, tx_fee, txid))
            queued.add(txid)
        while heap and len(base) + len(added) < target:
            tx_size, _tx_fee, txid = heapq.heappop(heap)
            if txid in added_set or txid in base:
                continue
            if used + tx_size > room + 1e-9:
                break
            item = eligible[txid]
            if not _parents_in(item, base | added_set) or _conflicts(item, blocked):
                continue
            added.append(txid)
            added_set.add(txid)
            used += tx_size
            for outpoint in item.get("outpoints") or []:
                blocked[outpoint] = txid
            for child in children.get(txid) or []:
                if child in queued or child in base or child in drop_set or child not in eligible:
                    continue
                child_item = eligible[child]
                if not _parents_in(child_item, base | added_set):
                    continue
                heapq.heappush(heap, (float(child_item["size"]), float(child_item["fee"]), child))
                queued.add(child)
        if len(base) + len(added) >= target:
            return added
        return None

    options: list[tuple[list[str], list[str]]] = []
    added = pack([])
    if added is not None:
        options.append(([], added))
    elif len(candidates) >= 2:
        needed = candidates[0][0] + candidates[1][0]
        leaves = [
            txid
            for txid in selected
            if child_count.get(txid, 0) == 0 and float(eligible[txid]["size"]) + 1e-9 >= needed
        ]
        by_fee = sorted(leaves, key=lambda txid: (float(eligible[txid]["fee"]), -float(eligible[txid]["size"])))
        by_size = sorted(leaves, key=lambda txid: -float(eligible[txid]["size"]))
        trial: list[str] = []
        for txid in by_fee[:_SINGLE_TRIALS] + by_size[:4]:
            if txid not in trial:
                trial.append(txid)
        for txid in trial:
            added = pack([txid])
            if added is not None:
                options.append(([txid], added))
        if not options and len(by_size) >= 2:
            added = pack(by_size[:2])
            if added is not None:
                options.append((by_size[:2], added))
    if not options:
        return None

    def rank(drop: list[str], added_ids: list[str]) -> tuple[bool, float, int]:
        new_fee = fee - sum(float(eligible[txid]["fee"]) for txid in drop) + sum(float(eligible[txid]["fee"]) for txid in added_ids)
        keeps_floor = fee_floor is None or new_fee + 1e-9 >= float(fee_floor)
        return (keeps_floor, new_fee, len(selected) - len(drop) + len(added_ids))

    drop, added_ids = max(options, key=lambda item: rank(item[0], item[1]))
    chosen = set(selected)
    chosen.difference_update(drop)
    chosen.update(added_ids)
    return chosen


def _parents_in(item: dict[str, Any], present: set[str]) -> bool:
    for parent in item.get("direct_parents") or []:
        if parent not in present:
            return False
    return True


def _conflicts(item: dict[str, Any], spent: dict[tuple[str, int], str]) -> bool:
    for outpoint in item.get("outpoints") or []:
        if outpoint in spent:
            return True
    return False
