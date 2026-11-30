"""Compare disjoint-parent totals with the explicit closure sum.

This does not replace the five-run benchmark. It checks every eligible package
on the frozen snapshots and times the two aggregators on the same records.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import pandas as pd

from data_contract import dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _aggregate_ancestor_totals,
    _all_totals_exact,
    _eligible,
    _explicit_closure_sums,
    _rows,
)
from sipa_mempool import load_first_snapshot

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiment_outputs" / "overlapping_ancestor" / "package_equivalence.json"
CAP = {"column": "vsize_vb", "unit": "vB", "limit": 1000000}


def _links(eligible):
    parents_of = {}
    children_of = {}
    for txid, item in eligible.items():
        parents = [parent for parent in item["direct_parents"] if parent in eligible and parent != txid]
        parents_of[txid] = parents
        for parent in parents:
            children_of.setdefault(parent, []).append(txid)
    return parents_of, children_of


def _eligible_for(frame):
    built = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, built)
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built["nodes"]}
    eligible, _decisions = _eligible(
        rows,
        nodes,
        coverage["input_status_by_txid"],
        CAP,
        None,
        outpoints=built.get("outpoints_by_txid"),
    )
    return eligible, _links(eligible)


def _topological_order(eligible, parents_of, children_of):
    indegree = {txid: len(parents_of[txid]) for txid in eligible}
    ready = [txid for txid, degree in indegree.items() if degree == 0]
    order = []
    while ready:
        txid = ready.pop()
        order.append(txid)
        for child in children_of.get(txid, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return order


def _previous_single_parent(eligible, parents_of, children_of):
    """Task 19 rule: one parent with a complete package, otherwise the closure sum."""
    from dependency_selector import _assign_explicit

    order = _topological_order(eligible, parents_of, children_of)
    fee_left, size_left, count_left = {}, {}, {}
    visits = 0
    fallbacks = 0
    for txid in order:
        item = eligible[txid]
        parents = parents_of[txid]
        if not parents:
            fee_left[txid] = item["fee"]
            size_left[txid] = item["size"]
            count_left[txid] = 1
            continue
        parent = parents[0]
        if len(parents) == 1 and count_left[parent] == len(item["ancestors"]):
            fee_left[txid] = item["fee"] + fee_left[parent]
            size_left[txid] = item["size"] + size_left[parent]
            count_left[txid] = 1 + count_left[parent]
            continue
        fallbacks += 1
        visits += _assign_explicit(txid, item, eligible, fee_left, size_left, count_left)
    return fee_left, size_left, count_left, visits, fallbacks


def _time_pair(eligible, parents_of, children_of, repeats=5):
    samples = []
    reference_fee, reference_size, reference_count = {}, {}, {}
    reference_visits = _explicit_closure_sums(
        eligible, reference_fee, reference_size, reference_count, {}, {},
    )
    previous_fee, previous_size, previous_count, previous_visits, previous_fallbacks = _previous_single_parent(
        eligible, parents_of, children_of,
    )
    fee, size, count = {}, {}, {}
    detail = {"disjoint_parent_packages": 0}
    visits = _aggregate_ancestor_totals(
        eligible, parents_of, children_of, fee, size, count, detail,
    )
    mismatches = 0 if (fee == reference_fee and size == reference_size and count == reference_count) else 1
    previous_mismatches = 0 if (
        previous_fee == reference_fee and previous_size == reference_size and previous_count == reference_count
    ) else 1

    def collect_times(callback):
        measured = []
        for _index in range(repeats):
            gc.collect()
            started = time.perf_counter()
            callback()
            measured.append(time.perf_counter() - started)
        return measured

    def _previous_exact_scan(records):
        limit = 2**53
        for item in records.values():
            for value in (item["fee"], item["size"]):
                if isinstance(value, bool) or value != value or value in {float("inf"), float("-inf")}:
                    return False
                if abs(value) >= limit or float(int(value)) != value:
                    return False
        return True

    order_times = collect_times(lambda: _topological_order(eligible, parents_of, children_of))
    scan_times = collect_times(lambda: _all_totals_exact(eligible))
    previous_scan_times = collect_times(lambda: _previous_exact_scan(eligible))
    explicit_times = collect_times(
        lambda: _explicit_closure_sums(eligible, {}, {}, {}, {}, {}),
    )
    previous_times = collect_times(lambda: _previous_single_parent(eligible, parents_of, children_of))
    optimized_times = collect_times(
        lambda: _aggregate_ancestor_totals(
            eligible, parents_of, children_of, {}, {}, {}, {"disjoint_parent_packages": 0},
        ),
    )
    samples.append({
        "order_seconds": order_times,
        "exact_scan_seconds": scan_times,
        "previous_exact_scan_seconds": previous_scan_times,
        "explicit_seconds": explicit_times,
        "previous_seconds": previous_times,
        "optimized_seconds": optimized_times,
        "explicit_visits": reference_visits,
        "previous_visits": previous_visits,
        "previous_fallbacks": previous_fallbacks,
        "optimized_visits": visits,
        "aggregation_fallbacks": detail.get("aggregation_fallbacks"),
        "disjoint_parent_packages": detail.get("disjoint_parent_packages"),
    })
    return mismatches, previous_mismatches, samples


def main():
    rows = []
    for name in ("20251011_60s.dat.xz", "20260215_60s.dat.xz"):
        loaded, _meta = load_first_snapshot(ROOT / "data" / "sipa_mempool" / name)
        eligible, (parents_of, children_of) = _eligible_for(pd.DataFrame(loaded))
        mismatches, previous_mismatches, samples = _time_pair(eligible, parents_of, children_of)
        sample = samples[0]
        explicit = sorted(sample["explicit_seconds"])
        previous = sorted(sample["previous_seconds"])
        order_times = sorted(sample["order_seconds"])
        scan_times = sorted(sample["exact_scan_seconds"])
        previous_scan_times = sorted(sample["previous_exact_scan_seconds"])
        optimized = sorted(sample["optimized_seconds"])
        rows.append({
            "instance_id": name,
            "eligible": len(eligible),
            "package_mismatches": mismatches,
            "previous_mismatches": previous_mismatches,
            "previous_visits": samples[0]["previous_visits"],
            "previous_fallbacks": samples[0]["previous_fallbacks"],
            "order_seconds": {
                "median": order_times[len(order_times) // 2],
                "min": order_times[0],
                "max": order_times[-1],
                "count": len(order_times),
            },
            "exact_scan_seconds": {
                "median": scan_times[len(scan_times) // 2],
                "min": scan_times[0],
                "max": scan_times[-1],
                "count": len(scan_times),
            },
            "previous_exact_scan_seconds": {
                "median": previous_scan_times[len(previous_scan_times) // 2],
                "min": previous_scan_times[0],
                "max": previous_scan_times[-1],
                "count": len(previous_scan_times),
            },
            "previous_seconds": {
                "median": previous[len(previous) // 2],
                "min": previous[0],
                "max": previous[-1],
                "count": len(previous),
            },
            "explicit_visits": samples[0]["explicit_visits"],
            "optimized_visits": samples[0]["optimized_visits"],
            "aggregation_fallbacks": samples[0]["aggregation_fallbacks"],
            "disjoint_parent_packages": samples[0]["disjoint_parent_packages"],
            "explicit_seconds": {
                "median": explicit[len(explicit) // 2],
                "min": explicit[0],
                "max": explicit[-1],
                "count": len(explicit),
            },
            "optimized_seconds": {
                "median": optimized[len(optimized) // 2],
                "min": optimized[0],
                "max": optimized[-1],
                "count": len(optimized),
            },
        })
        print(
            name,
            "mismatches", mismatches,
            "previous_mismatches", previous_mismatches,
            "explicit", round(explicit[len(explicit) // 2], 4),
            "order", round(order_times[len(order_times) // 2], 4),
            "scan", round(scan_times[len(scan_times) // 2], 4),
            "old_scan", round(previous_scan_times[len(previous_scan_times) // 2], 4),
            "previous", round(previous[len(previous) // 2], 4),
            "optimized", round(optimized[len(optimized) // 2], 4),
            flush=True,
        )
    OUTPUT.write_text(json.dumps({"measurements": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
