"""Deterministic synthetic mempool for dependency-graph experiments.

Every transaction id starts with ``synthetic-``. These rows are not Bitcoin
network transactions and must not be reported as live mempool observations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from data_contract import dependency_data_coverage, fee_measurement, size_measurement
from dependency_graph import build_dependency_graph


SYNTHETIC_NOTE = (
    "Synthetic mempool generated in this process. "
    "These are not Bitcoin network transactions, and the timings are not live-mempool measurements."
)


def generate_synthetic_mempool(
    n: int,
    seed: int,
    *,
    capacity_vb: int = 1_000_000,
    max_depth: int = 3,
    fanout: int = 3,
    independent_fraction: float = 0.5,
    conflict_rate: float = 0.0,
    fee_low: int = 50,
    fee_high: int = 2000,
    vsize_low: int = 100,
    vsize_high: int = 250,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a snapshot whose parent outputs and conflicts are known.

    Edges point only at earlier transactions, so the generator does not create
    dependency cycles. A child spends one output index that its parent actually
    has. ``conflict_rate`` is the fraction of dependent leaves retargeted onto
    an outpoint that another transaction already spends.
    """
    count = int(n)
    if count < 1:
        raise ValueError("n must be at least 1.")
    if int(fanout) < 1:
        raise ValueError("fanout must be at least 1.")
    if int(max_depth) < 0:
        raise ValueError("max_depth cannot be negative.")
    if not 0.0 <= float(independent_fraction) <= 1.0:
        raise ValueError("independent_fraction must be between 0 and 1.")
    if not 0.0 <= float(conflict_rate) <= 1.0:
        raise ValueError("conflict_rate must be between 0 and 1.")
    if int(fee_low) < 1 or int(fee_high) < int(fee_low):
        raise ValueError("Fees must be positive satoshis, with fee_high >= fee_low.")
    if int(vsize_low) < 1 or int(vsize_high) < int(vsize_low):
        raise ValueError("Virtual sizes must be positive, with vsize_high >= vsize_low.")
    if int(capacity_vb) < 1:
        raise ValueError("capacity_vb must be positive.")

    rng = np.random.default_rng(int(seed))
    fanout = int(fanout)
    max_depth = int(max_depth)
    txids = [f"synthetic-{int(seed)}-{index:06d}" for index in range(count)]
    n_roots = int(round(count * float(independent_fraction)))
    n_roots = min(count, max(1, n_roots))
    depth = [0] * count
    child_count = [0] * count
    inputs: list[list[dict[str, Any]]] = [[{"kind": "coinbase"}] for _ in range(count)]
    spenders: dict[tuple[str, int], list[str]] = {}
    # Same parent order as a scan of range(index): eligible parents stay in
    # increasing index order, and numpy only avoids rebuilding that list in Python.
    can_parent = np.zeros(count, dtype=bool)
    if max_depth > 0:
        can_parent[:n_roots] = True

    for index in range(n_roots, count):
        candidates = np.flatnonzero(can_parent[:index])
        if candidates.size == 0:
            continue
        parent = int(candidates[int(rng.integers(0, int(candidates.size)))])
        vout = child_count[parent]
        child_count[parent] += 1
        depth[index] = depth[parent] + 1
        inputs[index] = [_parent_ref(txids[parent], vout)]
        spenders.setdefault((txids[parent], vout), []).append(txids[index])
        if child_count[parent] >= fanout or depth[parent] >= max_depth:
            can_parent[parent] = False
        if depth[index] < max_depth and child_count[index] < fanout:
            can_parent[index] = True

    leaves = [index for index in range(n_roots, count) if child_count[index] == 0 and inputs[index][0].get("kind") == "parent"]
    order = list(rng.permutation(leaves)) if leaves else []
    n_conflicts = int(round(len(order) * float(conflict_rate)))
    for index in order[:n_conflicts]:
        current = inputs[index][0]
        options = []
        for (parent_txid, vout), users in spenders.items():
            if txids[index] in users:
                continue
            parent_index = int(parent_txid.rsplit("-", 1)[-1])
            if parent_index >= index or depth[parent_index] >= max_depth:
                continue
            options.append((parent_txid, vout, parent_index))
        if not options:
            continue
        parent_txid, vout, parent_index = options[int(rng.integers(0, len(options)))]
        old_key = (str(current["txid"]), int(current["vout"]))
        spenders[old_key] = [item for item in spenders.get(old_key, []) if item != txids[index]]
        inputs[index] = [_parent_ref(parent_txid, int(vout))]
        depth[index] = depth[parent_index] + 1
        spenders.setdefault((parent_txid, int(vout)), []).append(txids[index])

    rows = []
    for index, txid in enumerate(txids):
        fee = int(rng.integers(int(fee_low), int(fee_high) + 1))
        vsize = int(rng.integers(int(vsize_low), int(vsize_high) + 1))
        rows.append({
            "txid": txid,
            "fee": fee,
            "fee_rate": fee / vsize,
            "size": vsize,
            "vsize": vsize,
            "vsize_vb": float(vsize),
            "vsize_reliable": True,
            "weight": vsize * 4,
            "weight_from_api": False,
            "fee_rate_basis": "sat_per_vb",
            "value": 0,
            "found_at": "2026-01-01T00:00:00+00:00",
            "input_refs": inputs[index],
            "data_source": "synthetic",
        })
    present = set(txids)
    edges = []
    for index, refs in enumerate(inputs):
        for ref in refs:
            parent = ref.get("txid")
            if ref.get("kind") == "parent" and parent in present:
                edges.append({
                    "parent_txid": str(parent),
                    "child_txid": txids[index],
                    "vout": int(ref["vout"]),
                })
    conflicts = [
        {"prev_txid": parent, "vout": vout, "txids": sorted(users)}
        for (parent, vout), users in sorted(spenders.items())
        if len(users) >= 2
    ]
    truth = {
        "source": "synthetic",
        "note": SYNTHETIC_NOTE,
        "seed": int(seed),
        "transaction_count": count,
        "capacity_vb": int(capacity_vb),
        "max_depth": max_depth,
        "fanout": fanout,
        "independent_fraction": float(independent_fraction),
        "conflict_rate": float(conflict_rate),
        "txids": txids,
        "independent_txids": txids[:n_roots],
        "edges": edges,
        "conflicts": conflicts,
    }
    return pd.DataFrame(rows), truth


STRUCTURES: dict[str, dict[str, Any]] = {
    "independent": {"max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    "shallow": {"max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    "deep_chain": {"max_depth": 100000, "fanout": 1, "independent_fraction": 0.0, "conflict_rate": 0.0},
    "fanout": {"max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    "shared_ancestor": {"max_depth": 2, "fanout": 6, "independent_fraction": 0.1, "conflict_rate": 0.0},
    "conflicts": {"max_depth": 3, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.6},
    "mixed": {"max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.12},
}


def simulate_mempool(
    n: int,
    seed: int,
    *,
    structure: str = "mixed",
    dependency_visibility: float = 1.0,
    missing_parent_rate: float = 0.0,
    unavailable_body_rate: float = 0.0,
    lookup_failure_rate: float = 0.0,
    confirmed_external_rate: float = 0.0,
    capacity_vb: int = 1_000_000,
    fee_low: int = 50,
    fee_high: int = 2000,
    vsize_low: int = 100,
    vsize_high: int = 250,
    max_depth: int | None = None,
    fanout: int | None = None,
    independent_fraction: float | None = None,
    conflict_rate: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return the observed frame, the ground-truth frame, and a public summary.

    The observed frame is the only frame a block builder should receive.
    Hidden parents stay unconfirmed unless this call explicitly marks them confirmed.
    """
    if structure not in STRUCTURES:
        raise ValueError(f"Unknown structure {structure}.")
    visibility = float(dependency_visibility)
    if not 0.0 <= visibility <= 1.0:
        raise ValueError("dependency_visibility must be between 0 and 1.")
    rates = {
        "unavailable_body": float(unavailable_body_rate),
        "missing_parent": float(missing_parent_rate),
        "lookup_failure": float(lookup_failure_rate),
        "confirmed_external": float(confirmed_external_rate),
    }
    if any(value < 0.0 or value > 1.0 for value in rates.values()):
        raise ValueError("Observation rates must be between 0 and 1.")
    if sum(rates.values()) > 1.0 + 1e-9:
        raise ValueError("Observation rates must sum to at most 1.")
    preset = dict(STRUCTURES[structure])
    if max_depth is not None:
        preset["max_depth"] = int(max_depth)
    if fanout is not None:
        preset["fanout"] = int(fanout)
    if independent_fraction is not None:
        preset["independent_fraction"] = float(independent_fraction)
    if conflict_rate is not None:
        preset["conflict_rate"] = float(conflict_rate)
    if structure == "deep_chain":
        preset["max_depth"] = max(int(preset["max_depth"]), int(n))
    ground, truth = generate_synthetic_mempool(
        n,
        seed,
        capacity_vb=capacity_vb,
        fee_low=fee_low,
        fee_high=fee_high,
        vsize_low=vsize_low,
        vsize_high=vsize_high,
        **preset,
    )
    observed, report = observe_dependencies(
        ground,
        truth,
        seed=int(seed),
        dependency_visibility=visibility,
        **rates,
    )
    dataset_id = f"sim-{structure}-n{int(n)}-seed{int(seed)}-vis{visibility:.2f}"
    report.update({
        "dataset_id": dataset_id,
        "structure": structure,
        "seed": int(seed),
        "transaction_count": int(n),
        "dependency_visibility": visibility,
        "ground_truth_edges": len(truth["edges"]),
        "ground_truth_conflicts": len(truth["conflicts"]),
        "label": "Synthetic Data — Not Live Bitcoin Mempool Data",
        "note": SYNTHETIC_NOTE,
    })
    truth = dict(truth)
    truth["dataset_id"] = dataset_id
    truth["structure"] = structure
    truth["observation"] = {key: value for key, value in report.items() if key != "hidden_parent_txids"}
    return observed, ground, {**truth, "observation_report": report}


def observe_dependencies(
    ground: pd.DataFrame,
    truth: dict[str, Any],
    *,
    seed: int,
    dependency_visibility: float,
    unavailable_body: float,
    missing_parent: float,
    lookup_failure: float,
    confirmed_external: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Copy the ground-truth frame and hide dependency information.

    A hidden parent is unresolved unless the draw explicitly selects a confirmed
    external parent. Omission is not confirmation.
    """
    observed = ground.copy(deep=True)
    present = set(str(item) for item in truth["txids"])
    rng = np.random.default_rng(int(seed) + 1_000_003)
    counts = {
        "kept_visible": 0,
        "unavailable_bodies": 0,
        "unresolved_parents": 0,
        "lookup_failures": 0,
        "confirmed_external_parents": 0,
    }
    hidden_parents: list[str] = []
    for index, row in observed.iterrows():
        refs = row["input_refs"]
        if not isinstance(refs, list) or not refs or refs[0].get("kind") != "parent":
            continue
        if float(rng.random()) < unavailable_body:
            observed.at[index, "input_refs"] = None
            counts["unavailable_bodies"] += 1
            continue
        if float(rng.random()) < float(dependency_visibility):
            counts["kept_visible"] += 1
            continue
        parent = str(refs[0].get("txid"))
        hidden_parents.append(parent)
        roll = float(rng.random())
        if roll < missing_parent:
            kind = "unresolved"
        elif roll < missing_parent + lookup_failure:
            kind = "lookup_failure"
        elif roll < missing_parent + lookup_failure + confirmed_external:
            kind = "confirmed_external"
        else:
            kind = "unresolved"
        external = f"external-{kind}-{seed}-{index}"
        if external in present:
            raise RuntimeError("Synthetic external parent collided with a generated transaction id.")
        if kind == "confirmed_external":
            observed.at[index, "input_refs"] = [{
                "kind": "parent",
                "txid": external,
                "vout": 0,
                "confirmed": True,
            }]
            counts["confirmed_external_parents"] += 1
        elif kind == "lookup_failure":
            observed.at[index, "input_refs"] = [{
                "kind": "parent",
                "txid": external,
                "vout": 0,
                "confirmed": False,
                "lookup_state": "timeout",
            }]
            counts["lookup_failures"] += 1
        else:
            observed.at[index, "input_refs"] = [{
                "kind": "parent",
                "txid": external,
                "vout": 0,
                "confirmed": False,
            }]
            counts["unresolved_parents"] += 1
    report = {
        **counts,
        "dependency_visibility": float(dependency_visibility),
        "missing_parent_rate": float(missing_parent),
        "unavailable_body_rate": float(unavailable_body),
        "lookup_failure_rate": float(lookup_failure),
        "confirmed_external_rate": float(confirmed_external),
        "hidden_parent_txids": hidden_parents,
    }
    return observed, report


def _parent_ref(txid: str, vout: int) -> dict[str, Any]:
    return {"kind": "parent", "txid": txid, "vout": int(vout), "confirmed": False}


def graph_disagreements(graph: dict[str, Any], truth: dict[str, Any]) -> list[str]:
    """Compare constructed edges and conflicts with generator ground truth."""
    expected_edges = {
        (edge["parent_txid"], edge["child_txid"], int(edge["vout"]))
        for edge in truth.get("edges") or []
    }
    actual_edges = {
        (edge["parent_txid"], edge["child_txid"], int(edge["vout"]))
        for edge in graph.get("edges") or []
        if edge.get("vout") is not None
    }
    expected_conflicts = {
        (group["prev_txid"], int(group["vout"]), tuple(group["txids"]))
        for group in truth.get("conflicts") or []
    }
    actual_conflicts = {
        (group["prev_txid"], int(group["vout"]), tuple(group.get("txids") or []))
        for group in graph.get("conflicts") or []
    }
    problems = []
    if actual_edges != expected_edges:
        problems.append(
            f"edges differ: missing {len(expected_edges - actual_edges)}, extra {len(actual_edges - expected_edges)}"
        )
    if actual_conflicts != expected_conflicts:
        problems.append(
            f"conflicts differ: missing {len(expected_conflicts - actual_conflicts)}, extra {len(actual_conflicts - expected_conflicts)}"
        )
    return problems


def best_fee_by_enumeration(frame: pd.DataFrame, capacity_vb: int, *, max_transactions: int = 16) -> dict[str, Any]:
    """Exact fee maximum for a tiny complete instance. Not used by the builders."""
    if len(frame) > max_transactions:
        raise ValueError(f"Enumeration is limited to {max_transactions} transactions.")
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    status = coverage.get("input_status_by_txid") or {}
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": int(capacity_vb)}
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    ordered = []
    for row in frame.to_dict(orient="records"):
        txid = str(row["txid"])
        if status.get(txid) != "complete":
            continue
        fee = fee_measurement(row)
        size = size_measurement(row, capacity)
        if not fee["fee_reliable"] or not size["size_reliable"]:
            continue
        outpoints = []
        for ref in row.get("input_refs") or []:
            if isinstance(ref, dict) and ref.get("kind") == "parent" and ref.get("txid") is not None and isinstance(ref.get("vout"), int):
                outpoints.append((str(ref["txid"]), int(ref["vout"])))
        ordered.append({
            "txid": txid,
            "fee": float(fee["fee_satoshis"]),
            "size": float(size["size"]),
            "ancestors": set(nodes.get(txid, {}).get("ancestor_txids") or []),
            "outpoints": outpoints,
        })
    best_fee = 0.0
    best_ids: list[str] = []
    examined = 0
    total = len(ordered)
    for mask in range(1 << total):
        examined += 1
        chosen = [ordered[index] for index in range(total) if mask & (1 << index)]
        ids = {item["txid"] for item in chosen}
        if any(not item["ancestors"].issubset(ids) for item in chosen):
            continue
        spent: set[tuple[str, int]] = set()
        conflict = False
        for item in chosen:
            for outpoint in item["outpoints"]:
                if outpoint in spent:
                    conflict = True
                    break
                spent.add(outpoint)
            if conflict:
                break
        if conflict:
            continue
        size = sum(item["size"] for item in chosen)
        if size > capacity_vb:
            continue
        fee = sum(item["fee"] for item in chosen)
        if fee > best_fee:
            best_fee = fee
            best_ids = sorted(ids)
    return {
        "source": "synthetic",
        "optimal_fee_satoshis": best_fee,
        "optimal_txids": best_ids,
        "enumerated_subsets": examined,
        "eligible_transactions": total,
        "optimal": True,
        "note": "Exact enumeration of this synthetic instance only. The production selector remains a heuristic.",
    }
