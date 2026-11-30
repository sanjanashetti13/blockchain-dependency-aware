"""Deterministic synthetic pool for dependency and conflict checks.

The rows use the fields the existing selectors already read. They are not
Bitcoin network transactions, and a result on this pool is not a measurement
of network throughput.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import pandas as pd


DATASET_ID = "controlled-dependency-benchmark"
DISPLAY_NAME = "Controlled Dependency Benchmark"
SEED = 2021
CAPACITY_VB = 800
SOURCE_TYPE = "synthetic"
FOUND_AT = "2021-06-15T12:00:00+00:00"
NOTE = (
    "Synthetic controlled benchmark generated in this process from a fixed seed. "
    "It is not a Bitcoin network snapshot, not a historical mempool log, and not evidence of actual network throughput. "
    "The capacity is an experimental limit for this pool."
)

# slug, fee satoshis, virtual size, optional (parent slug, vout)
_SPEC: tuple[tuple[str, int, int, Optional[tuple[str, int]]], ...] = (
    ("ind-a", 600, 100, None),
    ("ind-b", 500, 100, None),
    ("ind-c", 420, 140, None),
    ("ind-d", 180, 90, None),
    ("trap-parent", 40, 120, None),
    ("trap-child", 2000, 100, ("trap-parent", 0)),
    ("chain-0", 200, 80, None),
    ("chain-1", 300, 80, ("chain-0", 0)),
    ("chain-2", 800, 80, ("chain-1", 0)),
    ("branch-root", 150, 100, None),
    ("branch-left", 400, 70, ("branch-root", 0)),
    ("branch-right", 350, 70, ("branch-root", 1)),
    ("conflict-parent", 80, 100, None),
    ("conflict-high", 2500, 100, ("conflict-parent", 0)),
    ("conflict-low", 2400, 100, ("conflict-parent", 0)),
)


def generate_controlled_benchmark(seed: int = SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the same pool for the same seed.

    Parents are earlier rows, so the dependency graph has no cycles. The two
    conflict transactions spend one shared outpoint. The low-fee parent and
    its high-fee child are a package the individual fee-rate order can miss
    when the experimental capacity is tight.
    """
    chosen = int(seed)
    if chosen < 0:
        raise ValueError("seed must be non-negative.")
    txid_of = {slug: f"bench-{chosen}-{slug}" for slug, _fee, _vsize, _parent in _SPEC}
    order = [slug for slug, _fee, _vsize, _parent in _SPEC]
    position = {slug: index for index, slug in enumerate(order)}
    inputs: dict[str, list[dict[str, Any]]] = {}
    spenders: dict[tuple[str, int], list[str]] = {}
    edges = []
    for slug, _fee, _vsize, parent in _SPEC:
        if parent is None:
            inputs[slug] = [{"kind": "coinbase"}]
            continue
        parent_slug, vout = parent
        if parent_slug not in position or position[parent_slug] >= position[slug]:
            raise ValueError(f"{slug} does not spend an earlier transaction.")
        parent_txid = txid_of[parent_slug]
        inputs[slug] = [{"kind": "parent", "txid": parent_txid, "vout": int(vout), "confirmed": False}]
        spenders.setdefault((parent_txid, int(vout)), []).append(txid_of[slug])
        edges.append({
            "parent_txid": parent_txid,
            "child_txid": txid_of[slug],
            "vout": int(vout),
        })
    conflicts = [
        {"prev_txid": parent_txid, "vout": vout, "txids": sorted(users)}
        for (parent_txid, vout), users in sorted(spenders.items())
        if len(users) >= 2
    ]
    rows = []
    for slug, fee, vsize, _parent in _SPEC:
        rows.append({
            "txid": txid_of[slug],
            "fee": int(fee),
            "fee_rate": int(fee) / int(vsize),
            "size": int(vsize),
            "vsize": int(vsize),
            "vsize_vb": float(vsize),
            "vsize_reliable": True,
            "weight": int(vsize) * 4,
            "fee_rate_basis": "sat_per_vb",
            "found_at": FOUND_AT,
            "input_refs": inputs[slug],
        })
    fingerprint = hashlib.sha256(
        json.dumps({"seed": chosen, "rows": rows}, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    truth = {
        "dataset_id": DATASET_ID,
        "display_name": DISPLAY_NAME,
        "source_type": SOURCE_TYPE,
        "real_bitcoin_snapshot": False,
        "real_network_throughput": False,
        "note": NOTE,
        "seed": chosen,
        "capacity_vb": CAPACITY_VB,
        "transaction_count": len(rows),
        "fingerprint": fingerprint,
        "txids": [row["txid"] for row in rows],
        "edges": edges,
        "conflicts": conflicts,
        "patterns": {
            "independent": [txid_of[slug] for slug in ("ind-a", "ind-b", "ind-c", "ind-d")],
            "low_fee_parent": txid_of["trap-parent"],
            "high_fee_child": txid_of["trap-child"],
            "chain": [txid_of[slug] for slug in ("chain-0", "chain-1", "chain-2")],
            "branch_root": txid_of["branch-root"],
            "branch_children": [txid_of["branch-left"], txid_of["branch-right"]],
            "conflict_txids": [txid_of["conflict-high"], txid_of["conflict-low"]],
        },
    }
    return pd.DataFrame(rows), truth
