"""Bounded pathwidth measurements. Does not touch the scalability grid."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from dependency_selector import select_dependency_fee_rate
from dck_pathwidth import select_pathwidth_exact
from synthetic_mempool import best_fee_by_enumeration


OUT = Path("experiment_outputs/pathwidth_exact")


def _tx(txid, fee, vsize, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / vsize,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid):
    return {"kind": "parent", "txid": txid, "vout": 0, "confirmed": False}


def _coinbase():
    return [{"kind": "coinbase"}]


def _capacity(limit):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def _chain(count, limit):
    rows = [_tx("c000", 5, 2, _coinbase())]
    for index in range(1, count):
        rows.append(_tx(f"c{index:03d}", 3 + (index % 5), 2, [_parent(f"c{index - 1:03d}")]))
    return pd.DataFrame(rows), limit


def _dependency_star(leaves, limit):
    rows = [_tx("hub", 2, 1, _coinbase())]
    for index in range(leaves):
        rows.append(_tx(f"leaf{index}", 6, 1, _parent_vout("hub", index)))
    return pd.DataFrame(rows), limit


def _parent_vout(txid, vout):
    return [{"kind": "parent", "txid": txid, "vout": vout, "confirmed": False}]


def _star(leaves, limit):
    rows = [_tx("hub", 2, 1, _coinbase())]
    for index in range(leaves):
        rows.append(_tx(f"leaf{index}", 6, 1, [_parent("hub")]))
    return pd.DataFrame(rows), limit


def _row(name, frame, limit):
    capacity = _capacity(limit)
    solved = select_pathwidth_exact(frame, capacity, time_limit_seconds=3.0)
    greedy = select_dependency_fee_rate(frame, capacity)
    oracle = None
    if len(frame) <= 16 and solved.get("status") == "success":
        oracle = best_fee_by_enumeration(frame, limit)
    runtime = solved.get("runtime") or {}
    decomposition = solved.get("decomposition") or {}
    return {
        "name": name,
        "transactions": int(len(frame)),
        "eligible_transactions": (solved.get("eligibility") or {}).get("eligible_transactions"),
        "capacity": limit,
        "status": solved.get("status"),
        "exactness": solved.get("exactness"),
        "optimal": solved.get("optimal"),
        "reason": solved.get("reason"),
        "decomposition_method": decomposition.get("method"),
        "decomposition_width": decomposition.get("width"),
        "minimum_width_proven": decomposition.get("minimum_width_proven"),
        "nice_bags": decomposition.get("nice_bags"),
        "decomposition_seconds": runtime.get("decomposition_seconds"),
        "dp_seconds": runtime.get("dp_seconds"),
        "total_seconds": runtime.get("total_seconds"),
        "peak_traced_bytes": runtime.get("peak_traced_bytes"),
        "state_count": runtime.get("state_count"),
        "exact_fee_satoshis": solved.get("total_fee_satoshis"),
        "exact_size": solved.get("total_size"),
        "fee_rate_fee_satoshis": greedy.get("total_fee_satoshis"),
        "fee_rate_gap_vs_exact": None
        if solved.get("total_fee_satoshis") is None
        else greedy.get("total_fee_satoshis") - solved.get("total_fee_satoshis"),
        "enumeration_fee_satoshis": None if oracle is None else oracle.get("optimal_fee_satoshis"),
        "matches_enumeration": None
        if oracle is None or solved.get("total_fee_satoshis") is None
        else solved.get("total_fee_satoshis") == oracle.get("optimal_fee_satoshis"),
        "validation_status": None if not solved.get("validation") else solved["validation"].get("status"),
    }


def main() -> None:
    cases = []
    for count in (8, 16, 24, 40):
        frame, limit = _chain(count, 20)
        cases.append(_row(f"chain-{count}", frame, limit))
    frame, limit = _star(7, 4)
    cases.append(_row("conflict-star-8", frame, limit))
    branched, branched_limit = _star(11, 6)
    cases.append(_row("conflict-star-12-no-decomposition", branched, branched_limit))
    dependency_star, dependency_limit = _dependency_star(7, 4)
    cases.append(_row("dependency-star-8", dependency_star, dependency_limit))
    cases.append(_row("chain-40-capacity-2000", *_chain(40, 2_000)))
    cases.append(_row("chain-40-capacity-8000", *_chain(40, 8_000)))
    greedy_gap = pd.DataFrame([
        _tx("parent", 10, 50, _coinbase()),
        _tx("child", 100, 50, [_parent("parent")]),
        _tx("other", 60, 50, _coinbase()),
    ])
    cases.append(_row("greedy-gap-3", greedy_gap, 100))
    wide = pd.DataFrame([
        _tx(f"k{index}", 5 + index, 1, _coinbase())
        for index in range(10)
    ])
    # Ten mutually conflicting spends would be a clique. These are independent,
    # so the graph is edgeless and the path decomposition has width 0.
    cases.append(_row("independent-10", wide, 4))
    unsupported = _row("chain-30-capacity-100000", *_chain(30, 100_000))
    cases.append(unsupported)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "synthetic",
        "note": "Bounded pathwidth probe. Not part of the 90-cell scalability grid and not a live snapshot.",
        "state_limit": 2_000_000,
        "time_limit_seconds": 3.0,
        "cases": cases,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
