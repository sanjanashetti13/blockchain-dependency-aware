"""Bounded exact-versus-fee-rate gaps. Does not touch older experiment outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from dck_pathwidth import select_pathwidth_exact
from synthetic_mempool import best_fee_by_enumeration, generate_synthetic_mempool


OUT = ROOT / "experiment_outputs" / "exact_heuristic_gap"


def _percentage(exact_fee, heuristic_fee):
    """(heuristic - exact) / exact * 100. Undefined when the exact fee is 0 and the fees differ."""
    if exact_fee is None or heuristic_fee is None:
        return None
    gap = float(heuristic_fee) - float(exact_fee)
    if float(exact_fee) == 0:
        return 0.0 if gap == 0 else None
    return gap / float(exact_fee) * 100.0


def _case(name, seed, n, capacity, **kwargs):
    frame, truth = generate_synthetic_mempool(
        n,
        seed,
        capacity_vb=capacity,
        fee_low=3,
        fee_high=30,
        vsize_low=2,
        vsize_high=4,
        **kwargs,
    )
    cap = {"column": "vsize_vb", "unit": "vB", "limit": capacity}
    graph = build_dependency_graph(frame)
    solved = select_pathwidth_exact(frame, cap, graph=graph, time_limit_seconds=3.0)
    greedy = select_dependency_fee_rate(frame, cap)
    exact_fee = solved.get("total_fee_satoshis")
    greedy_fee = greedy.get("total_fee_satoshis")
    oracle = None
    if len(frame) <= 16 and solved.get("status") == "success":
        oracle = best_fee_by_enumeration(frame, capacity)
    runtime = solved.get("runtime") or {}
    decomposition = solved.get("decomposition") or {}
    gap = None if exact_fee is None or greedy_fee is None else float(greedy_fee) - float(exact_fee)
    return {
        "name": name,
        "seed": seed,
        "transactions": int(len(frame)),
        "eligible_transactions": (solved.get("eligibility") or {}).get("eligible_transactions"),
        "edges": len(truth["edges"]),
        "conflicts": len(truth["conflicts"]),
        "max_depth": truth["max_depth"],
        "fanout": truth["fanout"],
        "independent_fraction": truth["independent_fraction"],
        "conflict_rate": truth["conflict_rate"],
        "capacity": capacity,
        "status": solved.get("status"),
        "exactness": solved.get("exactness"),
        "optimal": solved.get("optimal"),
        "reason": solved.get("reason"),
        "decomposition_method": decomposition.get("method"),
        "decomposition_width": decomposition.get("width"),
        "minimum_width_proven": decomposition.get("minimum_width_proven"),
        "decomposition_seconds": runtime.get("decomposition_seconds"),
        "dp_seconds": runtime.get("dp_seconds"),
        "total_seconds": runtime.get("total_seconds"),
        "state_count": runtime.get("state_count"),
        "peak_traced_bytes": runtime.get("peak_traced_bytes"),
        "exact_fee_satoshis": exact_fee,
        "fee_rate_fee_satoshis": greedy_fee,
        "absolute_gap_fee_rate_minus_exact": gap,
        "percentage_gap": _percentage(exact_fee, greedy_fee),
        "percentage_definition": "(ancestor fee-rate fee - exact fee) / exact fee * 100. Undefined when the exact fee is 0 and the fees differ.",
        "exact_validation_status": None if not solved.get("validation") else solved["validation"].get("status"),
        "fee_rate_validation_status": validate_candidate(frame, greedy.get("txids") or [], cap, graph).get("status"),
        "enumeration_fee_satoshis": None if oracle is None else oracle.get("optimal_fee_satoshis"),
        "matches_enumeration": None
        if oracle is None or exact_fee is None
        else float(exact_fee) == float(oracle.get("optimal_fee_satoshis")),
        "ml_compared": False,
        "ml_reason": "These synthetic rows were not scored by the XGBoost feature matrix. No scores were invented.",
    }


def main() -> None:
    seeds = (51001, 51002, 51003)
    specs = [
        ("independent", dict(n=8, capacity=12, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)),
        ("chain", dict(n=10, capacity=16, max_depth=20, fanout=1, independent_fraction=0.0, conflict_rate=0.0)),
        ("chain-tight", dict(n=10, capacity=8, max_depth=20, fanout=1, independent_fraction=0.0, conflict_rate=0.0)),
        ("branch", dict(n=6, capacity=14, max_depth=2, fanout=3, independent_fraction=0.2, conflict_rate=0.0)),
        ("conflicts", dict(n=6, capacity=14, max_depth=2, fanout=3, independent_fraction=0.2, conflict_rate=0.7)),
        ("shared-tight", dict(n=6, capacity=6, max_depth=2, fanout=3, independent_fraction=0.2, conflict_rate=0.0)),
    ]
    rows = []
    for name, spec in specs:
        for seed in seeds:
            rows.append(_case(f"{name}-seed-{seed}", seed, **spec))
    success = [row for row in rows if row["exactness"] == "exact"]
    gaps = [row["absolute_gap_fee_rate_minus_exact"] for row in success]
    summary = {
        "source": "synthetic",
        "note": "Bounded exact-versus-ancestor-fee-rate sample. Not part of the 90-cell scalability grid and not a live snapshot.",
        "instances": len(rows),
        "exact": len(success),
        "zero_gap": sum(1 for gap in gaps if gap == 0),
        "heuristic_lower": sum(1 for gap in gaps if gap is not None and gap < 0),
        "heuristic_higher": sum(1 for gap in gaps if gap is not None and gap > 0),
        "unsupported": sum(1 for row in rows if row["status"] == "unsupported"),
        "incomplete": sum(1 for row in rows if row["status"] == "incomplete"),
        "failed": sum(1 for row in rows if row["status"] == "failed"),
        "enumeration_matches": sum(1 for row in success if row["matches_enumeration"] is True),
        "enumeration_mismatches": sum(1 for row in success if row["matches_enumeration"] is False),
        "ml_compared": False,
        "cases": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
