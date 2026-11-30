"""Residual exact gap after the current local search. Does not change selectors.

Seeds 15011-15016 are development. Seeds 16011-16014 are final evaluation.
The final slice is not used to change the generator or to propose a neighborhood.
"""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from dck_pathwidth import SOLVER_VERSION, select_pathwidth_exact
from fee_local_search import select_fee_improving_local_search
from strategy_comparison import valid_revenue
from synthetic_mempool import generate_synthetic_mempool

OUT = ROOT / "experiment_outputs" / "residual_gap_study"
DEV_SEEDS = tuple(range(15011, 15017))
FINAL_SEEDS = tuple(range(16011, 16015))
# Recorded elsewhere. These seeds are not reused.
EXCLUDED_SEEDS = frozenset(
    list(range(51001, 51004))
    + list(range(51011, 51019))
    + list(range(61011, 61019))
    + list(range(93001, 93049))
    + list(range(11001, 11004))
    + list(range(12001, 12004))
    + [13001, 71011, 92002, 92043, 92044, 92047, 92336, 92351, 92375, 92428, 92470, 92481, 92553]
)
N = 9
CAPACITIES = (12, 18)
FEE_LOW, FEE_HIGH = 3, 40
VSIZE_LOW, VSIZE_HIGH = 2, 6
SCREEN_PERCENT = 0.1
SPECS = (
    ("independent", dict(max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)),
    ("chain", dict(max_depth=20, fanout=1, independent_fraction=0.0, conflict_rate=0.0)),
    ("branch", dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.0)),
    ("conflicts", dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.5)),
    ("mixed", dict(max_depth=3, fanout=2, independent_fraction=0.4, conflict_rate=0.3)),
)


def _capacity(limit: int) -> dict:
    return {"column": "vsize_vb", "unit": "vB", "limit": int(limit)}


def _percent(gap, exact_fee):
    if gap is None or exact_fee in (None, 0):
        return None
    return 100.0 * float(gap) / float(exact_fee)


def evaluate_instance(name, split, seed, structure, spec, capacity):
    frame, truth = generate_synthetic_mempool(
        N, seed, capacity_vb=capacity, fee_low=FEE_LOW, fee_high=FEE_HIGH,
        vsize_low=VSIZE_LOW, vsize_high=VSIZE_HIGH, **spec,
    )
    cap = _capacity(capacity)
    started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - started
    started = perf_counter()
    ancestor = select_dependency_fee_rate(frame, cap, graph=graph, trace_memory=False)
    ancestor_seconds = perf_counter() - started
    started = perf_counter()
    local = select_fee_improving_local_search(frame, cap, graph=graph, proposal="fee_rate")
    local_seconds = perf_counter() - started
    started = perf_counter()
    exact = select_pathwidth_exact(frame, cap, graph=graph, time_limit_seconds=5.0)
    exact_seconds = perf_counter() - started
    exact_ok = (
        exact.get("status") == "success"
        and exact.get("optimal") is True
        and exact.get("exactness") == "exact"
    )
    exact_fee = valid_revenue(exact.get("validation"), optimal=True, exactness="exact") if exact_ok else None
    ancestor_fee = valid_revenue(ancestor.get("validation"))
    local_fee = valid_revenue(local.get("validation"))
    gap = None if exact_fee is None or local_fee is None else float(exact_fee) - float(local_fee)
    ancestor_ids = set(ancestor.get("txids") or [])
    exact_ids = set(exact.get("txids") or []) if exact_fee is not None else set()
    removed = sorted(ancestor_ids - exact_ids)
    added = sorted(exact_ids - ancestor_ids)
    return {
        "name": name,
        "split": split,
        "seed": int(seed),
        "structure": structure,
        "transactions": int(len(frame)),
        "capacity_vb": int(capacity),
        "dependency_edges": len(truth["edges"]),
        "conflict_groups": len(truth["conflicts"]),
        "ancestor_fee_satoshis": ancestor_fee,
        "ancestor_validation_status": (ancestor.get("validation") or {}).get("status"),
        "local_search_fee_satoshis": local_fee,
        "local_search_validation_status": (local.get("validation") or {}).get("status"),
        "local_search_pair_removal": (local.get("search") or {}).get("pair_removal"),
        "exact_fee_satoshis": exact_fee,
        "exact_status": exact.get("status"),
        "exactness": exact.get("exactness"),
        "optimal": exact.get("optimal"),
        "exact_validation_status": None if not exact.get("validation") else exact["validation"].get("status"),
        "exact_reason": exact.get("reason"),
        "decomposition_method": (exact.get("decomposition") or {}).get("method"),
        "decomposition_width": (exact.get("decomposition") or {}).get("width"),
        "gap_satoshis": gap,
        "relative_gap_percent": _percent(gap, exact_fee),
        "matches_exact": bool(gap is not None and abs(gap) <= 1e-9),
        "screen_0_1_percent": bool(gap is not None and _percent(gap, exact_fee) is not None and _percent(gap, exact_fee) + 1e-12 >= SCREEN_PERCENT),
        "ancestor_only_count": len(removed),
        "exact_only_count": len(added),
        "graph_seconds": round(graph_seconds, 6),
        "ancestor_seconds": round(ancestor_seconds, 6),
        "local_search_seconds": round(local_seconds, 6),
        "exact_seconds": round(exact_seconds, 6),
    }


def _median(values):
    return None if not values else float(statistics.median(values))


def _mean(values):
    return None if not values else float(statistics.fmean(values))


def summarize(rows):
    compared = [row for row in rows if row["gap_satoshis"] is not None]
    gaps = [row for row in compared if row["gap_satoshis"] > 1e-9]
    relative = [row["relative_gap_percent"] for row in compared if row["relative_gap_percent"] is not None]
    by_structure = {}
    for structure, _spec in SPECS:
        part = [row for row in compared if row["structure"] == structure]
        part_gaps = [row for row in part if row["gap_satoshis"] > 1e-9]
        seeds = sorted({row["seed"] for row in part_gaps if row["screen_0_1_percent"]})
        by_structure[structure] = {
            "exact_compared": len(part),
            "matches_exact": sum(1 for row in part if row["matches_exact"]),
            "residual_gaps": len(part_gaps),
            "median_relative_gap_percent": _median([row["relative_gap_percent"] for row in part if row["relative_gap_percent"] is not None]),
            "max_gap_satoshis": None if not part_gaps else max(row["gap_satoshis"] for row in part_gaps),
            "seeds_with_screened_gap": seeds,
        }
    return {
        "instances": len(rows),
        "exact_compared": len(compared),
        "exact_incomplete_or_uncredited": len(rows) - len(compared),
        "incomplete_names": [row["name"] for row in rows if row["gap_satoshis"] is None],
        "matches_exact": sum(1 for row in compared if row["matches_exact"]),
        "match_percent_of_exact": None if not compared else 100.0 * sum(1 for row in compared if row["matches_exact"]) / len(compared),
        "residual_gap_instances": len(gaps),
        "median_relative_gap_percent": _median(relative),
        "mean_relative_gap_percent": _mean(relative),
        "max_relative_gap_percent": None if not relative else max(relative),
        "max_gap_satoshis": None if not gaps else max(row["gap_satoshis"] for row in gaps),
        "total_gap_satoshis": float(sum(row["gap_satoshis"] for row in gaps)),
        "screened_0_1_percent": sum(1 for row in compared if row["screen_0_1_percent"]),
        "by_structure": by_structure,
        "pair_removal_enabled": any(row["local_search_pair_removal"] for row in rows),
        "invalid_local": [row["name"] for row in rows if row["local_search_validation_status"] not in {"pass", "empty"}],
        "invalid_ancestor": [row["name"] for row in rows if row["ancestor_validation_status"] not in {"pass", "empty"}],
    }


def decide(final_summary):
    """GO only when one pre-registered structure gaps on two or more final seeds."""
    repeated = [
        structure
        for structure, item in final_summary["by_structure"].items()
        if len(item["seeds_with_screened_gap"]) >= 2
    ]
    return {
        "decision": "GO" if repeated else "NO-GO",
        "repeated_structures": repeated,
        "rule": (
            "Final-evaluation only. A structure is repeated when at least two of its "
            "seeds have a local-search gap of at least 0.1 percent of a positive exact fee. "
            "Incomplete exact results are not zero gaps. Development rows do not count."
        ),
    }


def main() -> None:
    collision = (set(DEV_SEEDS) | set(FINAL_SEEDS)) & EXCLUDED_SEEDS
    if collision:
        raise SystemExit(f"Seed collision: {sorted(collision)}")
    rows = []
    for structure, spec in SPECS:
        for capacity in CAPACITIES:
            for split, seeds in (("development", DEV_SEEDS), ("final_evaluation", FINAL_SEEDS)):
                for seed in seeds:
                    name = f"{structure}-cap{capacity}-seed{seed}"
                    rows.append(evaluate_instance(name, split, seed, structure, spec, capacity))
    development = summarize([row for row in rows if row["split"] == "development"])
    final = summarize([row for row in rows if row["split"] == "final_evaluation"])
    decision = decide(final)
    manifest = {
        "solver_version": SOLVER_VERSION,
        "solver_time_limit_seconds": 5.0,
        "solver_state_limit": 2_000_000,
        "layout_max_vertices": 9,
        "n": N,
        "capacities_vb": list(CAPACITIES),
        "fee_low": FEE_LOW,
        "fee_high": FEE_HIGH,
        "vsize_low": VSIZE_LOW,
        "vsize_high": VSIZE_HIGH,
        "structures": {name: spec for name, spec in SPECS},
        "development_seeds": list(DEV_SEEDS),
        "final_evaluation_seeds": list(FINAL_SEEDS),
        "excluded_seeds": sorted(EXCLUDED_SEEDS),
        "screen_percent": SCREEN_PERCENT,
        "pair_removal": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "command": "python -m experiments.residual_gap_study.run_study",
    }
    summary = {
        "decision": decision["decision"],
        "decision_detail": decision,
        "development": development,
        "final_evaluation": final,
        "manifest": manifest,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (OUT / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    digest = hashlib.sha256((OUT / "rows.jsonl").read_bytes()).hexdigest()
    summary["rows_sha256"] = digest
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "decision": decision["decision"],
        "repeated": decision["repeated_structures"],
        "final_matches": final["matches_exact"],
        "final_compared": final["exact_compared"],
        "final_gaps": final["residual_gap_instances"],
        "final_screened": final["screened_0_1_percent"],
        "final_median_percent": final["median_relative_gap_percent"],
        "final_max_sat": final["max_gap_satoshis"],
        "final_total_gap_sat": final["total_gap_satoshis"],
        "final_incomplete": final["exact_incomplete_or_uncredited"],
        "development_gaps": development["residual_gap_instances"],
        "development_compared": development["exact_compared"],
    }, indent=2))


if __name__ == "__main__":
    main()
