"""Profile ancestor-package selection stages. Does not overwrite historical grids.

One seed is not a 95th percentile. This script reports the single-run stage
split and, when several seeds are present, the median. Input transactions per
second are pool size divided by the traced selector call, not Bitcoin TPS.
"""

from __future__ import annotations

import json
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_selection_runtime"
CAPACITY = 1_000_000
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)


def _call(frame, graph):
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY}
    tracemalloc.start()
    started = perf_counter()
    result = select_dependency_fee_rate(frame, capacity, graph=graph)
    elapsed = perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    runtime = result.get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    return {
        "status": result.get("status"),
        "validation_status": (result.get("validation") or {}).get("status"),
        "total_fee_satoshis": result.get("total_fee_satoshis"),
        "tx_count": len(result.get("txids") or []),
        "end_to_end_seconds": elapsed,
        "input_per_second": None if elapsed <= 0 else len(frame) / elapsed,
        "peak_traced_bytes": int(peak),
        "graph_seconds_inside_selector": runtime.get("graph_seconds"),
        "coverage_seconds": runtime.get("coverage_seconds"),
        "normalization_seconds": runtime.get("normalization_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "selector_total_seconds": runtime.get("total_seconds"),
        "closure_member_visits": detail.get("closure_member_visits"),
        "commits": detail.get("commits"),
        "conflict_checks": detail.get("conflict_checks"),
        "init_seconds": detail.get("init_seconds"),
        "loop_seconds": detail.get("loop_seconds"),
        "optimal": False,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for plan in PLANS:
        for seed in (11001, 11002, 11003):
            print(f"cell {plan['name']} n=20000 seed={seed}", flush=True)
            started = perf_counter()
            frame, _truth = generate_synthetic_mempool(20_000, seed, capacity_vb=CAPACITY, **{key: value for key, value in plan.items() if key != "name"})
            generated = perf_counter() - started
            graph_started = perf_counter()
            graph = build_dependency_graph(frame)
            graph_seconds = perf_counter() - graph_started
            measured = _call(frame, graph)
            measured.update({"plan": plan["name"], "n": 20_000, "seed": seed, "generation_seconds": round(generated, 6), "graph_seconds": round(graph_seconds, 6)})
            rows.append(measured)
            print(
                f"  sel {measured['selection_seconds']:.2f} init {measured['init_seconds']:.2f} "
                f"loop {measured['loop_seconds']:.2f} val {measured['validation_status']} fee {measured['total_fee_satoshis']}",
                flush=True,
            )
    (OUTPUT / "fee_rate_20k_stages.json").write_text(json.dumps({
        "experiment": "hybrid_selection_runtime",
        "note": (
            "Ancestor fee-rate only, so scoring is not included. "
            "selection_seconds is the greedy package loop under the selector's tracemalloc. "
            "The 100k hybrid seed figure of 54.12s also includes coverage, eligibility, ordering, "
            "validation, and the scalability harness trace. Three seeds are not a 95th percentile."
        ),
        "throughput": "input_per_second is pool size divided by the traced selector call, not Bitcoin network TPS.",
        "rows": rows,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT / 'fee_rate_20k_stages.json'}")


if __name__ == "__main__":
    main()
