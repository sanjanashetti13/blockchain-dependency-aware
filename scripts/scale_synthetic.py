"""Synthetic scalability grid. Not a live-mempool measurement.

Writes experiment_outputs/synthetic_scale_results.json and does not append to
the live experiment log.
"""

from __future__ import annotations

import json
import tracemalloc
from pathlib import Path
from time import perf_counter

from block_builder import build_dependency_aware_ai_block
from comparison_cycle import resolve_capacity
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from model_registry import load_active_models
from synthetic_mempool import SYNTHETIC_NOTE, generate_synthetic_mempool, graph_disagreements


PLANS = (
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.08},
)
SIZES = (500, 1000, 2000, 5000, 10000)


def _capacity(frame, limit: int) -> dict:
    _resolved, capacity = resolve_capacity(frame, limit)
    return capacity


def main() -> None:
    regressor, ranker, calibrator, features = load_active_models()
    del regressor

    rows = []
    for size in SIZES:
        for plan in PLANS:
            seed = 1000 + size + len(plan["name"])
            frame, truth = generate_synthetic_mempool(
                size,
                seed,
                max_depth=plan["max_depth"],
                fanout=plan["fanout"],
                independent_fraction=plan["independent_fraction"],
                conflict_rate=plan["conflict_rate"],
            )
            total_vsize = int(frame["vsize_vb"].sum())
            limit = max(200, min(1_000_000, int(total_vsize * 0.25)))
            capacity = _capacity(frame, limit)
            tracemalloc.start()
            started = perf_counter()
            graph = build_dependency_graph(frame)
            graph_seconds = perf_counter() - started
            disagreements = graph_disagreements(graph, truth)
            fee_started = perf_counter()
            fee = select_dependency_fee_rate(frame, capacity, graph=graph)
            fee_select = perf_counter() - fee_started
            ml_started = perf_counter()
            ml = build_dependency_aware_ai_block(
                frame,
                ranker,
                features,
                capacity,
                calibrator=calibrator,
                model={"active_version": "legacy", "model_role": "legacy_unvalidated", "predictions_are_validated": False},
                graph=graph,
            )
            ml_total = perf_counter() - ml_started
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            elapsed = perf_counter() - started
            row = {
                "source": "synthetic",
                "note": SYNTHETIC_NOTE,
                "plan": plan["name"],
                "n": size,
                "seed": seed,
                "max_depth": plan["max_depth"],
                "fanout": plan["fanout"],
                "independent_fraction": plan["independent_fraction"],
                "conflict_rate": plan["conflict_rate"],
                "capacity_vb": limit,
                "graph_seconds": round(graph_seconds, 4),
                "graph_matches_ground_truth": disagreements == [],
                "graph_disagreements": disagreements,
                "fee_selection_seconds": round(fee_select, 4),
                "fee_total_seconds": round(fee.get("runtime", {}).get("total_seconds") or fee_select, 4),
                "fee_tx_count": len(fee.get("txids") or []),
                "fee_satoshis": fee.get("total_fee_satoshis"),
                "fee_size": fee.get("total_size"),
                "fee_validation": (fee.get("validation") or {}).get("status"),
                "fee_optimal": fee.get("optimal"),
                "ml_seconds": round(ml_total, 4),
                "ml_score_seconds": (ml.get("runtime") or {}).get("score_seconds"),
                "ml_selection_seconds": (ml.get("runtime") or {}).get("selection_seconds"),
                "ml_tx_count": len(ml.get("txids") or []),
                "ml_fee_satoshis": ml.get("total_fee_satoshis"),
                "ml_size": ml.get("total_size"),
                "ml_validation": (ml.get("validation") or {}).get("status"),
                "ml_optimal": ml.get("optimal"),
                "eligible": (fee.get("eligibility") or {}).get("eligible_transactions"),
                "peak_traced_bytes": peak,
                "end_to_end_seconds": round(elapsed, 4),
                "throughput_tx_per_s": round(size / elapsed, 2) if elapsed else None,
            }
            rows.append(row)
            print(
                plan["name"],
                size,
                "graph",
                row["graph_seconds"],
                "fee",
                row["fee_satoshis"],
                row["fee_selection_seconds"],
                "ml",
                row["ml_fee_satoshis"],
                row["ml_seconds"],
                "valid",
                row["fee_validation"],
                row["ml_validation"],
                "match",
                row["graph_matches_ground_truth"],
            )
    path = Path("experiment_outputs") / "synthetic_scale_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source": "synthetic", "rows": rows}, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
