"""Paired synthetic seeds. Not a live-mempool measurement.

Writes experiment_outputs/synthetic_paired_seeds.json and does not append to runs.jsonl.
"""

from __future__ import annotations

import json
import statistics
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
SEEDS = 30
SIZE = 200


def main() -> None:
    _regressor, ranker, calibrator, features = load_active_models()
    rows = []
    for plan in PLANS:
        for seed in range(SEEDS):
            frame, truth = generate_synthetic_mempool(
                SIZE,
                5000 + seed,
                max_depth=plan["max_depth"],
                fanout=plan["fanout"],
                independent_fraction=plan["independent_fraction"],
                conflict_rate=plan["conflict_rate"],
            )
            limit = max(200, min(1_000_000, int(frame["vsize_vb"].sum() * 0.25)))
            _resolved, capacity = resolve_capacity(frame, limit)
            tracemalloc.start()
            started = perf_counter()
            graph = build_dependency_graph(frame)
            graph_seconds = perf_counter() - started
            fee = select_dependency_fee_rate(frame, capacity, graph=graph)
            ml = build_dependency_aware_ai_block(
                frame,
                ranker,
                features,
                capacity,
                calibrator=calibrator,
                model={"active_version": "legacy", "model_role": "legacy_unvalidated", "predictions_are_validated": False},
                graph=graph,
            )
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            fee_value = float(fee.get("total_fee_satoshis") or 0)
            ml_value = float(ml.get("total_fee_satoshis") or 0)
            rows.append({
                "source": "synthetic",
                "note": SYNTHETIC_NOTE,
                "plan": plan["name"],
                "n": SIZE,
                "seed": 5000 + seed,
                "capacity_vb": limit,
                "graph_matches_ground_truth": graph_disagreements(graph, truth) == [],
                "graph_seconds": round(graph_seconds, 4),
                "fee_satoshis": fee_value,
                "fee_tx_count": len(fee.get("txids") or []),
                "fee_size": fee.get("total_size"),
                "fee_validation": (fee.get("validation") or {}).get("status"),
                "fee_selection_seconds": (fee.get("runtime") or {}).get("selection_seconds"),
                "fee_validation_seconds": (fee.get("runtime") or {}).get("validation_seconds"),
                "ml_fee_satoshis": ml_value,
                "ml_tx_count": len(ml.get("txids") or []),
                "ml_size": ml.get("total_size"),
                "ml_validation": (ml.get("validation") or {}).get("status"),
                "ml_score_seconds": (ml.get("runtime") or {}).get("score_seconds"),
                "ml_selection_seconds": (ml.get("runtime") or {}).get("selection_seconds"),
                "fee_gap_ml_minus_fee_rate": ml_value - fee_value,
                "peak_traced_bytes": peak,
                "optimal": False,
            })
            print(plan["name"], seed, "fee", int(fee_value), "ml", int(ml_value), "gap", int(ml_value - fee_value))
    summary = []
    for plan in PLANS:
        gaps = [row["fee_gap_ml_minus_fee_rate"] for row in rows if row["plan"] == plan["name"]]
        summary.append({
            "plan": plan["name"],
            "seeds": len(gaps),
            "mean_gap_satoshis": statistics.fmean(gaps),
            "stdev_gap_satoshis": statistics.stdev(gaps) if len(gaps) > 1 else 0,
            "ml_higher_fee": sum(1 for gap in gaps if gap > 0),
            "ml_lower_fee": sum(1 for gap in gaps if gap < 0),
            "tie": sum(1 for gap in gaps if gap == 0),
        })
        print("SUMMARY", summary[-1])
    path = Path("experiment_outputs") / "synthetic_paired_seeds.json"
    path.write_text(json.dumps({"source": "synthetic", "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
