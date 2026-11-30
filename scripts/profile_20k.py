"""One 20,000-transaction profile. Synthetic only. Does not write runs.jsonl."""

from __future__ import annotations

import cProfile
import json
import pstats
import sys
import tracemalloc
from io import StringIO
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
from synthetic_mempool import generate_synthetic_mempool


def main() -> None:
    _regressor, ranker, calibrator, features = load_active_models()
    frame, _truth = generate_synthetic_mempool(
        20_000, 11001, max_depth=2, fanout=4, independent_fraction=0.7, conflict_rate=0.0,
    )
    _resolved, capacity = resolve_capacity(frame, 1_000_000)
    profiler = cProfile.Profile()
    tracemalloc.start()
    profiler.enable()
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
    profiler.disable()
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    buffer = StringIO()
    stats = pstats.Stats(profiler, stream=buffer).sort_stats("cumulative")
    stats.print_stats(25)
    out = ROOT / "experiment_outputs" / "scalability_profile_20k_after.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "n": 20000,
        "seed": 11001,
        "plan": "shallow",
        "capacity_vb": 1000000,
        "graph_seconds": round(graph_seconds, 4),
        "fee_runtime": fee.get("runtime"),
        "fee_satoshis": fee.get("total_fee_satoshis"),
        "fee_tx_count": len(fee.get("txids") or []),
        "fee_validation": (fee.get("validation") or {}).get("status"),
        "ml_runtime": ml.get("runtime"),
        "ml_fee_satoshis": ml.get("total_fee_satoshis"),
        "ml_tx_count": len(ml.get("txids") or []),
        "ml_validation": (ml.get("validation") or {}).get("status"),
        "peak_traced_bytes": peak,
        "source": "synthetic",
    }
    out.write_text(buffer.getvalue() + "\n" + json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
