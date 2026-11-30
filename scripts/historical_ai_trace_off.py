"""Time the current AI Block on the historical log with tracing off."""
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block
from dataset_import import load_snapshot_frame
from dependency_graph import build_dependency_graph
from model_registry import load_active_models

OUT = ROOT / "experiment_outputs" / "greedy_exact_speedup" / "historical_ai_trace_off.json"


def main() -> None:
    _regressor, ranker, calibrator, features = load_active_models()
    started = perf_counter()
    frame, summary = load_snapshot_frame()
    load_seconds = perf_counter() - started
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000}
    result = build_dependency_aware_ai_block(
        frame, ranker, features, capacity, calibrator=calibrator, graph=graph, trace_memory=False,
    )
    runtime = result.get("runtime") or {}
    detail = runtime.get("selection_detail") or {}
    validation = result.get("validation") or {}
    payload = {
        "rows": int(len(frame)),
        "entry_time_min": summary.get("entry_time_min"),
        "entry_time_max": summary.get("entry_time_max"),
        "valid_fee_satoshis": result.get("total_fee_satoshis"),
        "tx_count": len(result.get("txids") or []),
        "size": result.get("total_size"),
        "validation_status": validation.get("status"),
        "load_seconds": load_seconds,
        "graph_build_seconds": graph_seconds,
        "score_seconds": runtime.get("score_seconds"),
        "selection_seconds": runtime.get("selection_seconds"),
        "eligibility_seconds": runtime.get("eligibility_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "selector_total_seconds": runtime.get("total_seconds"),
        "init_seconds": detail.get("init_seconds"),
        "loop_seconds": detail.get("loop_seconds"),
        "trace_memory": runtime.get("trace_memory"),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
