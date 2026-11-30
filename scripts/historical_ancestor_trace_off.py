"""Time ancestor fee-rate on the historical log with tracing off. One pool, one selector."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset_import import load_snapshot_frame
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate

OUT = ROOT / "experiment_outputs" / "greedy_exact_speedup" / "historical_ancestor_trace_off.json"


def main() -> None:
    frame, summary = load_snapshot_frame()
    graph = build_dependency_graph(frame)
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000}
    result = select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=False)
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
        "selection_seconds": runtime.get("selection_seconds"),
        "graph_seconds": runtime.get("graph_seconds"),
        "total_seconds": runtime.get("total_seconds"),
        "init_seconds": detail.get("init_seconds"),
        "loop_seconds": detail.get("loop_seconds"),
        "trace_memory": runtime.get("trace_memory"),
        "candidates": detail.get("candidates"),
        "commits": detail.get("commits"),
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
