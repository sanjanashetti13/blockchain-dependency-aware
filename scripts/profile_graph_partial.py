"""Time graph construction on a partial-input snapshot. Synthetic, not live."""

import cProfile
import pstats
from io import StringIO

import pandas as pd

from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate


def frame(n: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append({
            "txid": f"tx{i:05d}",
            "fee": 100.0 + (i % 50),
            "size": 150.0,
            "vsize_vb": 150.0,
            "vsize_reliable": True,
            "fee_rate": 1.0,
            "input_refs": [
                {"kind": "parent", "txid": f"ext{i:05d}a", "vout": 0, "confirmed": False},
                {"kind": "parent", "txid": f"ext{i:05d}b", "vout": 1, "confirmed": False},
            ],
        })
    # A few complete coinbase-rooted rows so selection can succeed.
    for i in range(9):
        rows[i]["input_refs"] = [{"kind": "coinbase"}]
        rows[i]["fee"] = 500.0
    return pd.DataFrame(rows)


def main() -> None:
    work = frame(15000)
    capacity = {"limit": 1_000_000, "unit": "vB", "column": "vsize_vb"}
    profiler = cProfile.Profile()
    profiler.enable()
    graph = build_dependency_graph(work)
    profiler.disable()
    stream = StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(15)
    print(stream.getvalue())
    print("nodes", len(graph["nodes"]), "edges", len(graph["edges"]))
    result = select_dependency_fee_rate(work, capacity, graph=graph)
    runtime = result["runtime"]
    print(
        "select_with_graph",
        result["status"],
        "tx",
        len(result["txids"]),
        "graph",
        round(runtime["graph_seconds"], 3),
        "select",
        round(runtime["selection_seconds"], 3),
        "total",
        round(runtime["total_seconds"], 3),
    )
    cold = select_dependency_fee_rate(work, capacity)
    cold_runtime = cold["runtime"]
    print(
        "select_cold",
        "graph",
        round(cold_runtime["graph_seconds"], 3),
        "select",
        round(cold_runtime["selection_seconds"], 3),
        "total",
        round(cold_runtime["total_seconds"], 3),
    )


if __name__ == "__main__":
    main()
