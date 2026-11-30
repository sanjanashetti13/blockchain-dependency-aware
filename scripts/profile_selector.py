"""Timing for the cached ancestor-rate selector. Run from the repository root."""

import time

import pandas as pd

from dependency_selector import select_dependency_fee_rate


def frame(count: int) -> pd.DataFrame:
    rows = []
    for index in range(count):
        rows.append(
            {
                "txid": f"t{index}",
                "fee": 100 + (index % 50),
                "fee_rate": 1.0,
                "size": 150,
                "vsize": 150,
                "vsize_vb": 150,
                "vsize_reliable": True,
                "weight": 600,
                "weight_from_api": True,
                "found_at": "2026-01-01T00:00:00+00:00",
                "input_refs": [{"kind": "parent", "txid": f"out{index}", "vout": 0, "confirmed": True}],
            }
        )
    return pd.DataFrame(rows)


def chain(count: int) -> pd.DataFrame:
    rows = []
    for index in range(count):
        refs = [{"kind": "coinbase"}] if index == 0 else [
            {"kind": "parent", "txid": f"c{index - 1}", "vout": 0, "confirmed": False}
        ]
        rows.append(
            {
                "txid": f"c{index}",
                "fee": 100,
                "fee_rate": 1.0,
                "size": 150,
                "vsize": 150,
                "vsize_vb": 150,
                "vsize_reliable": True,
                "weight": 600,
                "weight_from_api": True,
                "found_at": "2026-01-01T00:00:00+00:00",
                "input_refs": refs,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000}
    for count in (2000, 8000):
        started = time.perf_counter()
        result = select_dependency_fee_rate(frame(count), capacity)
        elapsed = time.perf_counter() - started
        runtime = result["runtime"]
        print(
            f"independent n={count} status={result['status']} selected={len(result['txids'])} "
            f"total={elapsed:.3f}s select={runtime['selection_seconds']:.3f}s "
            f"graph={runtime['graph_seconds']:.3f}s memory={runtime['peak_memory_bytes']}",
            flush=True,
        )
    for count in (500, 2000):
        started = time.perf_counter()
        result = select_dependency_fee_rate(chain(count), capacity)
        elapsed = time.perf_counter() - started
        runtime = result["runtime"]
        print(
            f"chain n={count} status={result['status']} selected={len(result['txids'])} "
            f"total={elapsed:.3f}s select={runtime['selection_seconds']:.3f}s "
            f"graph={runtime['graph_seconds']:.3f}s memory={runtime['peak_memory_bytes']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
