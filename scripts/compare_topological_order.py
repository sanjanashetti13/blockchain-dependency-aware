"""Compare the previous Kahn order with the heap order on identical pools.

The heap pops the same transaction id as sorting the ready queue. This script
checks that the selected ids and fees match, and records runtime, input
transactions per second, traced memory, validation, and repair stop reason.
It does not write experiment_outputs/scalability_primary or the hybrid
scalability grid.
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

import dependency_selector
import hybrid_optimizer
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_order_optimization"
CAPACITY = 1_000_000
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)
CASES = tuple((20_000, seed) for seed in (11001, 11002, 11003)) + ((50_000, 11001),)


def _previous_topological(txids, graph):
    if len(txids) <= 1:
        return list(txids), None
    present = set(txids)
    incoming = {txid: 0 for txid in present}
    children = {txid: [] for txid in present}
    for edge in graph.get("edges") or []:
        parent = edge.get("parent_txid")
        child = edge.get("child_txid")
        if parent in present and child in present and parent != child:
            if child not in children[parent]:
                children[parent].append(child)
                incoming[child] += 1
    ready = sorted(txid for txid, count in incoming.items() if count == 0)
    ordered = []
    while ready:
        txid = ready.pop(0)
        ordered.append(txid)
        for child in sorted(children[txid]):
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
                ready.sort()
    if len(ordered) != len(present):
        return ordered, "The selected transactions contain a dependency cycle, so no valid order exists."
    return ordered, None


def _use(function) -> None:
    dependency_selector._topological = function
    hybrid_optimizer._topological = function


def _call(function):
    tracemalloc.start()
    started = perf_counter()
    try:
        value = function()
        error = None
    except Exception as exc:
        value = None
        error = str(exc)
    elapsed = perf_counter() - started
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return value, error, elapsed, int(peak)


def _pack(name, value, error, elapsed, peak, pool_size):
    if value is None:
        return {
            "strategy": name,
            "status": "failed",
            "error": error,
            "end_to_end_seconds": elapsed,
            "input_per_second": None if elapsed <= 0 else pool_size / elapsed,
            "peak_traced_bytes": peak,
            "validation_status": None,
            "total_fee_satoshis": None,
            "txids": [],
        }
    validation = value.get("validation") or {}
    repair = value.get("repair") if isinstance(value.get("repair"), dict) else {}
    valid = validation.get("status") in {"pass", "empty"}
    return {
        "strategy": name,
        "status": value.get("status"),
        "error": error or value.get("error"),
        "end_to_end_seconds": elapsed,
        "input_per_second": None if elapsed <= 0 else pool_size / elapsed,
        "peak_traced_bytes": peak,
        "validation_status": validation.get("status"),
        "total_fee_satoshis": value.get("total_fee_satoshis") if valid else None,
        "selection_seconds": (value.get("runtime") or {}).get("selection_seconds"),
        "repair_seconds": (value.get("runtime") or {}).get("repair_seconds"),
        "stopped_reason": repair.get("stopped_reason"),
        "optimal": False,
        "tx_count": len(value.get("txids") or []),
        "txids": [str(txid) for txid in value.get("txids") or []],
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sink = OUTPUT / "rows.jsonl"
    done = set()
    if sink.exists():
        for line in sink.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") in {"completed", "failed"}:
                done.add((row.get("plan"), row.get("n"), row.get("seed")))
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    from block_builder import _score_pool_for_ai
    from config import HYBRID_SCORE_COL

    heap_order = dependency_selector._topological
    for size, seed in CASES:
        for plan in PLANS:
            key = (plan["name"], size, seed)
            if key in done:
                continue
            print(f"cell {plan['name']} n={size} seed={seed}", flush=True)
            frame, _truth = generate_synthetic_mempool(
                size,
                seed,
                capacity_vb=CAPACITY,
                max_depth=plan["max_depth"],
                fanout=plan["fanout"],
                independent_fraction=plan["independent_fraction"],
                conflict_rate=plan["conflict_rate"],
            )
            graph = build_dependency_graph(frame)
            capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY}
            scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
            scores = {}
            for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if txid and number == number:
                    scores[txid] = number

            def fee():
                return select_dependency_fee_rate(frame, capacity, graph=graph)

            def hybrid():
                return select_hybrid_repair(
                    frame,
                    capacity,
                    scores,
                    model=model,
                    graph=graph,
                    engine="cached",
                    adaptive=True,
                )

            measured = {}
            for label, function in (("previous", _previous_topological), ("heap", heap_order)):
                _use(function)
                for strategy, builder in (("ancestor_fee_rate", fee), ("hybrid_repair", hybrid)):
                    value, error, elapsed, peak = _call(builder)
                    measured[f"{label}_{strategy}"] = _pack(strategy, value, error, elapsed, peak, size)
            previous_fee = measured["previous_ancestor_fee_rate"]
            heap_fee = measured["heap_ancestor_fee_rate"]
            previous_hybrid = measured["previous_hybrid_repair"]
            heap_hybrid = measured["heap_hybrid_repair"]
            row = {
                "plan": plan["name"],
                "n": size,
                "seed": seed,
                "capacity_vb": CAPACITY,
                "status": "completed",
                "fee_rate_same_txids": previous_fee["txids"] == heap_fee["txids"],
                "hybrid_same_txids": previous_hybrid["txids"] == heap_hybrid["txids"],
                "fee_rate_fee_difference": None
                if previous_fee["total_fee_satoshis"] is None or heap_fee["total_fee_satoshis"] is None
                else heap_fee["total_fee_satoshis"] - previous_fee["total_fee_satoshis"],
                "hybrid_fee_difference": None
                if previous_hybrid["total_fee_satoshis"] is None or heap_hybrid["total_fee_satoshis"] is None
                else heap_hybrid["total_fee_satoshis"] - previous_hybrid["total_fee_satoshis"],
                "previous_ancestor_fee_rate": {key: value for key, value in previous_fee.items() if key != "txids"},
                "heap_ancestor_fee_rate": {key: value for key, value in heap_fee.items() if key != "txids"},
                "previous_hybrid_repair": {key: value for key, value in previous_hybrid.items() if key != "txids"},
                "heap_hybrid_repair": {key: value for key, value in heap_hybrid.items() if key != "txids"},
            }
            with sink.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(
                f"  fee same={row['fee_rate_same_txids']} {previous_fee['end_to_end_seconds']:.2f}->{heap_fee['end_to_end_seconds']:.2f}"
                f" hybrid same={row['hybrid_same_txids']} {previous_hybrid['end_to_end_seconds']:.2f}->{heap_hybrid['end_to_end_seconds']:.2f}"
                f" fee_diff={row['hybrid_fee_difference']}",
                flush=True,
            )
    _use(heap_order)
    print(f"wrote {sink}")


if __name__ == "__main__":
    main()
