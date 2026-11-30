"""Re-time the cached hybrid on the baseline pools and compare fees.

Writes experiment_outputs/hybrid_performance_optimized/. Reads the baseline
summary and does not modify it.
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

from block_builder import _score_pool_for_ai
from config import HYBRID_SCORE_COL
from dependency_graph import build_dependency_graph
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

BASELINE = ROOT / "experiment_outputs" / "hybrid_performance_baseline" / "summary.json"
OUTPUT = ROOT / "experiment_outputs" / "hybrid_performance_optimized"
PLANS = {
    "independent": {"max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    "shallow": {"max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    "deep": {"max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    "fanout": {"max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    "conflicts": {"max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    "mixed": {"max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
}


def _pct(before: float, after: float, reduction: bool) -> float | None:
    if before == 0:
        return None
    if reduction:
        return (before - after) / before * 100.0
    return (after - before) / before * 100.0


def main() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    rows = []
    for case in baseline["cases"]:
        plan = PLANS[case["plan"]]
        frame, _truth = generate_synthetic_mempool(
            case["n"],
            case["seed"],
            capacity_vb=case["capacity_vb"],
            **plan,
        )
        graph = build_dependency_graph(frame)
        scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
        scores = {}
        for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if txid and number == number:
                scores[txid] = number
        capacity = {"column": "vsize_vb", "unit": "vB", "limit": case["capacity_vb"]}
        tracemalloc.start()
        started = perf_counter()
        result = select_hybrid_repair(
            frame,
            capacity,
            scores,
            model=model,
            graph=graph,
            engine="cached",
            adaptive=False,
        )
        elapsed = perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        before = case["strategies"]["hybrid_repair"]
        before_fee = before.get("total_fee_satoshis")
        after_fee = result.get("total_fee_satoshis") if result.get("total_fee_reliable") else None
        before_time = float(before["end_to_end_seconds"])
        before_tps = before.get("input_per_second") or (case["n"] / before_time if before_time else None)
        after_tps = case["n"] / elapsed if elapsed else None
        before_mem = before.get("peak_traced_bytes") or 0
        row = {
            "plan": case["plan"],
            "n": case["n"],
            "seed": case["seed"],
            "baseline_fee": before_fee,
            "optimized_fee": after_fee,
            "fee_change_pct": None if not before_fee or after_fee is None else _pct(float(before_fee), float(after_fee), False),
            "baseline_seconds": before_time,
            "optimized_seconds": elapsed,
            "runtime_reduction_pct": _pct(before_time, elapsed, True),
            "baseline_input_per_second": before_tps,
            "optimized_input_per_second": after_tps,
            "throughput_gain_pct": None if not before_tps or not after_tps else _pct(float(before_tps), float(after_tps), False),
            "baseline_peak_traced_bytes": before_mem,
            "optimized_peak_traced_bytes": int(peak),
            "memory_reduction_pct": _pct(float(before_mem), float(peak), True) if before_mem else None,
            "validation_status": (result.get("validation") or {}).get("status"),
            "tx_count": len(result.get("txids") or []),
            "total_size": result.get("total_size"),
            "repair": result.get("repair"),
            "same_fee": before_fee == after_fee or (
                before_fee is not None and after_fee is not None and abs(float(before_fee) - float(after_fee)) < 1e-6
            ),
        }
        rows.append(row)
        print(
            f"{case['plan']} n={case['n']} fee {before_fee} -> {after_fee} "
            f"time {before_time:.3f} -> {elapsed:.3f} same_fee {row['same_fee']}",
            flush=True,
        )
    matched = sum(1 for row in rows if row["same_fee"] and row["validation_status"] == "pass")
    summary = {
        "experiment": "hybrid_performance_optimized",
        "baseline": "experiment_outputs/hybrid_performance_baseline/summary.json",
        "engine": "cached",
        "adaptive": False,
        "limits": "Same defaults as the original repair: 25 iterations, 40 candidates, 12 drop packages, 20 seconds, patience 1.",
        "formulas": {
            "runtime_reduction_pct": "(baseline - optimized) / baseline * 100",
            "throughput_gain_pct": "(optimized - baseline) / baseline * 100",
            "memory_reduction_pct": "(baseline - optimized) / baseline * 100",
            "fee_change_pct": "(optimized - baseline) / baseline * 100",
        },
        "cases_compared": len(rows),
        "same_fee_and_valid": matched,
        "cases": rows,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"matched {matched} / {len(rows)}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
