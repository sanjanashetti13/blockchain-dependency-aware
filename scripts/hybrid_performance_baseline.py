"""Baseline timings for the current hybrid repair. Does not change selection.

Writes experiment_outputs/hybrid_performance_baseline/. Does not touch
scalability_primary or the historical dashboard audit.

Timing boundaries
- graph_seconds: build_dependency_graph only.
- score_seconds: _score_pool_for_ai only, including feature engineering.
- fee_selection_seconds / ai_selection_seconds: the selector runtime field
  selection_seconds. Graph construction is excluded because the graph is passed in.
- hybrid_seed_seconds: select_dependency_ml inside the hybrid call.
- hybrid_repair_seconds: the repair loop, including its validations.
- end_to_end_seconds: wall time of that strategy call after the graph exists.
  Hybrid end-to-end includes its seed selection and repair, not the shared graph
  or the separate score timer. input_per_second uses that end-to-end time.
- peak_traced_bytes: tracemalloc peak of that one call. Not RSS.
- rss_bytes: Windows process working set around the call when GetProcessMemoryInfo
  is available. It includes the whole process, so it is not a per-strategy peak.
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

import ctypes
from ctypes import wintypes

from block_builder import _score_pool_for_ai, build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from config import HYBRID_SCORE_COL
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "hybrid_performance_baseline"
CAPACITY = 1_000_000
SEED = 11001
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)
SIZES = (500, 2000)


class _Counters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _rss() -> int | None:
    try:
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return None
        return int(counters.WorkingSetSize)
    except Exception:
        return None


def _capacity() -> dict:
    return {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY}


def _call(function):
    rss_before = _rss()
    tracemalloc.start()
    started = perf_counter()
    try:
        value = function()
    finally:
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return value, perf_counter() - started, int(peak), rss_before, _rss()


def _public(name: str, raw: dict, elapsed: float, peak: int, rss_before, rss_after, n: int) -> dict:
    validation = raw.get("validation") or {}
    runtime = raw.get("runtime") or {}
    valid = validation.get("status") in {"pass", "empty"}
    fee = raw.get("total_fee_satoshis") if raw.get("total_fee_reliable") and valid else None
    if name == "miner":
        fee = raw.get("total_fee_satoshis") if raw.get("total_fee_reliable") else None
    size = raw.get("total_size") if raw.get("status") in {"success", "invalid_selection"} else None
    return {
        "strategy": name,
        "status": raw.get("status"),
        "optimal": bool(raw.get("optimal")) and raw.get("status") == "success",
        "tx_count": raw.get("tx_count", len(raw.get("txids") or [])) if raw.get("status") in {"success", "invalid_selection"} else None,
        "total_fee_satoshis": fee,
        "fee_reported_even_if_invalid": raw.get("total_fee_satoshis") if name == "miner" and not valid else None,
        "total_size": size,
        "capacity_utilization": None if size is None else float(size) / CAPACITY,
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "within_capacity": validation.get("within_capacity"),
        "selection_seconds": runtime.get("selection_seconds"),
        "seed_seconds": runtime.get("seed_seconds"),
        "repair_seconds": runtime.get("repair_seconds"),
        "validation_seconds": runtime.get("validation_seconds"),
        "end_to_end_seconds": elapsed,
        "input_per_second": None if elapsed <= 0 else n / elapsed,
        "peak_traced_bytes": peak,
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "repair": raw.get("repair"),
        "error": raw.get("error"),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    rows = []
    for size in SIZES:
        for plan in PLANS:
            print(f"baseline {plan['name']} n={size}", flush=True)
            frame, _truth = generate_synthetic_mempool(
                size,
                SEED,
                capacity_vb=CAPACITY,
                max_depth=plan["max_depth"],
                fanout=plan["fanout"],
                independent_fraction=plan["independent_fraction"],
                conflict_rate=plan["conflict_rate"],
            )
            graph_started = perf_counter()
            graph = build_dependency_graph(frame)
            graph_seconds = perf_counter() - graph_started
            score_started = perf_counter()
            scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
            score_seconds = perf_counter() - score_started
            scores = {}
            for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if txid and number == number:
                    scores[txid] = number
            capacity = _capacity()

            def miner():
                block = build_miner_block(frame, size_col="vsize_vb", block_size_limit=CAPACITY)
                txids = [str(item) for item in block["txid"].tolist()] if "txid" in block.columns else []
                validation = validate_candidate(frame, txids, capacity, graph)
                status = "success" if validation.get("status") in {"pass", "empty"} else "invalid_selection"
                return {
                    "status": status,
                    "optimal": False,
                    "txids": txids,
                    "tx_count": len(txids),
                    "total_fee_satoshis": validation.get("total_fee_satoshis"),
                    "total_fee_reliable": bool(validation.get("total_fee_reliable")),
                    "total_size": validation.get("total_size"),
                    "validation": validation,
                    "runtime": {},
                }

            def fee():
                return select_dependency_fee_rate(frame, capacity, graph=graph)

            def ai():
                return build_dependency_aware_ai_block(
                    frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph,
                )

            def hybrid():
                return select_hybrid_repair(frame, capacity, scores, model=model, graph=graph)

            record = {
                "plan": plan["name"],
                "n": size,
                "seed": SEED,
                "capacity_vb": CAPACITY,
                "graph_seconds": round(graph_seconds, 6),
                "score_seconds": round(score_seconds, 6),
                "engine": "original",
                "strategies": {},
            }
            for name, function in (("miner", miner), ("ancestor_fee_rate", fee), ("ai", ai), ("hybrid_repair", hybrid)):
                try:
                    value, elapsed, peak, rss_before, rss_after = _call(function)
                except Exception as exc:
                    value, elapsed, peak, rss_before, rss_after = (
                        {"status": "failed", "optimal": False, "error": str(exc), "txids": []},
                        0.0,
                        0,
                        None,
                        None,
                    )
                record["strategies"][name] = _public(name, value, elapsed, peak, rss_before, rss_after, size)
                print(
                    f"  {name} {record['strategies'][name]['status']} "
                    f"fee {record['strategies'][name]['total_fee_satoshis']} "
                    f"e2e {elapsed:.3f}s",
                    flush=True,
                )
            rows.append(record)
            (OUTPUT / "rows.jsonl").write_text(
                "".join(json.dumps({"plan": row["plan"], "n": row["n"], "seed": row["seed"], **item}) + "\n"
                        for row in rows for item in ({"strategy": key, **value} for key, value in row["strategies"].items())),
                encoding="utf-8",
            )
    summary = {
        "experiment": "hybrid_performance_baseline",
        "engine": "original",
        "model_version": model.get("active_version"),
        "sizes": list(SIZES),
        "seed": SEED,
        "plans": [plan["name"] for plan in PLANS],
        "capacity_vb": CAPACITY,
        "memory": "peak_traced_bytes is tracemalloc for one call. rss_after_bytes is process working set and is not comparable across strategies.",
        "throughput": "input_per_second is n divided by that strategy's end_to_end_seconds. It is local selection throughput, not Bitcoin network TPS.",
        "cases": rows,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
