"""Compare Miner, ancestor fee-rate, AI, exact DCK, and hybrid repair.

Writes experiment_outputs/hybrid_dck_comparison/. Does not touch the 90-cell
scalability benchmark or the historical dashboard audit.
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

import pandas as pd

from block_builder import _score_pool_for_ai, build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from config import HYBRID_SCORE_COL, PROJECT_ROOT
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from dck_pathwidth import select_pathwidth_exact
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = PROJECT_ROOT / "experiment_outputs" / "hybrid_dck_comparison"


def _tx(txid: str, fee: int, vsize: float, refs: list[dict]) -> dict:
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / vsize,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid: str, vout: int = 0) -> dict:
    return {"kind": "parent", "txid": txid, "vout": vout}


def _capacity(limit: int) -> dict:
    return {"column": "vsize_vb", "unit": "vB", "limit": int(limit), "note": "Prototype vbyte capacity, not Bitcoin consensus weight."}


def _hand_cases() -> list[dict]:
    return [
        {
            "name": "greedy-gap-parent-child",
            "capacity_vb": 100,
            "frame": pd.DataFrame([
                _tx("parent", 10, 50, [{"kind": "coinbase"}]),
                _tx("child", 100, 50, [_parent("parent")]),
                _tx("alone", 60, 50, [{"kind": "coinbase"}]),
            ]),
        },
        {
            "name": "shared-outpoint-conflict",
            "capacity_vb": 80,
            "frame": pd.DataFrame([
                _tx("source", 5, 10, [{"kind": "coinbase"}]),
                _tx("left", 90, 20, [_parent("source", 0)]),
                _tx("right", 40, 20, [_parent("source", 0)]),
            ]),
        },
        {
            "name": "shared-ancestor",
            "capacity_vb": 90,
            "frame": pd.DataFrame([
                _tx("parent", 10, 20, [{"kind": "coinbase"}]),
                _tx("left", 30, 30, [_parent("parent", 0)]),
                _tx("right", 25, 30, [_parent("parent", 1)]),
            ]),
        },
        {
            "name": "non-integer-size",
            "capacity_vb": 20,
            "frame": pd.DataFrame([
                _tx("wide", 10, 10.5, [{"kind": "coinbase"}]),
            ]),
        },
    ]


def _synthetic_cases() -> list[dict]:
    cases = []
    for name, n, seed, capacity, structure in (
        ("synthetic-path-8", 8, 12001, 300, {"max_depth": 8, "fanout": 1, "independent_fraction": 0.0, "conflict_rate": 0.0}),
        ("synthetic-mixed-24", 24, 12002, 1_200, {"max_depth": 3, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.15}),
        ("synthetic-conflicts-40", 40, 12003, 2_000, {"max_depth": 3, "fanout": 3, "independent_fraction": 0.35, "conflict_rate": 0.4}),
    ):
        frame, truth = generate_synthetic_mempool(
            n,
            seed,
            capacity_vb=capacity,
            fee_low=20,
            fee_high=400,
            vsize_low=20,
            vsize_high=40,
            **structure,
        )
        cases.append({"name": name, "capacity_vb": capacity, "frame": frame, "seed": seed, "structure": structure, "truth_edges": len(truth["edges"])})
    return cases


def _call(function):
    tracemalloc.start()
    started = perf_counter()
    try:
        value = function()
    finally:
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return value, perf_counter() - started, int(peak)


def _from_frame(frame: pd.DataFrame, txids: list[str], capacity: dict) -> dict:
    graph = build_dependency_graph(frame)
    validation = validate_candidate(frame, txids, capacity, graph)
    return {
        "txids": txids,
        "tx_count": len(txids),
        "total_fee_satoshis": validation.get("total_fee_satoshis"),
        "total_fee_reliable": bool(validation.get("total_fee_reliable")),
        "total_size": validation.get("total_size"),
        "validation": validation,
        "optimal": False,
        "status": "success" if validation.get("status") in {"pass", "empty"} else "invalid_selection",
    }


def _public(name: str, raw: dict, elapsed: float, peak: int, capacity: dict) -> dict:
    limit = float(capacity["limit"])
    size = raw.get("total_size")
    fee = raw.get("total_fee_satoshis") if raw.get("total_fee_reliable") else None
    validation = raw.get("validation") or {}
    runtime = raw.get("runtime") or {}
    optimal = bool(raw.get("optimal")) and raw.get("status") == "success"
    return {
        "strategy": name,
        "status": raw.get("status"),
        "optimal": optimal,
        "tx_count": None if raw.get("status") not in {"success", "invalid_selection"} else raw.get("tx_count", len(raw.get("txids") or [])),
        "total_fee_satoshis": fee if raw.get("status") in {"success", "invalid_selection"} else None,
        "total_size": size if raw.get("status") in {"success", "invalid_selection"} else None,
        "capacity_utilization": None if size is None or raw.get("status") not in {"success", "invalid_selection"} else size / limit,
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "within_capacity": validation.get("within_capacity"),
        "selection_seconds": elapsed if runtime.get("selection_seconds") is None else runtime.get("selection_seconds"),
        "end_to_end_seconds": elapsed,
        "peak_memory_bytes": runtime.get("peak_memory_bytes") if runtime.get("peak_memory_bytes") is not None else peak,
        "measured_peak_memory_bytes": peak,
        "decomposition_width": ((raw.get("decomposition") or {}) if isinstance(raw.get("decomposition"), dict) else {}).get("width"),
        "timing_scope": runtime.get("timing_scope") or "Outer call, including graph construction inside the selector.",
        "error": raw.get("error") or raw.get("reason"),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    rows = []
    for case in _hand_cases() + _synthetic_cases():
        frame = case["frame"]
        capacity = _capacity(case["capacity_vb"])
        graph = build_dependency_graph(frame)

        def miner():
            block = build_miner_block(frame, size_col="vsize_vb", block_size_limit=case["capacity_vb"])
            txids = [str(txid) for txid in block["txid"].tolist()] if "txid" in block.columns else []
            packed = _from_frame(frame, txids, capacity)
            packed["runtime"] = {"selection_seconds": None, "timing_scope": "Miner call. Selection time equals end-to-end time for this strategy."}
            return packed

        def fee():
            return select_dependency_fee_rate(frame, capacity, graph=graph)

        def ai():
            return build_dependency_aware_ai_block(frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph)

        def hybrid():
            scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
            scores = {}
            for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if txid and number == number:
                    scores[txid] = number
            return select_hybrid_repair(frame, capacity, scores, model=model, graph=graph)

        def exact():
            return select_pathwidth_exact(frame, capacity, graph=graph, time_limit_seconds=5.0)

        record = {"case": case["name"], "transactions": int(len(frame)), "capacity_vb": case["capacity_vb"], "strategies": {}}
        for name, function in (("miner", miner), ("ancestor_fee_rate", fee), ("ai", ai), ("hybrid_repair", hybrid), ("pathwidth_exact", exact)):
            try:
                value, elapsed, peak = _call(function)
            except Exception as exc:
                value, elapsed, peak = {"status": "failed", "optimal": False, "error": str(exc), "txids": []}, 0.0, 0
            record["strategies"][name] = _public(name, value, elapsed, peak, capacity)
        exact_row = record["strategies"]["pathwidth_exact"]
        confirmed = exact_row["optimal"] and exact_row["total_fee_satoshis"] is not None
        if confirmed:
            optimum = float(exact_row["total_fee_satoshis"])
        else:
            record["exact_gap_omitted"] = "No confirmed optimum, so fee gaps are omitted."
        for row in record["strategies"].values():
            valid = row["validation_status"] in {"pass", "empty"}
            if confirmed and valid and row["total_fee_satoshis"] is not None:
                row["fee_gap_to_exact_satoshis"] = optimum - float(row["total_fee_satoshis"])
            else:
                row["fee_gap_to_exact_satoshis"] = None
        rows.append(record)
        print(case["name"], {name: item["status"] for name, item in record["strategies"].items()})

    summary = {
        "experiment": "hybrid_dck_comparison",
        "generated_by": "scripts/hybrid_dck_comparison.py",
        "capacity_unit": "vB",
        "capacity_note": "Prototype virtual-byte limit. Not Bitcoin's 4,000,000 weight-unit consensus limit.",
        "model_version": model.get("active_version"),
        "score_column": HYBRID_SCORE_COL,
        "timing": {
            "selection_seconds": "Selector-reported selection time when the builder provides it. For Miner this equals the outer call.",
            "end_to_end_seconds": "Wall time of the measured call, including graph construction when that call builds the graph.",
            "peak_memory_bytes": "tracemalloc peak of that one call. Not resident set size and not comparable with the combined scalability-benchmark peak.",
        },
        "exact_solver": "Existing pathwidth MaxDCK dynamic program. Treedepth and treewidth are not implemented. Unsupported and timed-out runs are not optima.",
        "hybrid": "Existing AI ancestor-package selector plus bounded local repair. A repair is kept only when total fees increase and validation passes.",
        "preserved_outputs": [
            "experiment_outputs/scalability_primary/",
            "experiment_outputs/full_dataset_dashboard_audit/",
        ],
        "limitations": [
            "Graphs larger than the pathwidth layout limit, non-path graphs above 9 vertices, non-integer sizes, and the full historical pool are unsupported.",
            "Hybrid repair is not claimed to beat the baselines; the rows are the measured outcome of this run.",
            "Validation is the prototype candidate check, not Bitcoin consensus.",
        ],
        "cases": rows,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUTPUT / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for record in rows:
            for strategy, item in record["strategies"].items():
                handle.write(json.dumps({"case": record["case"], **item}) + "\n")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
