"""Re-execute the four builders and compare transaction ids to the saved dashboard run.

Does not write into experiment_outputs/research_runs or the historical full-pool summary.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "experiment_outputs" / "full_dataset_dashboard_audit"
SAVED = {
    "miner": OUT / "miner_txids.txt",
    "optimize": OUT / "optimize_txids.txt",
    "dependency_ml": OUT / "dependency_ml_txids.txt",
    "dependency_fee": OUT / "dependency_fee_txids.txt",
}


def _read(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _digest(txids: list[str]) -> str:
    return hashlib.sha256("\n".join(txids).encode("utf-8")).hexdigest()


def main() -> None:
    from block_builder import build_dependency_aware_ai_block, build_miner_block
    from comparison_cycle import resolve_capacity
    from dataset_import import load_snapshot_frame
    from dependency_graph import build_dependency_graph
    from dependency_selector import select_dependency_fee_rate, select_optimized_from_miner
    from model_registry import describe_models, load_active_models

    saved = {name: _read(path) for name, path in SAVED.items()}
    started = time.perf_counter()
    frame, _summary = load_snapshot_frame(limit=None)
    frame, capacity = resolve_capacity(frame, 1_000_000)
    print("frame", len(frame), round(time.perf_counter() - started, 3), flush=True)
    graph_started = time.perf_counter()
    graph = build_dependency_graph(frame)
    print("graph", round(time.perf_counter() - graph_started, 3), flush=True)

    timings = {}
    produced = {}

    step = time.perf_counter()
    miner = build_miner_block(frame, size_col="vsize_vb", block_size_limit=1_000_000)
    produced["miner"] = [str(value) for value in miner["txid"].tolist()]
    timings["miner"] = round(time.perf_counter() - step, 3)
    print("miner", timings["miner"], produced["miner"] == saved["miner"], flush=True)

    step = time.perf_counter()
    optimized = select_optimized_from_miner(frame, capacity, saved["miner"], graph=graph)
    produced["optimize"] = [str(value) for value in optimized.get("txids") or []]
    timings["optimize"] = round(time.perf_counter() - step, 3)
    print("optimize", timings["optimize"], optimized.get("status"), produced["optimize"] == saved["optimize"], flush=True)

    step = time.perf_counter()
    fee = select_dependency_fee_rate(frame, capacity, graph=graph)
    produced["dependency_fee"] = [str(value) for value in fee.get("txids") or []]
    timings["dependency_fee"] = round(time.perf_counter() - step, 3)
    print("fee", timings["dependency_fee"], fee.get("status"), produced["dependency_fee"] == saved["dependency_fee"], flush=True)

    _regressor, ranker, calibrator, features = load_active_models()
    step = time.perf_counter()
    ai = build_dependency_aware_ai_block(
        frame,
        ranker,
        features,
        capacity,
        calibrator=calibrator,
        model=describe_models(),
        graph=graph,
    )
    produced["dependency_ml"] = [str(value) for value in ai.get("txids") or []]
    timings["dependency_ml"] = round(time.perf_counter() - step, 3)
    print("ai", timings["dependency_ml"], ai.get("status"), produced["dependency_ml"] == saved["dependency_ml"], flush=True)

    report = {
        "compared_with": "experiment_outputs/full_dataset_dashboard_audit/*_txids.txt",
        "capacity_limit": capacity["limit"],
        "capacity_unit": capacity["unit"],
        "loaded_transactions": int(len(frame)),
        "timings_seconds": timings,
        "match": {name: produced[name] == saved[name] for name in saved},
        "rerun_counts": {name: len(txids) for name, txids in produced.items()},
        "rerun_sha256": {name: _digest(txids) for name, txids in produced.items()},
        "saved_sha256": {name: _digest(txids) for name, txids in saved.items()},
        "rerun_fee_satoshis": {
            "optimize": optimized.get("total_fee_satoshis"),
            "dependency_fee": fee.get("total_fee_satoshis"),
            "dependency_ml": ai.get("total_fee_satoshis"),
        },
        "rerun_status": {
            "optimize": optimized.get("status"),
            "dependency_fee": fee.get("status"),
            "dependency_ml": ai.get("status"),
        },
    }
    (OUT / "rerun.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", OUT / "rerun.json", flush=True)


if __name__ == "__main__":
    main()
