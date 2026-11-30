"""Capacity-binding paired comparison. Synthetic. Does not replace summary.json."""

from pathlib import Path

import numpy as np
import pandas as pd

from dependency_graph import build_dependency_graph
from experiment_store import ExperimentStore
from model_registry import describe_models, load_active_models
from research_eval import _record_existing, _record_selector
from block_builder import build_dependency_aware_ai_block
from dependency_selector import select_dependency_fee_rate


def frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n):
        fee = int(rng.integers(50, 2000))
        vsize = int(rng.integers(100, 250))
        rows.append({
            "txid": f"b{index:04d}",
            "fee": fee,
            "fee_rate": fee / vsize,
            "size": vsize,
            "vsize": vsize,
            "vsize_vb": float(vsize),
            "vsize_reliable": True,
            "weight": vsize * 4,
            "weight_from_api": True,
            "found_at": "2026-01-01T00:00:00+00:00",
            "input_refs": [{"kind": "coinbase"}],
        })
    return pd.DataFrame(rows)


def main() -> None:
    seed = 4242
    work = frame(150, seed)
    # 150 transactions of 100–250 vB cannot fit in 2,500 vB, so capacity binds.
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 2500, "note": "synthetic binding cap"}
    graph = build_dependency_graph(work)
    root = Path("experiment_outputs/research_runs")
    store = ExperimentStore(root)
    experiment_id = "synthetic-binding-150-cap2500"
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    fee = select_dependency_fee_rate(work, capacity, graph)
    def _ml():
        return build_dependency_aware_ai_block(
            work, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph,
        )
    fee_id = _record_selector(store, experiment_id, "binding", 150, "dependency_fee", capacity, lambda: fee)
    ml_id = _record_selector(store, experiment_id, "binding", 150, "dependency_ml", capacity, _ml)
    for label, result, run_id in (("fee", fee, fee_id), ("ml", None, ml_id)):
        print(label, "run", run_id)
    # Reload the ML result from the second call's print via a direct call for the console.
    ml = _ml()
    for label, result in (("fee", fee), ("ml", ml)):
        runtime = result.get("runtime") or {}
        validation = result.get("validation") or {}
        print(
            label,
            "status", result.get("status"),
            "tx", len(result.get("txids") or []),
            "fee", result.get("total_fee_satoshis"),
            "size", result.get("total_size"),
            "eligible", (result.get("eligibility") or {}).get("eligible_transactions"),
            "validation", validation.get("status"),
            "optimal", result.get("optimal"),
            "graph", runtime.get("graph_seconds"),
            "score", runtime.get("score_seconds"),
            "select", runtime.get("selection_seconds"),
            "fill_limit", capacity["limit"],
        )


if __name__ == "__main__":
    main()
