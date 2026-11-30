"""Demo catalog for the datasets on disk and the recorded fee comparison.

This reads manifests and saved experiment files. It does not build a block
and it does not recompute the paper's 11.34% figure.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent


def _read(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {"records": loaded}


def build_demo_catalog(root: Path = ROOT) -> dict[str, Any]:
    sipa = _read(root / "datasets" / "real_sipa_20260215" / "manifest.json") or {}
    lifecycle = _read(root / "datasets" / "bitcoin_mempool_lifecycle_columns.json") or {}
    mempoolscape = _read(root / "datasets" / "dataset2_mempoolscape_columns.json") or {}
    labels = _read(root / "datasets" / "exact_dck_labels" / "manifest.json") or {}
    seed = _read(root / "datasets" / "seed_mempool_1m.meta.json") or {}
    pilot = _read(root / "experiment_outputs" / "real_mempool_pilot" / "summary.json") or {}
    clusters = _read(root / "experiment_outputs" / "real_cluster_ml" / "summary.json") or {}
    accepted = labels.get("accepted") if isinstance(labels.get("accepted"), list) else labels.get("records")
    label_count = len(accepted) if isinstance(accepted, list) else None
    feb15 = [
        row for row in pilot.get("rows") or []
        if isinstance(row, dict) and str(row.get("snapshot_time_utc", "")).startswith("2026-02-15")
    ]
    by_strategy = {str(row.get("strategy")): row for row in feb15}
    ancestor = by_strategy.get("ancestor_fee_rate") or {}
    current_ai = by_strategy.get("current_ai") or {}
    ancestor_fee = ancestor.get("valid_fee_satoshis")
    ai_fee = current_ai.get("valid_fee_satoshis")
    increase = None
    if isinstance(ancestor_fee, (int, float)) and isinstance(ai_fee, (int, float)):
        increase = int(ancestor_fee) - int(ai_fee)
    xgb = (clusters.get("versus_ancestor") or {}).get("xgboost") or {}
    forest = (clusters.get("versus_ancestor") or {}).get("random_forest") or {}
    return {
        "aim": "Build one valid block from a mempool snapshot, with parents included, conflicts excluded, and the size cap respected.",
        "objective": "Maximize validated fee. That is the base paper's dependency-conflict objective. Machine learning orders candidate changes and does not accept a block by itself.",
        "paper_reference": "Meybodi et al. report 11.34% above mined blocks. These files do not contain those mined blocks, so that percentage is not a result on this page.",
        "datasets": [
            {
                "id": "sipa_20260215",
                "name": "Sipa mempool snapshot, 2026-02-15",
                "rows": sipa.get("rows"),
                "dependency_graph": True,
                "used_for_block": True,
                "role": "Block construction. Fee, virtual size, and parent links for one mempool instant.",
                "detail": f"{sipa.get('parent_edges', 'Unavailable')} parent edges. Snapshot {sipa.get('snapshot_time_utc', 'Unavailable')}.",
            },
            {
                "id": "lifecycle",
                "name": "Dataset 1, Hugging Face mempool lifecycle",
                "rows": lifecycle.get("rows"),
                "dependency_graph": False,
                "used_for_block": False,
                "role": "Fee, virtual size, and ancestor summaries for machine-learning features.",
                "detail": "Transaction ids are present. Parent-transaction lists are not.",
            },
            {
                "id": "mempoolscape",
                "name": "Dataset 2, MempoolScape",
                "rows": mempoolscape.get("rows"),
                "dependency_graph": False,
                "used_for_block": False,
                "role": "Fee, size, descendant package, and confirmation latency from December 2020 through February 2021.",
                "detail": "No transaction id and no parent list. Input and output columns are counts.",
            },
            {
                "id": "exact_labels",
                "name": "Exact dependency-conflict labels",
                "rows": label_count,
                "dependency_graph": True,
                "used_for_block": False,
                "role": "Small synthetic instances with an exact fee, used as a solver reference.",
                "detail": "These rows are synthetic. They are not the Sipa snapshot.",
            },
            {
                "id": "seed_mempool",
                "name": "Seed mempool table",
                "rows": seed.get("n"),
                "dependency_graph": False,
                "used_for_block": False,
                "role": "A large generated table kept with the project datasets. It is not the real block instance.",
                "detail": "Row count comes from the sidecar meta file.",
            },
        ],
        "comparison": [
            {
                "method": "This project: ancestor fee-rate",
                "kind": "project",
                "valid_fee_satoshis": ancestor_fee,
                "tx_count": ancestor.get("tx_count"),
                "total_size_vb": ancestor.get("total_size_vb"),
                "validation_status": ancestor.get("validation_status"),
                "note": "Dependency-closed block on the 15,420-transaction Sipa snapshot at the 1,000,000 vB cap.",
            },
            {
                "method": "Delay-trained dashboard model",
                "kind": "earlier_ml",
                "valid_fee_satoshis": ai_fee,
                "tx_count": current_ai.get("tx_count"),
                "total_size_vb": current_ai.get("total_size_vb"),
                "validation_status": current_ai.get("validation_status"),
                "note": "The same snapshot and cap. The score mixes fee features with a delay ranker.",
            },
            {
                "method": "Base paper exact solver",
                "kind": "paper",
                "valid_fee_satoshis": None,
                "tx_count": None,
                "total_size_vb": None,
                "validation_status": "reference",
                "note": "On the three real clusters where the pathwidth solver finishes, its fee matches ancestor fee-rate. The 15,420-transaction pool is outside that solver. 11.34% is not computed.",
            },
        ],
        "optimization": {
            "project_method": "ancestor_fee_rate",
            "compared_with": "current_ai",
            "project_fee_satoshis": ancestor_fee,
            "earlier_ml_fee_satoshis": ai_fee,
            "validated_fee_increase_satoshis": increase,
            "statement": "On this snapshot the dependency fee-rate block collects more validated fee than the delay-trained model. It does not claim the paper's 11.34%.",
        },
        "ml": {
            "models": ["XGBoost", "Random forest"],
            "role": "Both models order dependency-closed candidate changes. A change is kept only when prototype validation passes and the validated fee is higher.",
            "eligible_clusters": clusters.get("eligible_clusters"),
            "clusters_with_moves": clusters.get("clusters_with_candidate_moves"),
            "xgboost_tied": xgb.get("tied"),
            "xgboost_improved": xgb.get("improved"),
            "random_forest_tied": forest.get("tied"),
            "random_forest_improved": forest.get("improved"),
            "enabled_by_default": False,
        },
    }
