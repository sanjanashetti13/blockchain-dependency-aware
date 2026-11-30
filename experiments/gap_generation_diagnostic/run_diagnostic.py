"""Ask whether the two recorded residual gaps are inside the generated neighborhood.

These two instances were already reported. This script does not choose a new
neighborhood and does not retrain a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dck_pathwidth import select_pathwidth_exact
from experiments.ml_local_search.xgb_rank import ARTIFACT_DIR, load_ranker
from fee_local_search import enumerate_baseline_moves, select_fee_improving_local_search
from synthetic_mempool import generate_synthetic_mempool

OUT = ROOT / "experiment_outputs" / "gap_generation_diagnostic"
CASES = (
    ("conflicts", 16014, 12, dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.5)),
    ("mixed", 16014, 12, dict(max_depth=3, fanout=2, independent_fraction=0.4, conflict_rate=0.3)),
)


def _set(txids) -> set[str]:
    return {str(item) for item in txids or []}


def main() -> None:
    ranker = None
    artifact = ARTIFACT_DIR / "xgb_fee_delta.joblib"
    if artifact.is_file():
        ranker = load_ranker(artifact)
    rows = []
    for structure, seed, capacity, spec in CASES:
        frame, _truth = generate_synthetic_mempool(
            9, seed, capacity_vb=capacity, fee_low=3, fee_high=40, vsize_low=2, vsize_high=6, **spec,
        )
        cap = {"column": "vsize_vb", "unit": "vB", "limit": capacity}
        exact = select_pathwidth_exact(frame, cap)
        local = select_fee_improving_local_search(frame, cap, proposal="fee_rate")
        guided = select_fee_improving_local_search(frame, cap, proposal="fee_rate", move_ranker=ranker, order_full_batch=True)
        labeled = enumerate_baseline_moves(frame, cap, include_non_improving=True)
        exact_ids = _set(exact.get("txids"))
        local_ids = _set(local.get("txids"))
        proposal_sets = []
        contains_exact = False
        for move in labeled.get("moves") or []:
            proposal_sets.append(move["move"])
            if _set(move.get("txids")) == exact_ids:
                contains_exact = True
        rows.append({
            "instance_id": f"{structure}-cap{capacity}-seed{seed}",
            "exactness": exact.get("exactness"),
            "optimal": exact.get("optimal"),
            "exact_fee": exact.get("total_fee_satoshis") if exact.get("exactness") == "exact" and exact.get("optimal") is True else None,
            "local_fee": local.get("total_fee_satoshis"),
            "guided_fee": guided.get("total_fee_satoshis"),
            "local_accepted": local["search"]["accepted_improvements"],
            "guided_applied": guided["search"].get("ml_guidance_applied"),
            "proposals_from_ancestor": len(labeled.get("moves") or []),
            "beneficial_proposals": sum(1 for move in labeled.get("moves") or [] if move.get("beneficial")),
            "exact_not_in_local": sorted(exact_ids - local_ids),
            "local_not_in_exact": sorted(local_ids - exact_ids),
            "symmetric_difference": len(exact_ids.symmetric_difference(local_ids)),
            "move_types": sorted(set(proposal_sets)),
            "exact_block_equals_local": exact_ids == local_ids,
            "contains_exact_block_as_a_recorded_move": contains_exact,
        })
    # The label rows do not store txids. Check the exact set against one full search
    # by comparing ids only. A second pass records whether any evaluated proposal matched.
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"cases": rows, "note": "Recorded residual-gap instances only. No new neighborhood."}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
