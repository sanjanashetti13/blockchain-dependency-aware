"""Same-snapshot ablation: deterministic local search vs XGBoost-ordered search.

Both arms share the same eligible universe, capacity, generation budget, and
prototype validator. XGBoost only reorders proposals; it does not invent moves.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_contract import dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import best_validated_fee, select_dependency_fee_rate, select_individual_fee_rate_closed
from experiments.ml_local_search.xgb_rank import load_ranker
from fee_local_search import select_fee_improving_local_search
from project_datasets import load_buildable_frame

OUT = ROOT / "experiment_outputs" / "xgb_search_ablation"
DATASET = "sipa_20260215"
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000}
BUDGET = dict(
    proposal="fee_rate",
    max_accepted=8,
    max_candidates_per_round=24,
    max_evaluated=48,
    runtime_budget_seconds=4.0,
    pair_removal=True,
    beam_width=8,
)


def _arm(label: str, result: dict) -> dict:
    search = result.get("search") or {}
    validation = result.get("validation") or {}
    return {
        "label": label,
        "validated_fee_satoshis": result.get("total_fee_satoshis"),
        "transaction_count": len(result.get("txids") or []),
        "virtual_size": result.get("total_size"),
        "validation_status": validation.get("status"),
        "consensus_validation": validation.get("consensus_validation"),
        "bitcoin_consensus_validation": validation.get("bitcoin_consensus_validation"),
        "proposals_attempted": search.get("proposals_attempted"),
        "candidates_generated": search.get("candidates_generated"),
        "unique_candidates_evaluated": search.get("unique_candidates_evaluated"),
        "candidates_evaluated": search.get("candidates_evaluated"),
        "accepted_moves": search.get("accepted_improvements"),
        "stop_reason": search.get("stop_reason"),
        "ml_guidance_applied": search.get("ml_guidance_applied"),
        "guidance_error": search.get("guidance_error"),
        "guidance_seconds": search.get("guidance_seconds"),
        "generation_seconds": search.get("generation_seconds"),
        "search_seconds": search.get("search_seconds"),
        "builder_version": result.get("builder_version"),
    }


def main() -> None:
    started = perf_counter()
    frame = load_buildable_frame(ROOT, DATASET)
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    complete = {txid for txid, kind in (coverage.get("input_status_by_txid") or {}).items() if kind == "complete"}
    work = frame.copy()
    work["_txid"] = work["txid"].astype(str)
    shared = work[work["_txid"].isin(complete)].drop(columns=["_txid"]).reset_index(drop=True)
    strict = select_individual_fee_rate_closed(shared, CAPACITY, graph=graph)
    ancestor = select_dependency_fee_rate(shared, CAPACITY, graph=graph, trace_memory=False)
    incumbent = best_validated_fee([ancestor, strict])
    budget = dict(BUDGET, baseline_result=ancestor, incumbent=incumbent)

    deterministic = select_fee_improving_local_search(shared, CAPACITY, graph=graph, move_ranker=None, **budget)
    model_path = ROOT / "experiments" / "ml_local_search" / "artifacts" / "xgb_fee_delta.joblib"
    load_error = None
    guided = None
    try:
        ranker = load_ranker(model_path)
        guided = select_fee_improving_local_search(
            shared, CAPACITY, graph=graph, move_ranker=ranker, order_full_batch=True, **budget,
        )
    except Exception as exc:  # noqa: BLE001 - report exact load/inference failure
        load_error = f"{type(exc).__name__}: {exc}"

    published = best_validated_fee([incumbent, deterministic] + ([guided] if guided is not None else []))
    report = {
        "experiment_id": "deterministic_vs_xgboost_local_search",
        "dataset_id": DATASET,
        "snapshot_rows": int(len(frame)),
        "eligible_rows": int(len(shared)),
        "capacity": CAPACITY,
        "search_budget": BUDGET,
        "model_artifact": str(model_path.relative_to(ROOT)),
        "model_load_error": load_error,
        "dependency_coverage": {
            "complete": coverage.get("transactions_with_complete_inputs"),
            "partial": coverage.get("transactions_with_partial_inputs"),
            "unavailable": coverage.get("transactions_with_unavailable_inputs"),
            "known_dependency_edges": coverage.get("known_parent_child_edges"),
            "unresolved_references": coverage.get("unresolved_references"),
            "limitation": coverage.get("limitation"),
        },
        "strict": {
            "validated_fee_satoshis": strict.get("total_fee_satoshis"),
            "transaction_count": len(strict.get("txids") or []),
            "virtual_size": strict.get("total_size"),
            "validation_status": (strict.get("validation") or {}).get("status"),
        },
        "incumbent": {
            "builder": incumbent.get("builder"),
            "builder_version": incumbent.get("builder_version"),
            "validated_fee_satoshis": incumbent.get("total_fee_satoshis"),
            "transaction_count": len(incumbent.get("txids") or []),
        },
        "deterministic": _arm("ancestor + deterministic search", deterministic),
        "xgboost_guided": None if guided is None else _arm("ancestor + XGBoost-guided search", guided),
        "published": {
            "builder": published.get("builder"),
            "builder_version": published.get("builder_version"),
            "validated_fee_satoshis": published.get("total_fee_satoshis"),
            "transaction_count": len(published.get("txids") or []),
        },
        "same_selection": None if guided is None else set(deterministic.get("txids") or []) == set(guided.get("txids") or []),
        "fee_delta_xgboost_minus_deterministic": (
            None if guided is None or deterministic.get("total_fee_satoshis") is None or guided.get("total_fee_satoshis") is None
            else float(guided["total_fee_satoshis"]) - float(deterministic["total_fee_satoshis"])
        ),
        "claims": {
            "xgboost_improves_fee": False if guided is None else (
                float(guided.get("total_fee_satoshis") or 0) > float(deterministic.get("total_fee_satoshis") or 0) + 1e-9
            ),
            "xgboost_ranking_applied": False if guided is None else bool((guided.get("search") or {}).get("ml_guidance_applied")),
            "note": "Do not claim an ML fee gain unless fee_delta_xgboost_minus_deterministic is strictly positive.",
        },
        "elapsed_seconds": perf_counter() - started,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Deterministic vs XGBoost local-search ablation",
        "",
        f"Dataset: `{DATASET}` on one frozen eligible universe ({report['eligible_rows']} txs).",
        f"Capacity: {CAPACITY['limit']} {CAPACITY['unit']}.",
        f"Search budget: {BUDGET}.",
        "",
        "## Results",
        "",
        f"- Strict fee: {report['strict']['validated_fee_satoshis']}",
        f"- Incumbent ({report['incumbent']['builder_version']}): {report['incumbent']['validated_fee_satoshis']}",
        f"- Deterministic search: {report['deterministic']['validated_fee_satoshis']} "
        f"(evaluated={report['deterministic']['candidates_evaluated']}, accepted={report['deterministic']['accepted_moves']})",
    ]
    if report["xgboost_guided"] is None:
        lines.append(f"- XGBoost search: unavailable ({load_error})")
    else:
        xgb = report["xgboost_guided"]
        lines.append(
            f"- XGBoost-guided search: {xgb['validated_fee_satoshis']} "
            f"(evaluated={xgb['candidates_evaluated']}, accepted={xgb['accepted_moves']}, "
            f"ranking_applied={xgb['ml_guidance_applied']})"
        )
        lines.append(f"- Same selection: {report['same_selection']}")
        lines.append(f"- Fee delta (XGBoost − deterministic): {report['fee_delta_xgboost_minus_deterministic']}")
        lines.append(f"- Claim XGBoost fee gain: {report['claims']['xgboost_improves_fee']}")
    lines.extend([
        "",
        "## Limitations",
        "",
        "- Prototype validation only; Bitcoin consensus validation was not performed.",
        "- XGBoost only reorders generated proposals under the same budget.",
        "- A positive fee over Strict may come from the ancestor incumbent, not from search or ML.",
        "",
    ])
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT),
        "deterministic_fee": report["deterministic"]["validated_fee_satoshis"],
        "xgboost_fee": None if report["xgboost_guided"] is None else report["xgboost_guided"]["validated_fee_satoshis"],
        "same_selection": report["same_selection"],
        "xgboost_improves_fee": report["claims"]["xgboost_improves_fee"],
    }, indent=2))


if __name__ == "__main__":
    main()
