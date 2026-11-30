"""Train the package-ranking proof of concept and write a separate results directory.

Does not load or replace the active confirmation-delay model, and does not call
the four production block builders.
"""

from __future__ import annotations

import sys
import tracemalloc
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xgb_package_rank import (  # noqa: E402
    FEATURE_NAMES,
    FEATURE_UNITS,
    LABEL_SEMANTICS,
    SEED,
    SOLVER_TIME_LIMIT_SECONDS,
    build_label_rows,
    evaluate_instances,
    fee_rate_order_accuracy,
    generate_specs,
    ndcg,
    pairwise_accuracy,
    predict_scores,
    save_booster,
    train_ranker,
    solve_instance,
    write_json,
)

OUT = ROOT / "experiment_outputs" / "xgb_package_rank_poc"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = generate_specs(SEED)
    started = perf_counter()
    tracemalloc.start()
    solved = [solve_instance(spec) for spec in specs]
    _current, solve_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    solve_seconds = round(perf_counter() - started, 6)
    rows = []
    for spec, item in zip(specs, solved):
        rows.extend(build_label_rows(spec, item))
    tracemalloc.start()
    train_started = perf_counter()
    booster, train_metrics = train_ranker(rows, seed=SEED)
    train_seconds = round(perf_counter() - train_started, 6)
    _current, train_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    model_path = OUT / "package_rank_poc.json"
    save_booster(booster, model_path)

    def metrics_for(split: str) -> dict:
        subset = [row for row in rows if row["split"] == split]
        scores = predict_scores(booster, subset)
        fee_scores = [float(row["package_fee_rate_sat_per_vb"]) for row in subset]
        return {
            "rows": len(subset),
            "contexts": len({row["context_id"] for row in subset}),
            "instances": len({row["instance_id"] for row in subset}),
            "graph_groups": len({row["graph_group"] for row in subset}),
            "xgboost_pairwise_accuracy": pairwise_accuracy(subset, scores),
            "fee_rate_pairwise_accuracy": pairwise_accuracy(subset, fee_scores),
            "xgboost_ndcg": ndcg(subset, scores),
            "fee_rate_ndcg": ndcg(subset, fee_scores),
            "grade_counts": dict(Counter(row["completion_grade"] for row in subset)),
        }

    ranking = {split: metrics_for(split) for split in ("train", "validation", "test")}
    downstream = evaluate_instances(specs, booster)
    from xgb_package_rank import frame_from_spec, select_with_package_scores, _score_one
    from dependency_selector import select_dependency_fee_rate

    gaps = []
    for spec, item in zip(specs, solved):
        if not item.get("used_for_labels"):
            continue
        frame = frame_from_spec(spec)
        capacity = {"column": "vsize_vb", "unit": "vB", "limit": int(spec["capacity_vb"])}
        baseline = select_dependency_fee_rate(frame, capacity)
        learned = select_with_package_scores(frame, capacity, lambda features, model=booster: _score_one(model, features))
        exact = item.get("enumeration_fee_satoshis")
        fee_rate_fee = baseline.get("total_fee_satoshis")
        learned_fee = learned.get("total_fee_satoshis")
        if fee_rate_fee == exact and learned_fee == exact:
            continue
        gaps.append({
            "instance_id": spec["instance_id"],
            "family": spec["family"],
            "split": spec["split"],
            "exact_fee_satoshis": exact,
            "fee_rate_fee_satoshis": fee_rate_fee,
            "learned_fee_satoshis": learned_fee,
            "learned_valid": (learned.get("validation") or {}).get("status") in {"pass", "empty"},
        })
    summary = {
        "seed": SEED,
        "solver_time_limit_seconds": SOLVER_TIME_LIMIT_SECONDS,
        "label_semantics": LABEL_SEMANTICS,
        "objective": "rank:pairwise",
        "eval_metric": "ndcg",
        "feature_names": FEATURE_NAMES,
        "feature_units": FEATURE_UNITS,
        "active_model_modified": False,
        "production_builders_modified": False,
        "instances": len(specs),
        "solver_exact": sum(1 for item in solved if item["used_for_labels"]),
        "solver_not_used_for_labels": sum(1 for item in solved if not item["used_for_labels"]),
        "split_instances": dict(Counter(spec["split"] for spec in specs)),
        "split_graph_groups": {
            split: len({spec["graph_group"] for spec in specs if spec["split"] == split})
            for split in ("train", "validation", "test")
        },
        "label_rows": len(rows),
        "solve_seconds": solve_seconds,
        "solve_peak_traced_bytes": solve_peak,
        "train_seconds": train_seconds,
        "train_peak_traced_bytes": train_peak,
        "train_metrics": train_metrics,
        "ranking": ranking,
        "downstream": downstream,
        "fee_rate_misses": gaps,
        "model_path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
    }
    write_json(OUT / "results.json", summary)
    write_json(OUT / "instances.json", {"instances": solved})
    write_json(OUT / "feature_schema.json", {"feature_names": FEATURE_NAMES, "units": FEATURE_UNITS, "label_semantics": LABEL_SEMANTICS})
    print("instances", summary["instances"], "exact", summary["solver_exact"], flush=True)
    print("rows", summary["label_rows"], "splits", summary["split_instances"], flush=True)
    print("test pairwise", ranking["test"]["xgboost_pairwise_accuracy"], "fee-rate", ranking["test"]["fee_rate_pairwise_accuracy"], flush=True)
    print("downstream", {key: downstream[key] for key in downstream if key != "instances"}, flush=True)
    print("wrote", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
