"""Train a move ranker and compare it with fee-rate proposal order.

The ranker never accepts a move. Acceptance stays inside fee_local_search.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dck_pathwidth import select_pathwidth_exact
from fee_local_search import MOVE_FEATURE_COLUMNS, enumerate_baseline_moves, select_fee_improving_local_search
from strategy_comparison import _fingerprint
from synthetic_mempool import generate_synthetic_mempool

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
OUTPUT_PATH = ROOT / "experiment_outputs" / "ml_local_search" / "summary.json"
SEED = 11
TARGET = "validated_fee_delta"


def _hand(name: str, rows: list[dict[str, Any]], capacity: int) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    return {"instance_id": name, "frame": frame, "capacity": capacity, "fingerprint": _fingerprint(frame)}


def _row(txid: str, fee: int, size: int, refs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / size,
        "size": size,
        "vsize": size,
        "vsize_vb": float(size),
        "vsize_reliable": True,
        "weight": size * 4,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _coinbase() -> list[dict[str, Any]]:
    return [{"kind": "coinbase"}]


def _parent(txid: str) -> dict[str, Any]:
    return {"kind": "parent", "txid": txid, "vout": 0, "confirmed": False}


def _tagged(name: str, rows: list[dict[str, Any]], capacity: int, split: str) -> dict[str, Any]:
    item = _hand(name, rows, capacity)
    item["split"] = split
    return item


def _synthetic(seed: int, capacity: int, split: str) -> dict[str, Any]:
    frame, _truth = generate_synthetic_mempool(
        6, seed, capacity_vb=capacity, max_depth=3, fanout=2, independent_fraction=0.4,
        conflict_rate=0.3, fee_low=3, fee_high=40, vsize_low=2, vsize_high=8,
    )
    return {
        "instance_id": f"synthetic-{seed}-cap{capacity}",
        "frame": frame,
        "capacity": capacity,
        "fingerprint": _fingerprint(frame),
        "split": split,
    }


def training_instances() -> list[dict[str, Any]]:
    """Frozen pools. Every move from one instance stays in that instance's split."""
    instances = []
    for seed, capacity, split in (
        (92002, 16, "train"),
        (92044, 16, "train"),
        (92043, 24, "train"),
        (92336, 24, "train"),
        (92428, 16, "train"),
        (92553, 16, "train"),
        (92351, 16, "validation"),
        (92470, 20, "validation"),
        (92375, 24, "test"),
        (92481, 16, "test"),
        (92047, 20, "test"),
    ):
        instances.append(_synthetic(seed, capacity, split))
    for index, other_fee, split in ((0, 60, "train"), (1, 70, "train"), (2, 65, "validation"), (3, 90, "test")):
        rows = [
            _row(f"p{index}", 10, 50, _coinbase()),
            _row(f"c{index}", 100, 50, [_parent(f"p{index}")]),
            _row(f"o{index}", other_fee, 50, _coinbase()),
        ]
        instances.append(_tagged(f"swap-{index}", rows, 100, split))
    exact_frame, _truth = generate_synthetic_mempool(
        6, 71011, capacity_vb=12, max_depth=0, fanout=1, independent_fraction=1.0,
        conflict_rate=0.0, fee_low=3, fee_high=20, vsize_low=2, vsize_high=4,
    )
    instances.append({
        "instance_id": "exact-independent-71011",
        "frame": exact_frame,
        "capacity": 12,
        "fingerprint": _fingerprint(exact_frame),
        "split": "test",
    })
    return instances


def build_labels(instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
    splits = {item["instance_id"]: item["split"] for item in instances}
    rows = []
    for item in instances:
        labeled = enumerate_baseline_moves(item["frame"], {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]})
        for move_index, move in enumerate(labeled["moves"]):
            rows.append({
                "instance_id": item["instance_id"],
                "fingerprint": item["fingerprint"],
                "split": splits[item["instance_id"]],
                "move_index": move_index,
                "move": move["move"],
                "valid": move["valid"],
                "beneficial": move["beneficial"] if move["valid"] else False,
                TARGET: None if not move["valid"] else move["validated_fee_delta"],
                **move["features"],
            })
    return rows


def _matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(MOVE_FEATURE_COLUMNS)].astype(float)


def _pairwise(frame: pd.DataFrame, scores: np.ndarray) -> Optional[float]:
    correct = 0
    total = 0
    for _instance, group in frame.groupby("instance_id"):
        deltas = group[TARGET].to_numpy(dtype=float)
        local = scores[group.index.to_numpy()]
        for left in range(len(group)):
            for right in range(left + 1, len(group)):
                if deltas[left] == deltas[right]:
                    continue
                total += 1
                higher = left if deltas[left] > deltas[right] else right
                lower = right if higher == left else left
                if local[higher] > local[lower]:
                    correct += 1
    if total == 0:
        return None
    return float(correct / total)


def train_ranker(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frame = pd.DataFrame(rows)
    usable = frame[frame["valid"] == True].copy()  # noqa: E712
    train = usable[usable["split"] == "train"]
    validation = usable[usable["split"] == "validation"]
    beneficial = int(train["beneficial"].sum()) if len(train) else 0
    report: dict[str, Any] = {
        "rows": int(len(frame)),
        "valid_rows": int(len(usable)),
        "invalid_rows": int((frame["valid"] == False).sum()) if len(frame) else 0,  # noqa: E712
        "train_rows": int(len(train)),
        "train_beneficial": beneficial,
        "validation_rows": int(len(validation)),
        "trained": False,
    }
    if beneficial < 2 or len(train) < 4 or validation.empty:
        report["reason"] = "Not enough validated fee variation in the training split to fit a ranker."
        return report
    candidates = []
    chosen = None
    chosen_score = None
    for alpha in (0.1, 1.0, 10.0):
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=alpha, random_state=SEED)),
        ])
        pipeline.fit(_matrix(train), train[TARGET].to_numpy(dtype=float))
        predicted = pipeline.predict(_matrix(validation))
        score = _pairwise(validation.reset_index(drop=True), np.asarray(predicted, dtype=float))
        fee_rate_score = _pairwise(validation.reset_index(drop=True), validation["added_fee_rate"].to_numpy(dtype=float))
        candidates.append({"alpha": alpha, "validation_pairwise": score, "fee_rate_pairwise": fee_rate_score})
        if score is not None and (chosen_score is None or score > chosen_score):
            chosen_score = score
            chosen = pipeline
            report["chosen_alpha"] = alpha
    if chosen is None:
        report["reason"] = "Validation pairwise accuracy was undefined."
        report["candidates"] = candidates
        return report
    report["trained"] = True
    report["candidates"] = candidates
    report["pipeline"] = chosen
    report["feature_columns"] = list(MOVE_FEATURE_COLUMNS)
    return report


def save_ranker(trained: dict[str, Any], directory: Path) -> Optional[Path]:
    if not trained.get("trained"):
        return None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "move_ranker.joblib"
    joblib.dump({
        "pipeline": trained["pipeline"],
        "feature_columns": trained["feature_columns"],
        "target": TARGET,
        "seed": SEED,
        "alpha": trained["chosen_alpha"],
    }, path)
    return path


def load_move_ranker(path: Path):
    bundle = joblib.load(path)
    columns = list(bundle["feature_columns"])

    def rank(item: dict[str, Any]) -> float:
        features = item.get("features") or {}
        missing = [column for column in columns if column not in features]
        if missing:
            raise KeyError(",".join(missing))
        row = pd.DataFrame([{column: float(features[column]) for column in columns}])
        return float(bundle["pipeline"].predict(row)[0])

    rank.bundle = bundle  # type: ignore[attr-defined]
    return rank


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_instance(item: dict[str, Any], ranker, budget: float, *, max_evaluated: int = 10_000, include_exact: bool = True, order_full_batch: bool = False) -> dict[str, Any]:
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
    shared = dict(
        max_candidates_per_round=10_000,
        max_evaluated=max_evaluated,
        runtime_budget_seconds=budget,
        order_full_batch=order_full_batch,
    )
    baseline = select_fee_improving_local_search(item["frame"], capacity, proposal="fee_rate", **shared)
    guided = select_fee_improving_local_search(item["frame"], capacity, proposal="fee_rate", move_ranker=ranker, **shared)
    result = {
        "instance_id": item["instance_id"],
        "budget_seconds": budget,
        "fee_rate_fee": baseline.get("total_fee_satoshis"),
        "guided_fee": guided.get("total_fee_satoshis"),
        "ancestor_fee": baseline.get("baseline", {}).get("total_fee_satoshis"),
        "fee_rate_accepted": baseline["search"]["accepted_improvements"],
        "guided_accepted": guided["search"]["accepted_improvements"],
        "guided_applied": guided["search"].get("ml_guidance_applied"),
        "guidance_error": guided["search"].get("guidance_error"),
        "fee_rate_wall": baseline["runtime"]["total_seconds"],
        "guided_wall": guided["runtime"]["total_seconds"],
        "time_to_first_valid": baseline["runtime"]["baseline_seconds"],
        "guided_validation": (guided.get("validation") or {}).get("status"),
        "fee_rate_generated": baseline["search"]["candidates_generated"],
        "guided_generated": guided["search"]["candidates_generated"],
        "guided_evaluated": guided["search"]["candidates_evaluated"],
        "fee_rate_evaluated": baseline["search"]["candidates_evaluated"],
        "max_evaluated": max_evaluated,
    }
    if include_exact and len(item["frame"]) <= 8 and item["capacity"] <= 100:
        exact = select_pathwidth_exact(item["frame"], capacity)
        exact_fee = None
        if exact.get("optimal") is True and exact.get("exactness") == "exact" and (exact.get("validation") or {}).get("status") == "pass":
            exact_fee = exact.get("total_fee_satoshis")
        result["exactness"] = exact.get("exactness")
        result["exact_fee"] = exact_fee
        result["guided_gap"] = None if exact_fee is None or result["guided_fee"] is None else float(exact_fee) - float(result["guided_fee"])
    return result


def _sipa_measurements(ranker) -> list[dict[str, Any]]:
    from sipa_mempool import load_first_snapshot

    measured = []
    for path in sorted(ROOT.glob("data/sipa_mempool/*.dat.xz")):
        rows, report = load_first_snapshot(path)
        item = {
            "instance_id": path.name,
            "frame": pd.DataFrame(rows),
            "capacity": 1_000_000,
            "fingerprint": _fingerprint(pd.DataFrame(rows)),
        }
        for budget in (0.1, 1.0):
            row = evaluate_instance(item, ranker, budget, include_exact=False)
            row["fingerprint"] = item["fingerprint"]
            row["snapshot_time_utc"] = report.get("snapshot_time_utc")
            row["source_sha256"] = report.get("sha256")
            row["transactions"] = len(rows)
            row["exactness"] = "unsupported"
            row["exact_fee"] = None
            row["note"] = "Search budget starts after the ancestor block. A 100 ms total wall clock does not include that block on these snapshots."
            measured.append(row)
    return measured


def _median_run(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def median(name: str):
        values = [float(item[name]) for item in runs if item.get(name) is not None]
        if not values:
            return None
        values.sort()
        return values[len(values) // 2]

    chosen = dict(runs[0])
    for name in ("fee_rate_fee", "guided_fee", "ancestor_fee", "fee_rate_wall", "guided_wall", "time_to_first_valid"):
        chosen[name] = median(name)
    chosen["repetitions"] = len(runs)
    chosen["fee_rate_fees"] = [item.get("fee_rate_fee") for item in runs]
    chosen["guided_fees"] = [item.get("guided_fee") for item in runs]
    return chosen


def main() -> None:
    instances = training_instances()
    rows = build_labels(instances)
    trained = train_ranker(rows)
    pipeline = trained.pop("pipeline", None)
    artifact = None
    if pipeline is not None:
        trained["pipeline"] = pipeline
        artifact = save_ranker(trained, ARTIFACT_DIR)
        trained.pop("pipeline", None)
    test_items = [item for item in instances if item["split"] == "test"]
    comparisons = []
    candidate_budget = []
    cold_load_seconds = None
    warm_inference_seconds = None
    if artifact is not None:
        cold_started = perf_counter()
        ranker = load_move_ranker(artifact)
        cold_load_seconds = perf_counter() - cold_started
        warm_started = perf_counter()
        ranker({"features": {column: 0.0 for column in MOVE_FEATURE_COLUMNS}})
        warm_inference_seconds = perf_counter() - warm_started
        for item in test_items:
            for budget in (0.1, 1.0):
                runs = [evaluate_instance(item, ranker, budget, include_exact=(budget == 0.1 and run_index == 0), order_full_batch=True) for run_index in range(3)]
                comparisons.append(_median_run(runs))
            candidate_budget.append(evaluate_instance(item, ranker, 5.0, max_evaluated=1, include_exact=False, order_full_batch=True))
    summary = {
        "target": TARGET,
        "feature_columns": list(MOVE_FEATURE_COLUMNS),
        "not_features": ["validated_fee_delta", "beneficial", "valid", "split", "solver_txids", "exactness"],
        "instances": [
            {"instance_id": item["instance_id"], "fingerprint": item["fingerprint"], "capacity": item["capacity"]}
            for item in instances
        ],
        "splits": {row["instance_id"]: row["split"] for row in rows},
        "label_rows": len(rows),
        "beneficial_rows": sum(1 for row in rows if row["beneficial"]),
        "training": {key: value for key, value in trained.items() if key != "pipeline"},
        "artifact": None if artifact is None else str(artifact),
        "artifact_sha256": None if artifact is None else _sha256(artifact),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "joblib": joblib.__version__,
        },
        "cold_model_load_seconds": cold_load_seconds,
        "warm_inference_seconds": warm_inference_seconds,
        "timing_includes": "Local-search wall time includes move generation, ranking, validation, and feature use. It starts after the ancestor block. Cold model load and the warm single-row inference time are reported separately and are not inside the search budget.",
        "held_out_comparisons": comparisons,
        "candidate_budget_one_validation": candidate_budget,
        "sipa": _sipa_measurements(ranker) if artifact is not None else [],
        "seed": SEED,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows_path = OUTPUT_PATH.parent / "labels.jsonl"
    rows_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    summary["labels_sha256"] = _sha256(rows_path)
    OUTPUT_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "labels": len(rows),
        "beneficial": summary["beneficial_rows"],
        "trained": summary["training"].get("trained"),
        "reason": summary["training"].get("reason"),
        "comparisons": [
            {key: item.get(key) for key in ("instance_id", "budget_seconds", "ancestor_fee", "fee_rate_fee", "guided_fee", "exact_fee", "exactness", "guided_applied")}
            for item in comparisons
        ],
        "candidate_budget": [
            {key: item.get(key) for key in ("instance_id", "ancestor_fee", "fee_rate_fee", "guided_fee", "guided_applied", "fee_rate_evaluated", "guided_evaluated")}
            for item in candidate_budget
        ],
        "sha256": summary["artifact_sha256"],
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
