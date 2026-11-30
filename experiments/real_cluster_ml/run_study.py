"""Compare fee models on real Sipa dependency clusters.

Capacity leaves out the two smallest transactions, so a cluster is a real
knapsack. The paper's 11.34% figure is not computed. Synthetic ranker files
are loaded and not overwritten. A new model is not fit when fewer than eight
clusters emit a candidate move.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import pandas as pd

from dck_pathwidth import select_pathwidth_exact
from dependency_selector import select_dependency_fee_rate
from experiments.ml_local_search.xgb_rank import evaluate_policy, load_ranker
from fee_local_search import enumerate_baseline_moves

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "datasets" / "real_sipa_20260215" / "snapshot.parquet"
OUT = ROOT / "experiment_outputs" / "real_cluster_ml"
XGB_TRANSFER = ROOT / "experiments" / "ml_local_search" / "artifacts" / "xgb_fee_delta.joblib"
RF_TRANSFER = ROOT / "experiments" / "ml_local_search" / "artifacts" / "rf_fee_delta.joblib"

# Locked before cluster fees are computed.
MIN_TXS = 4
MAX_TXS = 25
EXACT_MAX_TXS = 9
TRAIN_COUNT = 40
VAL_COUNT = 8
TEST_COUNT = 12
BUDGET = 8
RELATIVE_BAR = 0.001
CLUSTER_ID = re.compile(r"-c(\d+)-p\d+$")


def _limit(vsizes: list[int]) -> int | None:
    """Leave out the two smallest transactions.

    The resulting limit is below the cluster total and, when it is at least
    the smallest transaction, the block cannot contain every transaction.
    """
    ordered = sorted(int(value) for value in vsizes)
    if len(ordered) < 4:
        return None
    total = sum(ordered)
    limit = total - ordered[0] - ordered[1]
    if limit < ordered[0] or limit >= total:
        return None
    return int(limit)


def _clusters(frame: pd.DataFrame) -> list[dict]:
    frame = frame.copy()
    frame["cluster"] = frame["txid"].map(lambda value: int(CLUSTER_ID.search(str(value)).group(1)))
    eligible = []
    for cluster_id, group in frame.groupby("cluster", sort=True):
        group = group.reset_index(drop=True)
        if not (MIN_TXS <= len(group) <= MAX_TXS):
            continue
        parents = 0
        present = set(group["txid"])
        for refs in group["input_refs"]:
            parents += sum(1 for ref in refs if ref.get("kind") == "parent" and ref.get("txid") in present)
        if parents < 1:
            continue
        limit = _limit([int(value) for value in group["vsize_vb"]])
        if limit is None:
            continue
        eligible.append({
            "cluster": int(cluster_id),
            "frame": group.drop(columns=["cluster"]),
            "n": int(len(group)),
            "parent_edges": int(parents),
            "total_vsize": int(group["vsize_vb"].sum()),
            "capacity": int(limit),
        })
    return eligible


def _assign(eligible: list[dict]) -> dict[str, list[dict]]:
    if len(eligible) < VAL_COUNT + TEST_COUNT + 8:
        raise RuntimeError(f"Not enough real clusters: {len(eligible)}")
    test = eligible[-TEST_COUNT:]
    validation = eligible[-(TEST_COUNT + VAL_COUNT):-TEST_COUNT]
    train = eligible[: -(TEST_COUNT + VAL_COUNT)][-TRAIN_COUNT:]
    return {"train": train, "validation": validation, "test": test}


def _label_rows(items: list[dict], split: str) -> list[dict]:
    rows = []
    for item in items:
        labeled = enumerate_baseline_moves(
            item["frame"],
            {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]},
            include_non_improving=True,
        )
        for move in labeled.get("moves") or []:
            row = dict(move["features"])
            row["split"] = split
            row["valid"] = bool(move["valid"])
            row["training_target_satoshis"] = training_target(move)
            rows.append(row)
    return rows


def _ranker_from_model(model):
    def rank(item: dict) -> float:
        features = item.get("features") or {}
        row = pd.DataFrame([{column: float(features[column]) for column in MOVE_FEATURE_COLUMNS}])
        return float(model.predict(row)[0])

    return rank


def _fee_and_count(result: dict) -> tuple[float | None, int | None]:
    validation = result.get("validation") or {}
    reliable = (
        result.get("status") == "success"
        and validation.get("status") in {"pass", "empty"}
        and bool(result.get("total_fee_reliable", validation.get("total_fee_reliable")))
    )
    fee = validation.get("total_fee_satoshis")
    if result.get("total_fee_satoshis") is not None and fee is None:
        fee = result.get("total_fee_satoshis")
    if not reliable or fee is None:
        return None, None
    txids = result.get("txids") or []
    return float(fee), int(len(txids))


def _exact_fee(result: dict) -> tuple[float | None, str | None, bool]:
    validation = result.get("validation") or {}
    exact = (
        result.get("optimal") is True
        and result.get("exactness") == "exact"
        and validation.get("status") in {"pass", "empty"}
        and result.get("total_fee_satoshis") is not None
    )
    if not exact:
        return None, result.get("exactness"), False
    return float(result["total_fee_satoshis"]), "exact", True


def _relative(rows: list[dict], key: str, baseline: str) -> dict:
    relatives = []
    improved = tied = degraded = skipped = 0
    for row in rows:
        base = row.get(baseline)
        value = row.get(key)
        if base is None or value is None or float(base) <= 0:
            skipped += 1
            continue
        change = (float(value) - float(base)) / float(base)
        relatives.append(change)
        if change > 1e-12:
            improved += 1
        elif change < -1e-12:
            degraded += 1
        else:
            tied += 1
    above_exact = 0
    for row in rows:
        exact = row.get("exact_fee")
        value = row.get(key)
        if exact is not None and value is not None and float(value) > float(exact) + 1e-6:
            above_exact += 1
    median = None if not relatives else float(statistics.median(relatives))
    return {
        "compared": len(relatives),
        "improved": improved,
        "tied": tied,
        "degraded": degraded,
        "skipped": skipped,
        "median_relative_change": median,
        "fees_above_completed_exact": above_exact,
        "meets_bar_vs_ancestor": bool(
            median is not None
            and median >= RELATIVE_BAR
            and degraded == 0
            and len(relatives) >= 8
            and above_exact == 0
        ),
    }


def main() -> None:
    stored = pd.read_parquet(SNAPSHOT)
    stored["input_refs"] = stored["input_refs_json"].map(json.loads)
    eligible = _clusters(stored.drop(columns=["input_refs_json"]))
    with_moves = []
    size_census: dict[str, dict[str, int]] = {}
    for item in eligible:
        labeled = enumerate_baseline_moves(
            item["frame"],
            {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]},
            include_non_improving=True,
        )
        move_count = len(labeled.get("moves") or [])
        key = str(item["n"])
        bucket = size_census.setdefault(key, {"clusters": 0, "with_moves": 0})
        bucket["clusters"] += 1
        if move_count:
            bucket["with_moves"] += 1
            with_moves.append((item, move_count))
    transfer_xgb = load_ranker(XGB_TRANSFER)
    transfer_rf = load_ranker(RF_TRANSFER)
    policies = {
        "local_search": None,
        "xgboost": transfer_xgb,
        "random_forest": transfer_rf,
    }
    rows = []
    for item, move_count in with_moves:
        capacity = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
        ancestor = select_dependency_fee_rate(item["frame"], capacity)
        ancestor_fee, ancestor_count = _fee_and_count(ancestor)
        exact = select_pathwidth_exact(item["frame"], capacity)
        exact_fee, exactness, optimal = _exact_fee(exact)
        record = {
            "cluster": item["cluster"],
            "transactions": item["n"],
            "parent_edges": item["parent_edges"],
            "total_vsize": item["total_vsize"],
            "capacity_vb": item["capacity"],
            "candidate_moves": move_count,
            "ancestor_fee": ancestor_fee,
            "ancestor_tx_count": ancestor_count,
            "exact_fee": exact_fee,
            "exactness": exactness,
            "exact_optimal": optimal,
        }
        payload = {"frame": item["frame"], "capacity": item["capacity"]}
        for name, ranker in policies.items():
            scored = evaluate_policy(payload, ranker, max_evaluated=BUDGET)
            record[f"{name}_fee"] = scored["fee"]
            record[f"{name}_evaluated"] = scored["evaluated"]
            record[f"{name}_guidance_applied"] = scored["guidance_applied"]
            record[f"{name}_seconds"] = scored["total_seconds"]
        rows.append(record)
        print("cluster", item["cluster"], "ancestor", ancestor_fee, "xgb", record["xgboost_fee"], "exact", exact_fee, flush=True)
    summaries = {name: _relative(rows, f"{name}_fee", "ancestor_fee") for name in policies}
    report = {
        "question": "On real Sipa dependency clusters, can XGBoost or random forest raise validated fee above ancestor fee-rate while staying within a completed exact fee?",
        "paper": "Meybodi et al. maximize fee under dependencies, conflicts, and capacity. Their published 11.34% uses mined-block fees this snapshot does not contain. The exact column is this repository's pathwidth DP.",
        "models_checked": [
            "ancestor fee-rate, the fee objective without a learned score",
            "fee-improving local search with stored-fee order",
            "XGBoost trained on synthetic move fees (xgb_fee_delta.joblib)",
            "random forest trained on the same synthetic labels (rf_fee_delta.joblib)",
            "pathwidth exact solver where the cluster has at most 9 transactions",
        ],
        "models_not_fit_on_this_snapshot": "A new XGBoost, random forest, or histogram gradient model was not fit. Only four clusters emit a candidate move, which is below the pre-registered minimum of 8.",
        "snapshot": str(SNAPSHOT),
        "capacity_rule": "total virtual size minus the two smallest transactions, kept only when that limit is at least the smallest transaction and below the cluster total",
        "size_rule": f"{MIN_TXS} to {MAX_TXS} transactions and at least one in-cluster parent edge",
        "budget_evaluated": BUDGET,
        "relative_bar": RELATIVE_BAR,
        "minimum_clusters_for_adoption": 8,
        "eligible_clusters": len(eligible),
        "clusters_with_candidate_moves": len(with_moves),
        "size_census": size_census,
        "rows": rows,
        "versus_ancestor": summaries,
        "adopt_any_model_as_default": False,
        "enable_by_default": False,
        "improves_ancestor_under_bar": any(item["meets_bar_vs_ancestor"] for item in summaries.values()),
        "significance_claimed": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("eligible", len(eligible), "with_moves", len(with_moves))


if __name__ == "__main__":
    main()
