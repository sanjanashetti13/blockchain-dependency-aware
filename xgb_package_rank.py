"""Proof of concept: rank feasible packages with XGBoost using exact small-graph labels.

The production builders and the active confirmation-delay model are not used
and are not modified. Labels come only from instances the pathwidth solver can
finish, cross-checked by enumeration. A package is scored inside one context.
It is not marked universally good or bad.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Optional

import pandas as pd

from candidate_validation import validate_candidate
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _eligible,
    _package_conflicts,
    _rows,
    _topological,
    select_dependency_fee_rate,
)
from dck_pathwidth import select_pathwidth_exact
from data_contract import dependency_data_coverage

SEED = 20260414
SOLVER_TIME_LIMIT_SECONDS = 5.0
MAX_CHAIN_TRANSACTIONS = 8
MAX_BRANCH_TRANSACTIONS = 6
FEATURE_NAMES = [
    "package_fee_satoshis",
    "package_vsize_vb",
    "package_fee_rate_sat_per_vb",
    "package_tx_count",
    "new_ancestor_count",
    "dependency_depth",
    "descendant_count",
    "conflict_count",
    "remaining_capacity_vb",
    "capacity_after_vb",
    "selected_fee_satoshis",
    "selected_vsize_vb",
    "selected_tx_count",
    "head_fee_satoshis",
    "ancestor_fee_satoshis",
    "ancestor_vsize_vb",
]
FEATURE_UNITS = {
    "package_fee_satoshis": "satoshis, sum of unique fees in the incremental package",
    "package_vsize_vb": "virtual bytes, sum of unique sizes in the incremental package",
    "package_fee_rate_sat_per_vb": "satoshis per virtual byte",
    "package_tx_count": "count of transactions newly included by the package",
    "new_ancestor_count": "count of ancestors of the head that the package must add",
    "dependency_depth": "longest parent chain inside the package, counting the deepest transaction",
    "descendant_count": "transactions outside the package and the selected set that descend from it",
    "conflict_count": "unselected transactions outside the package that spend an outpoint the package spends",
    "remaining_capacity_vb": "virtual bytes still available before the package",
    "capacity_after_vb": "virtual bytes that would remain after the package",
    "selected_fee_satoshis": "satoshis already committed in this context",
    "selected_vsize_vb": "virtual bytes already committed in this context",
    "selected_tx_count": "transactions already committed in this context",
    "head_fee_satoshis": "satoshis of the transaction whose ancestor closure defines the package",
    "ancestor_fee_satoshis": "satoshis of the other transactions in the package",
    "ancestor_vsize_vb": "virtual bytes of the other transactions in the package",
}
LABEL_SEMANTICS = (
    "Within one context, each candidate is one feasible incremental ancestor package. "
    "A context is a prefix of one topological order of an optimal transaction set, "
    "including the empty prefix. Its completion fee is the best total fee of any feasible "
    "block that contains the already selected transactions plus that package. The training "
    "grade is the rank of that completion fee among the candidates in the same context. "
    "Equal completion fees share a grade. A context with only one grade is not used. "
    "The grade is a target, not a model feature. It does not say that a package is bad "
    "in every context, and it does not train recovery after a non-optimal prefix."
)


def generate_specs(seed: int = SEED) -> list[dict[str, Any]]:
    """Deterministic small integer graphs inside the solver's supported sizes."""
    rng = random.Random(seed)
    specs: list[dict[str, Any]] = []

    def add(family: str, capacity: int, transactions: list[dict[str, Any]]) -> None:
        if len(transactions) > MAX_CHAIN_TRANSACTIONS:
            raise ValueError("Instance is outside the proof-of-concept size cap.")
        specs.append({
            "instance_id": f"{family}-{len(specs):03d}",
            "family": family,
            "seed": seed,
            "capacity_vb": int(capacity),
            "transactions": transactions,
        })

    for length in range(4, MAX_CHAIN_TRANSACTIONS + 1):
        for _draw in range(4):
            sizes = [rng.randint(1, 3) for _ in range(length)]
            fees = [rng.randint(1, 25) for _ in range(length)]
            total = sum(sizes)
            capacity = max(max(sizes), total // 2)
            add("chain", capacity, _chain(length, fees, sizes))
            capacity_tight = max(max(sizes), total // 3)
            add("chain", capacity_tight, _chain(length, fees, sizes))

    for _draw in range(12):
        child_count = rng.randint(2, 3)
        independents = rng.randint(0, 2)
        if 1 + child_count + independents > MAX_BRANCH_TRANSACTIONS:
            independents = MAX_BRANCH_TRANSACTIONS - 1 - child_count
        fees = [rng.randint(1, 30) for _ in range(1 + child_count + independents)]
        sizes = [rng.randint(1, 3) for _ in range(len(fees))]
        txs = _branch(child_count, independents, fees, sizes)
        capacity = max(max(sizes), sum(sizes) // 2)
        add("branch", capacity, txs)

    for _draw in range(12):
        independents = rng.randint(0, 2)
        count = 3 + independents
        low = rng.randint(1, 8)
        high = rng.randint(low + 5, low + 30)
        fees = [rng.randint(1, 6), low, high] + [rng.randint(1, 20) for _ in range(independents)]
        sizes = [1, 2, 2] + [rng.randint(1, 3) for _ in range(independents)]
        capacity = max(sizes) + 2
        add("conflict", capacity, _conflict(independents, fees, sizes))

    for _draw in range(12):
        parent_fee = rng.randint(1, 8)
        child_fee = rng.randint(20, 40)
        other_fee = parent_fee + child_fee - rng.randint(1, 8)
        size = 2
        other_count = rng.randint(1, 2)
        fees = [parent_fee, child_fee] + [other_fee - index for index in range(other_count)]
        fees = [max(1, fee) for fee in fees]
        sizes = [size for _ in fees]
        capacity = size * 2
        add("capacity_gap", capacity, _gap(other_count, fees, sizes))

    for _draw in range(8):
        fees = [rng.randint(1, 12), rng.randint(8, 24), rng.randint(8, 24), rng.randint(1, 18), rng.randint(1, 18)]
        sizes = [1, 2, 2, rng.randint(1, 3), rng.randint(1, 3)]
        capacity = 1 + 2 + min(sizes[3], sizes[4])
        add("mixed", capacity, _mixed(fees, sizes))

    assign_splits(specs)
    return specs


def frame_from_spec(spec: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in spec["transactions"]:
        refs = item["inputs"]
        size = int(item["vsize_vb"])
        fee = int(item["fee_satoshis"])
        rows.append({
            "txid": item["txid"],
            "fee": fee,
            "fee_rate": fee / size,
            "size": size,
            "vsize": size,
            "vsize_vb": size,
            "vsize_reliable": True,
            "weight": size * 4,
            "weight_from_api": True,
            "found_at": "2021-04-09T00:00:00+00:00",
            "input_refs": refs,
        })
    return pd.DataFrame(rows)


def solve_instance(spec: dict[str, Any]) -> dict[str, Any]:
    """Solve one spec with the pathwidth DP and check it by enumeration."""
    frame = frame_from_spec(spec)
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": int(spec["capacity_vb"])}
    started = perf_counter()
    solved = select_pathwidth_exact(frame, capacity, time_limit_seconds=SOLVER_TIME_LIMIT_SECONDS)
    exact_fee = solved.get("total_fee_satoshis")
    base = {
        "instance_id": spec["instance_id"],
        "family": spec["family"],
        "split": spec["split"],
        "graph_group": spec.get("graph_group"),
        "seed": spec["seed"],
        "capacity_vb": int(spec["capacity_vb"]),
        "transaction_count": len(spec["transactions"]),
        "solver_status": solved.get("status"),
        "solver_exactness": solved.get("exactness"),
        "solver_reason": solved.get("reason"),
        "solver_fee_satoshis": exact_fee,
        "enumeration_fee_satoshis": None,
        "fees_match": False,
        "optimal_sets": [],
        "label_method": None,
        "runtime_seconds": None,
        "used_for_labels": False,
    }
    if solved.get("status") != "success" or solved.get("optimal") is not True or exact_fee is None:
        base["runtime_seconds"] = round(perf_counter() - started, 6)
        return base
    if len(spec["transactions"]) > MAX_CHAIN_TRANSACTIONS:
        base["solver_reason"] = "Enumeration cross-check stops at 8 transactions, so this solve is not used for labels."
        base["runtime_seconds"] = round(perf_counter() - started, 6)
        return base
    subsets = feasible_subsets(frame, int(spec["capacity_vb"]))
    best = max((fee for _ids, fee, _size in subsets), default=0)
    optima = [sorted(ids) for ids, fee, _size in subsets if fee == best]
    optima.sort()
    matched = int(exact_fee) == int(best)
    base.update({
        "enumeration_fee_satoshis": best,
        "fees_match": matched,
        "optimal_sets": optima if matched else [],
        "label_method": "context_completion_grade" if matched else None,
        "runtime_seconds": round(perf_counter() - started, 6),
        "used_for_labels": matched,
    })
    return base


def build_label_rows(spec: dict[str, Any], solved: dict[str, Any]) -> list[dict[str, Any]]:
    """Pairwise-ready rows for contexts where completion fees differ."""
    if not solved.get("used_for_labels"):
        return []
    frame = frame_from_spec(spec)
    capacity_limit = int(spec["capacity_vb"])
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    eligible, _decisions = _eligible(rows, nodes, coverage["input_status_by_txid"], {"column": "vsize_vb", "unit": "vB", "limit": capacity_limit}, None)
    subsets = feasible_subsets(frame, capacity_limit)
    records = _tx_records(frame)
    descendants = _descendant_index(nodes)
    contexts = _optimal_contexts(solved["optimal_sets"], graph)
    labeled = []
    for context in contexts:
        selected = set(context)
        selected_fee = sum(records[txid]["fee"] for txid in selected)
        selected_size = sum(records[txid]["size"] for txid in selected)
        remaining = capacity_limit - selected_size
        candidates = []
        seen = set()
        for head, item in eligible.items():
            incremental = [txid for txid in item["closure"] if txid not in selected]
            if head not in incremental:
                continue
            key = tuple(sorted(incremental))
            if key in seen:
                continue
            size = sum(eligible[txid]["size"] for txid in incremental)
            if size > remaining + 1e-9 or _package_conflicts(incremental, eligible, _spent(selected, eligible)):
                continue
            seen.add(key)
            required = frozenset(selected.union(incremental))
            completion = _best_completion(subsets, required)
            if completion is None:
                continue
            features = package_features(
                eligible, nodes, descendants, selected, head, incremental, remaining, selected_fee, selected_size,
            )
            candidates.append({
                "head": head,
                "package_txids": list(key),
                "completion_fee_satoshis": completion,
                "features": features,
            })
        grades = _grades([item["completion_fee_satoshis"] for item in candidates])
        if not grades or max(grades) == min(grades):
            continue
        context_id = spec["instance_id"] + ":" + (",".join(context) if context else "empty")
        for item, grade in zip(candidates, grades):
            row = {
                "instance_id": spec["instance_id"],
                "split": spec["split"],
                "graph_group": spec.get("graph_group"),
                "family": spec["family"],
                "context_id": context_id,
                "context_txids": list(context),
                "package_txids": item["package_txids"],
                "completion_fee_satoshis": item["completion_fee_satoshis"],
                "completion_grade": grade,
            }
            row.update(item["features"])
            labeled.append(row)
    return labeled


def package_features(
    eligible: dict[str, dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    descendants: dict[str, set[str]],
    selected: set[str],
    head: str,
    incremental: list[str],
    remaining: float,
    selected_fee: float,
    selected_size: float,
) -> dict[str, float]:
    package = set(incremental)
    fee = sum(eligible[txid]["fee"] for txid in incremental)
    size = sum(eligible[txid]["size"] for txid in incremental)
    head_fee = float(eligible[head]["fee"])
    ancestor_ids = [txid for txid in incremental if txid != head]
    outside = set(eligible) - selected - package
    conflict_count = 0
    package_points = {point for txid in package for point in eligible[txid]["outpoints"]}
    for txid in outside:
        if any(point in package_points for point in eligible[txid]["outpoints"]):
            conflict_count += 1
    descendant_count = len(set().union(*(descendants.get(txid, set()) for txid in package)) - selected - package)
    return {
        "package_fee_satoshis": float(fee),
        "package_vsize_vb": float(size),
        "package_fee_rate_sat_per_vb": float(fee) / float(size),
        "package_tx_count": float(len(incremental)),
        "new_ancestor_count": float(len(ancestor_ids)),
        "dependency_depth": float(_depth(package, nodes)),
        "descendant_count": float(descendant_count),
        "conflict_count": float(conflict_count),
        "remaining_capacity_vb": float(remaining),
        "capacity_after_vb": float(remaining - size),
        "selected_fee_satoshis": float(selected_fee),
        "selected_vsize_vb": float(selected_size),
        "selected_tx_count": float(len(selected)),
        "head_fee_satoshis": head_fee,
        "ancestor_fee_satoshis": float(fee - head_fee),
        "ancestor_vsize_vb": float(size - eligible[head]["size"]),
    }


def train_ranker(rows: list[dict[str, Any]], *, seed: int = SEED, num_boost_round: int = 40) -> tuple[Any, dict[str, Any]]:
    """Fit an XGBoost pairwise ranker. Groups are context ids, never mixed across graphs by row shuffle."""
    import xgboost as xgb

    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    train = _grouped(train)
    validation = _grouped(validation)
    if not train:
        raise ValueError("No training rows.")
    dtrain = _matrix(train)
    evals = [(dtrain, "train")]
    if validation:
        evals.append((_matrix(validation), "validation"))
    booster = xgb.train(
        {
            "objective": "rank:pairwise",
            "eval_metric": "ndcg",
            "eta": 0.1,
            "max_depth": 3,
            "seed": seed,
            "nthread": 1,
            "verbosity": 0,
        },
        dtrain,
        num_boost_round=num_boost_round,
        evals=evals,
        verbose_eval=False,
    )
    metrics = {
        "objective": "rank:pairwise",
        "eval_metric": "ndcg",
        "seed": seed,
        "num_boost_round": num_boost_round,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_contexts": len({row["context_id"] for row in train}),
        "validation_contexts": len({row["context_id"] for row in validation}),
    }
    return booster, metrics


def predict_scores(booster: Any, rows: list[dict[str, Any]]) -> list[float]:
    import xgboost as xgb

    if not rows:
        return []
    matrix = xgb.DMatrix(_feature_frame(rows), feature_names=FEATURE_NAMES)
    return [float(value) for value in booster.predict(matrix)]


def pairwise_accuracy(rows: list[dict[str, Any]], scores: list[float]) -> dict[str, Any]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row, score in zip(rows, scores):
        grouped[row["context_id"]].append((float(row["completion_grade"]), score))
    compared = 0
    correct = 0
    for pairs in grouped.values():
        for left in range(len(pairs)):
            for right in range(left + 1, len(pairs)):
                grade_gap = pairs[left][0] - pairs[right][0]
                if grade_gap == 0:
                    continue
                score_gap = pairs[left][1] - pairs[right][1]
                compared += 1
                if grade_gap * score_gap > 0:
                    correct += 1
    return {
        "pairs_compared": compared,
        "pairs_correct": correct,
        "accuracy": None if compared == 0 else correct / compared,
    }


def ndcg(rows: list[dict[str, Any]], scores: list[float]) -> dict[str, Any]:
    """Mean NDCG over contexts. Relevance is the completion grade, not a satoshi fee."""
    import math

    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row, score in zip(rows, scores):
        grouped[row["context_id"]].append((float(row["completion_grade"]), float(score)))
    values = []
    for pairs in grouped.values():
        if len(pairs) < 2:
            continue

        def dcg(sequence: list[tuple[float, float]]) -> float:
            total = 0.0
            for index, (grade, _score) in enumerate(sequence):
                total += (2.0 ** grade - 1.0) / math.log2(index + 2.0)
            return total

        ranked = sorted(pairs, key=lambda item: (-item[1], -item[0]))
        ideal = sorted(pairs, key=lambda item: -item[0])
        ideal_dcg = dcg(ideal)
        if ideal_dcg <= 0:
            continue
        values.append(dcg(ranked) / ideal_dcg)
    return {
        "contexts": len(values),
        "mean_ndcg": None if not values else sum(values) / len(values),
    }


def fee_rate_order_accuracy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rank each context by package fee rate, using the same pairs as the model metric."""
    proxy = []
    for row in rows:
        copied = dict(row)
        copied["completion_grade"] = row["completion_grade"]
        proxy.append(copied)
    scores = [float(row["package_fee_rate_sat_per_vb"]) for row in rows]
    return pairwise_accuracy(proxy, scores)


def select_with_package_scores(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    score_of: Callable[[dict[str, float]], float],
) -> dict[str, Any]:
    """Greedy ancestor-package selection using an external package score.

    Eligibility, closures, conflicts, ordering, and validation come from the
    existing selector and validator. This function is not one of the four
    production builders.
    """
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    eligible, _decisions = _eligible(rows, nodes, coverage["input_status_by_txid"], capacity, None)
    descendants = _descendant_index(nodes)
    selected: list[str] = []
    selected_set: set[str] = set()
    spent: dict[tuple[str, int], str] = {}
    left = float(capacity["limit"])
    selected_fee = 0.0
    while True:
        best_key = None
        best_incremental: list[str] = []
        best_score = None
        seen = set()
        for head, item in eligible.items():
            incremental = [txid for txid in item["closure"] if txid not in selected_set]
            if head not in incremental:
                continue
            key = tuple(sorted(incremental))
            if key in seen:
                continue
            seen.add(key)
            size = sum(eligible[txid]["size"] for txid in incremental)
            if size > left + 1e-9 or _package_conflicts(incremental, eligible, spent):
                continue
            features = package_features(
                eligible, nodes, descendants, selected_set, head, incremental, left, selected_fee, float(capacity["limit"]) - left,
            )
            score = float(score_of(features))
            rank = (score, -size, key)
            if best_key is None or rank > best_key:
                best_key = rank
                best_incremental = incremental
                best_score = score
        if best_key is None:
            break
        ordered, error = _topological(best_incremental, graph)
        if error or len(ordered) != len(best_incremental):
            break
        for txid in ordered:
            selected.append(txid)
            selected_set.add(txid)
            left -= eligible[txid]["size"]
            selected_fee += eligible[txid]["fee"]
            for point in eligible[txid]["outpoints"]:
                spent[point] = txid
        _ = best_score
    validation = validate_candidate(frame, selected, capacity, graph, rows=rows)
    return {
        "txids": selected,
        "total_fee_satoshis": validation.get("total_fee_satoshis"),
        "total_size": validation.get("total_size"),
        "validation": validation,
        "optimal": False,
    }


def evaluate_instances(specs: list[dict[str, Any]], booster: Any) -> dict[str, Any]:
    """Compare learned package ranking with the production ancestor fee-rate selector."""
    import tracemalloc

    test_specs = [spec for spec in specs if spec["split"] == "test"]
    rows = []
    tracing = not tracemalloc.is_tracing()
    if tracing:
        tracemalloc.start()
    started = perf_counter()
    try:
        for spec in test_specs:
            frame = frame_from_spec(spec)
            capacity = {"column": "vsize_vb", "unit": "vB", "limit": int(spec["capacity_vb"])}
            baseline = select_dependency_fee_rate(frame, capacity)
            learned = select_with_package_scores(frame, capacity, lambda features, model=booster: _score_one(model, features))
            solved = solve_instance(spec)
            rows.append({
                "instance_id": spec["instance_id"],
                "family": spec["family"],
                "exact_fee_satoshis": solved.get("enumeration_fee_satoshis") if solved.get("fees_match") else None,
                "fee_rate_fee_satoshis": baseline.get("total_fee_satoshis"),
                "learned_fee_satoshis": learned.get("total_fee_satoshis"),
                "fee_rate_valid": (baseline.get("validation") or {}).get("status") in {"pass", "empty"},
                "learned_valid": (learned.get("validation") or {}).get("status") in {"pass", "empty"},
                "learned_tx_count": len(learned.get("txids") or []),
                "fee_rate_tx_count": len(baseline.get("txids") or []),
                "capacity_vb": int(spec["capacity_vb"]),
                "learned_size": learned.get("total_size"),
                "fee_rate_size": baseline.get("total_size"),
            })
    finally:
        _current, peak = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, None)
        if tracing and tracemalloc.is_tracing():
            tracemalloc.stop()
    elapsed = perf_counter() - started
    return _summarize_downstream(rows, elapsed, peak)


def save_booster(booster: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))


def load_booster(path: Path) -> Any:
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def feasible_subsets(frame: pd.DataFrame, capacity_vb: int) -> list[tuple[frozenset[str], int, int]]:
    records = list(_tx_records(frame).values())
    if len(records) > 8:
        raise ValueError("Enumeration in this proof of concept is limited to 8 transactions.")
    found = [(frozenset(), 0, 0)]
    total = len(records)
    for mask in range(1, 1 << total):
        chosen = [records[index] for index in range(total) if mask & (1 << index)]
        ids = {item["txid"] for item in chosen}
        if any(not item["ancestors"].issubset(ids) for item in chosen):
            continue
        spent: set[tuple[str, int]] = set()
        conflict = False
        for item in chosen:
            for point in item["outpoints"]:
                if point in spent:
                    conflict = True
                    break
                spent.add(point)
            if conflict:
                break
        if conflict:
            continue
        size = sum(item["size"] for item in chosen)
        if size > capacity_vb:
            continue
        fee = sum(item["fee"] for item in chosen)
        found.append((frozenset(ids), int(fee), int(size)))
    return found


def _summarize_downstream(rows: list[dict[str, Any]], elapsed: float, peak: Optional[int]) -> dict[str, Any]:
    learned_better = 0
    fee_rate_better = 0
    ties = 0
    learned_fees = []
    baseline_fees = []
    exact_gaps = []
    for row in rows:
        learned = row["learned_fee_satoshis"]
        baseline = row["fee_rate_fee_satoshis"]
        if learned is None or baseline is None:
            continue
        learned_fees.append(float(learned))
        baseline_fees.append(float(baseline))
        if learned > baseline:
            learned_better += 1
        elif learned < baseline:
            fee_rate_better += 1
        else:
            ties += 1
        if row["exact_fee_satoshis"] is not None:
            exact_gaps.append(float(row["exact_fee_satoshis"]) - float(learned))
    return {
        "test_instances": len(rows),
        "learned_higher_fee": learned_better,
        "fee_rate_higher_fee": fee_rate_better,
        "tie": ties,
        "mean_learned_fee_satoshis": None if not learned_fees else sum(learned_fees) / len(learned_fees),
        "mean_fee_rate_fee_satoshis": None if not baseline_fees else sum(baseline_fees) / len(baseline_fees),
        "mean_exact_minus_learned": None if not exact_gaps else sum(exact_gaps) / len(exact_gaps),
        "all_learned_valid": all(row["learned_valid"] for row in rows),
        "all_fee_rate_valid": all(row["fee_rate_valid"] for row in rows),
        "elapsed_seconds": round(elapsed, 6),
        "peak_traced_bytes": peak,
        "instances": rows,
    }


def _score_one(booster: Any, features: dict[str, float]) -> float:
    return predict_scores(booster, [features])[0]


def _matrix(rows: list[dict[str, Any]]) -> Any:
    import xgboost as xgb

    groups = []
    current = None
    count = 0
    for row in rows:
        if row["context_id"] != current:
            if count:
                groups.append(count)
            current = row["context_id"]
            count = 0
        count += 1
    if count:
        groups.append(count)
    matrix = xgb.DMatrix(_feature_frame(rows), label=[row["completion_grade"] for row in rows], feature_names=FEATURE_NAMES)
    matrix.set_group(groups)
    return matrix


def _feature_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{name: float(row[name]) for name in FEATURE_NAMES} for row in rows], columns=FEATURE_NAMES)


def _grouped(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (row["context_id"], tuple(row["package_txids"])))


def _grades(values: list[int]) -> list[int]:
    order = {value: grade for grade, value in enumerate(sorted(set(values)))}
    return [order[value] for value in values]


def _best_completion(subsets: list[tuple[frozenset[str], int, int]], required: frozenset[str]) -> Optional[int]:
    best = None
    for ids, fee, _size in subsets:
        if required <= ids and (best is None or fee > best):
            best = fee
    return best


def _optimal_contexts(optima: list[list[str]], graph: dict[str, Any]) -> list[list[str]]:
    found = {tuple()}
    for optimal in optima:
        ordered, error = _topological(list(optimal), graph)
        if error:
            continue
        for end in range(len(ordered)):
            found.add(tuple(ordered[:end]))
    return [list(item) for item in sorted(found)]


def _descendant_index(nodes: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    descendants: dict[str, set[str]] = {txid: set() for txid in nodes}
    for txid, node in nodes.items():
        for ancestor in node.get("ancestor_txids") or []:
            if ancestor in descendants:
                descendants[ancestor].add(txid)
    return descendants


def _depth(package: set[str], nodes: dict[str, dict[str, Any]]) -> int:
    memo: dict[str, int] = {}

    def walk(txid: str) -> int:
        if txid in memo:
            return memo[txid]
        parents = [parent for parent in (nodes.get(txid) or {}).get("direct_parent_txids") or [] if parent in package]
        memo[txid] = 1 if not parents else 1 + max(walk(parent) for parent in parents)
        return memo[txid]

    if not package:
        return 0
    return max(walk(txid) for txid in package)


def _spent(selected: set[str], eligible: dict[str, dict[str, Any]]) -> dict[tuple[str, int], str]:
    spent = {}
    for txid in selected:
        for point in eligible[txid]["outpoints"]:
            spent[point] = txid
    return spent


def _tx_records(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    graph = build_dependency_graph(frame)
    nodes = {node["txid"]: node for node in graph.get("nodes") or []}
    records = {}
    for row in frame.to_dict(orient="records"):
        txid = str(row["txid"])
        outpoints = []
        for ref in row.get("input_refs") or []:
            if isinstance(ref, dict) and ref.get("kind") == "parent" and ref.get("txid") is not None and isinstance(ref.get("vout"), int):
                outpoints.append((str(ref["txid"]), int(ref["vout"])))
        records[txid] = {
            "txid": txid,
            "fee": int(row["fee"]),
            "size": int(row["vsize_vb"]),
            "ancestors": set(nodes.get(txid, {}).get("ancestor_txids") or []),
            "outpoints": outpoints,
        }
    return records


def structure_key(spec: dict[str, Any]) -> tuple[Any, ...]:
    """Identity of the transaction graph, ignoring capacity and instance id."""
    items = []
    for item in spec["transactions"]:
        inputs = tuple(sorted(
            (ref.get("kind"), ref.get("txid"), ref.get("vout"))
            for ref in item["inputs"]
        ))
        items.append((item["txid"], int(item["fee_satoshis"]), int(item["vsize_vb"]), inputs))
    return tuple(items)


def assign_splits(specs: list[dict[str, Any]]) -> None:
    """Keep every capacity of one graph in the same split.

    The cycle is three training graphs, one validation graph, and one test graph
    inside each family. Rows from one graph are never divided across splits.
    """
    family_index: dict[str, int] = defaultdict(int)
    assigned: dict[tuple[str, tuple[Any, ...]], tuple[str, str]] = {}
    names = ("train", "train", "train", "validation", "test")
    for spec in specs:
        key = (str(spec["family"]), structure_key(spec))
        if key not in assigned:
            index = family_index[key[0]]
            family_index[key[0]] += 1
            assigned[key] = (names[index % 5], f"{key[0]}-{index:03d}")
        split, group = assigned[key]
        spec["split"] = split
        spec["graph_group"] = group


def _chain(length: int, fees: list[int], sizes: list[int]) -> list[dict[str, Any]]:
    rows = []
    for index in range(length):
        inputs = [{"kind": "coinbase"}] if index == 0 else [{"kind": "parent", "txid": f"c{index - 1}", "vout": 0, "confirmed": False}]
        rows.append({"txid": f"c{index}", "fee_satoshis": fees[index], "vsize_vb": sizes[index], "inputs": inputs})
    return rows


def _branch(child_count: int, independents: int, fees: list[int], sizes: list[int]) -> list[dict[str, Any]]:
    rows = [{"txid": "parent", "fee_satoshis": fees[0], "vsize_vb": sizes[0], "inputs": [{"kind": "coinbase"}]}]
    for index in range(child_count):
        rows.append({
            "txid": f"child{index}",
            "fee_satoshis": fees[index + 1],
            "vsize_vb": sizes[index + 1],
            "inputs": [{"kind": "parent", "txid": "parent", "vout": index, "confirmed": False}],
        })
    for index in range(independents):
        cursor = 1 + child_count + index
        rows.append({
            "txid": f"ind{index}",
            "fee_satoshis": fees[cursor],
            "vsize_vb": sizes[cursor],
            "inputs": [{"kind": "coinbase"}],
        })
    return rows


def _conflict(independents: int, fees: list[int], sizes: list[int]) -> list[dict[str, Any]]:
    rows = [
        {"txid": "source", "fee_satoshis": fees[0], "vsize_vb": sizes[0], "inputs": [{"kind": "coinbase"}]},
        {"txid": "cheap", "fee_satoshis": fees[1], "vsize_vb": sizes[1], "inputs": [{"kind": "parent", "txid": "source", "vout": 0, "confirmed": False}]},
        {"txid": "dear", "fee_satoshis": fees[2], "vsize_vb": sizes[2], "inputs": [{"kind": "parent", "txid": "source", "vout": 0, "confirmed": False}]},
    ]
    for index in range(independents):
        rows.append({
            "txid": f"ind{index}",
            "fee_satoshis": fees[3 + index],
            "vsize_vb": sizes[3 + index],
            "inputs": [{"kind": "coinbase"}],
        })
    return rows


def _gap(other_count: int, fees: list[int], sizes: list[int]) -> list[dict[str, Any]]:
    rows = [
        {"txid": "parent", "fee_satoshis": fees[0], "vsize_vb": sizes[0], "inputs": [{"kind": "coinbase"}]},
        {"txid": "child", "fee_satoshis": fees[1], "vsize_vb": sizes[1], "inputs": [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]},
    ]
    for index in range(other_count):
        rows.append({
            "txid": f"other{index}",
            "fee_satoshis": fees[2 + index],
            "vsize_vb": sizes[2 + index],
            "inputs": [{"kind": "coinbase"}],
        })
    return rows


def _mixed(fees: list[int], sizes: list[int]) -> list[dict[str, Any]]:
    return [
        {"txid": "parent", "fee_satoshis": fees[0], "vsize_vb": sizes[0], "inputs": [{"kind": "coinbase"}]},
        {"txid": "left", "fee_satoshis": fees[1], "vsize_vb": sizes[1], "inputs": [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]},
        {"txid": "right", "fee_satoshis": fees[2], "vsize_vb": sizes[2], "inputs": [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]},
        {"txid": "solo", "fee_satoshis": fees[3], "vsize_vb": sizes[3], "inputs": [{"kind": "coinbase"}]},
        {"txid": "tail", "fee_satoshis": fees[4], "vsize_vb": sizes[4], "inputs": [{"kind": "parent", "txid": "solo", "vout": 0, "confirmed": False}]},
    ]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
