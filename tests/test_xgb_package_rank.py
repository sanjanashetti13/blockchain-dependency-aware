"""Proof-of-concept checks for exact-label package ranking. Not a production builder."""

from __future__ import annotations

from xgb_package_rank import (
    FEATURE_NAMES,
    build_label_rows,
    fee_rate_order_accuracy,
    frame_from_spec,
    generate_specs,
    load_booster,
    package_features,
    pairwise_accuracy,
    predict_scores,
    save_booster,
    select_with_package_scores,
    solve_instance,
    structure_key,
    train_ranker,
)
from dependency_selector import select_dependency_fee_rate


def _gap_spec() -> dict:
    return {
        "instance_id": "gap-fixed",
        "family": "capacity_gap",
        "split": "test",
        "graph_group": "capacity_gap-fixed",
        "seed": 20260414,
        "capacity_vb": 100,
        "transactions": [
            {"txid": "parent", "fee_satoshis": 10, "vsize_vb": 50, "inputs": [{"kind": "coinbase"}]},
            {"txid": "child", "fee_satoshis": 100, "vsize_vb": 50, "inputs": [{"kind": "parent", "txid": "parent", "vout": 0, "confirmed": False}]},
            {"txid": "other", "fee_satoshis": 60, "vsize_vb": 50, "inputs": [{"kind": "coinbase"}]},
        ],
    }


def test_instance_generation_is_deterministic_and_split_by_graph():
    first = generate_specs()
    second = generate_specs()
    assert [(spec["instance_id"], spec["capacity_vb"], spec["transactions"]) for spec in first] == [
        (spec["instance_id"], spec["capacity_vb"], spec["transactions"]) for spec in second
    ]
    assert first and all(len(spec["transactions"]) <= 8 for spec in first)
    groups: dict[str, set[str]] = {}
    structures: dict[str, tuple] = {}
    for spec in first:
        groups.setdefault(spec["graph_group"], set()).add(spec["split"])
        structures.setdefault(spec["graph_group"], structure_key(spec))
        assert spec["split"] in {"train", "validation", "test"}
    assert all(len(splits) == 1 for splits in groups.values())
    assert len(set(structures.values())) == len(structures)


def test_exact_solver_matches_enumeration_on_the_known_gap():
    solved = solve_instance(_gap_spec())
    assert solved["solver_status"] == "success"
    assert solved["solver_exactness"] == "exact"
    assert solved["fees_match"] is True
    assert solved["enumeration_fee_satoshis"] == 110
    assert solved["used_for_labels"] is True
    assert ["child", "parent"] in solved["optimal_sets"]


def test_solver_outside_supported_size_is_not_used_as_a_label():
    transactions = [{"txid": "source", "fee_satoshis": 1, "vsize_vb": 1, "inputs": [{"kind": "coinbase"}]}]
    for index in range(10):
        transactions.append({
            "txid": f"spend{index}",
            "fee_satoshis": index + 2,
            "vsize_vb": 1,
            "inputs": [{"kind": "parent", "txid": "source", "vout": 0, "confirmed": False}],
        })
    solved = solve_instance({
        "instance_id": "unsupported-star",
        "family": "conflict",
        "split": "train",
        "graph_group": "conflict-unsupported",
        "seed": 20260414,
        "capacity_vb": 3,
        "transactions": transactions,
    })
    assert solved["used_for_labels"] is False
    assert solved["solver_exactness"] != "exact"
    assert solved["optimal_sets"] == []


def test_labels_rank_completion_fee_without_using_it_as_a_feature():
    spec = _gap_spec()
    solved = solve_instance(spec)
    rows = build_label_rows(spec, solved)
    empty = [row for row in rows if row["context_txids"] == []]
    assert empty
    by_package = {tuple(row["package_txids"]): row for row in empty}
    child = by_package[("child", "parent")]
    other = by_package[("other",)]
    assert child["completion_fee_satoshis"] == 110
    assert other["completion_fee_satoshis"] == 70
    assert child["completion_grade"] > other["completion_grade"]
    assert child["package_fee_satoshis"] == 110
    assert "completion_fee_satoshis" not in FEATURE_NAMES
    assert "completion_grade" not in FEATURE_NAMES
    assert list(package_features.__defaults__ or ()) == []
    for name in FEATURE_NAMES:
        assert name in child


def test_feasible_subsets_count_each_fee_once_and_keep_conflicts_apart():
    from xgb_package_rank import feasible_subsets

    spec = {
        "instance_id": "conflict-fixed",
        "family": "conflict",
        "split": "train",
        "seed": 1,
        "capacity_vb": 6,
        "transactions": [
            {"txid": "source", "fee_satoshis": 1, "vsize_vb": 1, "inputs": [{"kind": "coinbase"}]},
            {"txid": "cheap", "fee_satoshis": 4, "vsize_vb": 2, "inputs": [{"kind": "parent", "txid": "source", "vout": 0, "confirmed": False}]},
            {"txid": "dear", "fee_satoshis": 9, "vsize_vb": 2, "inputs": [{"kind": "parent", "txid": "source", "vout": 0, "confirmed": False}]},
        ],
    }
    frame = frame_from_spec(spec)
    fees = {row["txid"]: row["fee"] for row in frame.to_dict(orient="records")}
    subsets = feasible_subsets(frame, 6)
    assert subsets
    for ids, fee, _size in subsets:
        assert fee == sum(fees[txid] for txid in ids)
        assert not ({"cheap", "dear"} <= set(ids))
        if "cheap" in ids or "dear" in ids:
            assert "source" in ids


def test_training_rows_stay_inside_one_graph_split_and_the_model_reloads(tmp_path):
    specs = [spec for spec in generate_specs() if spec["family"] == "capacity_gap"][:6]
    rows = []
    for spec in specs:
        solved = solve_instance(spec)
        assert solved["used_for_labels"] is True
        rows.extend(build_label_rows(spec, solved))
    assert rows
    groups = {row["graph_group"] for row in rows}
    splits_by_group: dict[str, set[str]] = {}
    for row in rows:
        splits_by_group.setdefault(row["graph_group"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in splits_by_group.values())
    assert len(groups) == len(splits_by_group)
    booster, _metrics = train_ranker(rows, num_boost_round=5)
    path = tmp_path / "poc.json"
    save_booster(booster, path)
    loaded = load_booster(path)
    sample = rows[: min(4, len(rows))]
    first = predict_scores(loaded, sample)
    second = predict_scores(load_booster(path), sample)
    assert first == second
    assert len(first) == len(sample)


def test_fee_rate_baseline_uses_the_same_pairs_and_can_lose_the_known_gap():
    rows = [
        {"context_id": "only", "completion_grade": 1, "package_fee_rate_sat_per_vb": 1.1, "package_txids": ["child"]},
        {"context_id": "only", "completion_grade": 0, "package_fee_rate_sat_per_vb": 1.2, "package_txids": ["other"]},
    ]
    assert pairwise_accuracy(rows, [2.0, 1.0])["accuracy"] == 1
    assert fee_rate_order_accuracy(rows)["pairs_compared"] == 1
    assert fee_rate_order_accuracy(rows)["accuracy"] == 0
    spec = _gap_spec()
    frame = frame_from_spec(spec)
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 100}
    baseline = select_dependency_fee_rate(frame, capacity)
    learned = select_with_package_scores(frame, capacity, lambda features: features["package_fee_satoshis"] / features["package_vsize_vb"])
    assert baseline["total_fee_satoshis"] == 70
    assert learned["validation"]["status"] == "pass"
    assert len(learned["txids"]) == len(set(learned["txids"]))
    fees = {row["txid"]: row["fee"] for row in frame.to_dict(orient="records")}
    assert learned["total_fee_satoshis"] == sum(fees[txid] for txid in learned["txids"])
