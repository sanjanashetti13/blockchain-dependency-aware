"""Exact DCK labels are deterministic, leakage-separated, and enumeration-checked."""

from __future__ import annotations

import json

import pandas as pd

from dck_pathwidth import select_pathwidth_exact, solve_max_dck
from exact_label_dataset import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    _accept,
    _coinbase,
    _row,
    build_exact_label_dataset,
    write_exact_label_dataset,
)


def _independent_optima(frame: pd.DataFrame, capacity: int) -> tuple[int, list[frozenset[str]], set[str]]:
    """Enumerate feasible subsets without using the dataset enumerator or the DP."""
    records = frame.to_dict(orient="records")
    names = [str(record["txid"]) for record in records]
    parents: dict[str, list[str]] = {}
    outpoints: dict[str, list[tuple[str, int]]] = {}
    fee: dict[str, int] = {}
    size: dict[str, int] = {}
    present = set(names)
    for record in records:
        txid = str(record["txid"])
        fee[txid] = int(record["fee"])
        size[txid] = int(record["vsize_vb"])
        parents[txid] = []
        outpoints[txid] = []
        for ref in record["input_refs"]:
            if ref.get("kind") != "parent":
                continue
            parent = str(ref["txid"])
            vout = int(ref["vout"])
            outpoints[txid].append((parent, vout))
            if parent in present and parent != txid:
                parents[txid].append(parent)
    groups: dict[tuple[str, int], list[str]] = {}
    for txid, spent in outpoints.items():
        for outpoint in spent:
            groups.setdefault(outpoint, []).append(txid)
    conflicts = []
    for users in groups.values():
        unique = list(dict.fromkeys(users))
        for left_index, left in enumerate(unique):
            for right in unique[left_index + 1:]:
                conflicts.append((left, right))
    best = None
    optima: list[frozenset[str]] = []
    for mask in range(1 << len(names)):
        chosen = [names[index] for index in range(len(names)) if mask & (1 << index)]
        ids = set(chosen)
        if any(parent not in ids for name in chosen for parent in parents[name]):
            continue
        if any(left in ids and right in ids for left, right in conflicts):
            continue
        seen: set[tuple[str, int]] = set()
        total_fee = 0
        total_size = 0
        repeated = False
        for name in chosen:
            total_fee += fee[name]
            total_size += size[name]
            for outpoint in outpoints[name]:
                if outpoint in seen:
                    repeated = True
                seen.add(outpoint)
        if repeated or total_size > capacity:
            continue
        subset = frozenset(ids)
        if best is None or total_fee > best:
            best = total_fee
            optima = [subset]
        elif total_fee == best:
            optima.append(subset)
    intersection: set[str] = set(optima[0]) if optima else set()
    for subset in optima[1:]:
        intersection &= set(subset)
    return int(best or 0), optima, intersection


def _labels(result: dict) -> dict[str, int]:
    return {row["txid"]: row[LABEL_COLUMN] for row in result["rows"]}


def _shared_frame() -> pd.DataFrame:
    return pd.DataFrame([
        _row("core", 5, 1, _coinbase()),
        _row("left", 4, 1, _coinbase()),
        _row("right", 4, 1, _coinbase()),
        _row("outsider", 1, 1, _coinbase()),
    ])


def test_exact_labels_match_enumeration_and_do_not_leak_the_target():
    first = build_exact_label_dataset()
    second = build_exact_label_dataset()
    assert first["rows"] == second["rows"]
    assert first["accepted_instances"] >= 3
    assert first["excluded_instances"] >= 4
    forbidden = {"mined_at", "target", "waittime", "exactness", "optimal", "solver_txids", "optimal_fee_satoshis", LABEL_COLUMN}
    assert forbidden.isdisjoint(FEATURE_COLUMNS)
    reasons = {item["instance_id"]: item["reason"] for item in first["excluded"]}
    assert reasons["reject-above-layout-cutoff"] == "solver_unsupported"
    assert reasons["reject-duplicate-txid"] == "duplicate_txid"
    assert reasons["reject-repeated-outpoint"] == "eligible_subset_smaller_than_snapshot"
    assert reasons["reject-zero-fee-parent"] == "unreliable_fee"
    splits = {item["instance_id"]: item["split"] for item in first["accepted"]}
    by_split = {}
    for instance_id, split in splits.items():
        by_split.setdefault(split, set()).add(instance_id)
    assert set(by_split) == {"train", "validation", "test"}
    assert by_split["train"].isdisjoint(by_split["validation"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["validation"].isdisjoint(by_split["test"])
    tie = next(item for item in first["accepted"] if item["instance_id"] == "tie-equal-fee")
    assert tie["optimal_solution_count"] == 2
    assert tie["optimal_fee_satoshis"] == 5
    assert tie["transactions_in_every_optimum"] == []
    tie_rows = [row for row in first["rows"] if row["instance_id"] == "tie-equal-fee"]
    assert [row[LABEL_COLUMN] for row in tie_rows] == [0, 0]
    tight = next(item for item in first["accepted"] if item["instance_id"] == "tight-two-components")
    assert tight["optimal_fee_satoshis"] == 13
    assert set(tight["solver_txids"]) == {"b1", "b2"}
    for item in first["accepted"]:
        assert item["optimal_solution_count"] >= 1
        selected = set(item["solver_txids"])
        assert set(item["transactions_in_every_optimum"]) <= selected
        if item["optimal_solution_count"] == 1:
            assert set(item["transactions_in_every_optimum"]) == selected
        row_ids = [row["txid"] for row in first["rows"] if row["instance_id"] == item["instance_id"]]
        assert len(row_ids) == len(set(row_ids)) == item["transactions"]
        for row in first["rows"]:
            if row["instance_id"] != item["instance_id"]:
                continue
            assert row["split"] == item["split"]
            assert set(FEATURE_COLUMNS) <= set(row)
            assert LABEL_COLUMN in row


def test_written_dataset_matches_the_builder(tmp_path):
    dataset = write_exact_label_dataset(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert rows == dataset["rows"]
    assert manifest["row_count"] == len(rows)
    assert manifest["solver_version"]
    assert "confirmation" not in manifest["target_definition"]


def test_labels_are_the_intersection_of_all_optimal_subsets():
    unique = pd.DataFrame([
        _row("low", 2, 1, _coinbase()),
        _row("high", 5, 1, _coinbase()),
    ])
    disjoint = pd.DataFrame([
        _row("tie-a", 5, 1, _coinbase()),
        _row("tie-b", 5, 1, _coinbase()),
    ])
    shared = _shared_frame()
    expected = {
        "unique-optimum": {"high"},
        "disjoint-optima": set(),
        "shared-optimum": {"core"},
    }
    frames = {
        "unique-optimum": (unique, 1),
        "disjoint-optima": (disjoint, 1),
        "shared-optimum": (shared, 2),
    }
    for name, (frame, capacity) in frames.items():
        result = _accept(name, frame, capacity, {"note": "label-audit"})
        fee, optima, intersection = _independent_optima(frame, capacity)
        assert result["accepted"] is True
        assert result["optimal_fee_satoshis"] == fee
        assert frozenset(result["solver_txids"]) in optima
        assert intersection == expected[name]
        assert _labels(result) == {txid: int(txid in intersection) for txid in frame["txid"].astype(str)}
        for row in result["rows"]:
            assert set(FEATURE_COLUMNS) <= set(row)
            assert "solver_txids" not in row
            assert "optimal_fee_satoshis" not in row
            assert "exactness" not in row
    unique_labels = _labels(_accept("unique-optimum", unique, 1, {"note": "label-audit"}))
    assert unique_labels == {"high": 1, "low": 0}
    disjoint_labels = _labels(_accept("disjoint-optima", disjoint, 1, {"note": "label-audit"}))
    assert disjoint_labels == {"tie-a": 0, "tie-b": 0}
    shared_labels = _labels(_accept("shared-optimum", shared, 2, {"note": "label-audit"}))
    assert shared_labels["core"] == 1
    assert shared_labels["left"] == 0
    assert shared_labels["right"] == 0
    assert shared_labels["outsider"] == 0


def test_reordering_transactions_does_not_change_intersection_labels():
    frame = _shared_frame()
    reversed_frame = frame.iloc[::-1].reset_index(drop=True)
    forward = _accept("shared-forward", frame, 2, {"note": "label-audit"})
    backward = _accept("shared-reversed", reversed_frame, 2, {"note": "label-audit"})
    _, optima, intersection = _independent_optima(frame, 2)
    assert _labels(forward) == _labels(backward)
    assert _labels(forward) == {txid: int(txid in intersection) for txid in _labels(forward)}
    orders = (
        ["core", "left", "right", "outsider"],
        ["right", "left", "core", "outsider"],
    )
    chosen = []
    for order in orders:
        solved = solve_max_dck({
            "items": order,
            "fee": {"core": 5, "left": 4, "right": 4, "outsider": 1},
            "weight": {"core": 1, "left": 1, "right": 1, "outsider": 1},
            "dependencies": [],
            "conflicts": [],
            "capacity": 2,
        })
        assert solved["status"] == "success"
        assert solved["total_fee_satoshis"] == 9
        chosen.append(frozenset(solved["txids"]))
        assert frozenset(solved["txids"]) in optima
    assert chosen[0] != chosen[1]
    assert intersection <= chosen[0] and intersection <= chosen[1]
    assert "left" in chosen[0] or "left" in chosen[1]
    assert _labels(forward)["left"] == 0
    assert _labels(forward)["core"] == 1


def test_incomplete_and_unsupported_instances_emit_no_labels(monkeypatch):
    dataset = build_exact_label_dataset()
    excluded_ids = {item["instance_id"] for item in dataset["excluded"]}
    labeled_ids = {row["instance_id"] for row in dataset["rows"]}
    assert "reject-above-layout-cutoff" in excluded_ids
    assert excluded_ids.isdisjoint(labeled_ids)
    frame = _shared_frame()

    def _stop_immediately(snapshot, capacity, graph=None, **kwargs):
        return select_pathwidth_exact(snapshot, capacity, graph, time_limit_seconds=0)

    monkeypatch.setattr("exact_label_dataset.select_pathwidth_exact", _stop_immediately)
    rejected = _accept("forced-incomplete", frame, 2, {"note": "label-audit"})
    assert rejected["accepted"] is False
    assert rejected["reason"] == "solver_incomplete"
    assert rejected["exactness"] == "incomplete"
    assert "rows" not in rejected
