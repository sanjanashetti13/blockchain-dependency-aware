"""Labels recorded before the accounting-fee filter, without changing the search."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from experiments.ml_local_search.run import training_instances
from experiments.ml_local_search.unbiased_labels import (
    BASE_DIR,
    BASE_PROPOSALS_SHA256,
    BATCH_93001_SHA256,
    BATCH_93009_DIR,
    BATCH_DIR,
    COMBINED_142_SHA256,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    FROZEN_TEST_INSTANCES,
    OUTPUT_DIR,
    PREREGISTERED_TRAIN_SEEDS,
    PREREGISTERED_TRAIN_SEEDS_93009,
    assert_feature_schema,
    build_rows,
    label_instance,
    preregistered_train_instances,
    preregistered_train_instances_93009,
    score_candidate,
    verify_row,
)
from fee_local_search import enumerate_baseline_moves, select_fee_improving_local_search


def _tx(txid, fee, size, refs):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": None if not size else fee / size,
        "size": size,
        "vsize": size,
        "vsize_vb": float(size),
        "vsize_reliable": True,
        "weight": size * 4,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _coinbase():
    return [{"kind": "coinbase"}]


def _parent(txid, vout=0):
    return [{"kind": "parent", "txid": txid, "vout": vout, "confirmed": False}]


def _item(instance_id, rows, capacity, split="train"):
    frame = pd.DataFrame(rows)
    return {
        "instance_id": instance_id,
        "frame": frame,
        "capacity": capacity,
        "fingerprint": "fixture",
        "split": split,
    }


def test_forbidden_feature_columns_are_rejected():
    assert_feature_schema(FEATURE_COLUMNS)
    for column in FORBIDDEN_FEATURE_COLUMNS:
        try:
            assert_feature_schema([column])
        except ValueError as exc:
            assert column in str(exc)
        else:
            raise AssertionError(column)


def test_outcomes_cover_gain_invalid_and_unscorable_without_a_fake_zero():
    equal = label_instance(_item("equal", [
        _tx("m", 10, 10, _coinbase()),
        _tx("z", 10, 10, _coinbase()),
    ], 10))
    outcomes = {row["outcome"] for row in equal["proposals"]}
    assert "zero_gain" in outcomes
    assert "invalid" in outcomes
    assert any(row["reason"] == "over_capacity" for row in equal["proposals"])
    worse = label_instance(_item("worse", [
        _tx("high", 50, 10, _coinbase()),
        _tx("low", 10, 10, _coinbase()),
    ], 10))
    assert any(row["outcome"] == "negative_gain" and row["accounting_filter_would_keep"] is False for row in worse["proposals"])
    parent = label_instance(_item("chain", [
        _tx("parent", 10, 40, _coinbase()),
        _tx("child", 80, 40, _parent("parent")),
        _tx("other", 70, 40, _coinbase()),
    ], 80))
    assert any(row["outcome"] == "beneficial" for row in parent["proposals"])
    missing_parent = score_candidate(
        pd.DataFrame([
            _tx("parent", 10, 10, _coinbase()),
            _tx("child", 20, 10, _parent("parent")),
        ]),
        20,
        10.0,
        ["child"],
    )
    assert missing_parent["outcome"] == "invalid"
    assert missing_parent["reason"] == "dependency_order"
    assert missing_parent["validated_fee_delta"] is None
    conflict = label_instance(_item("conflict", [
        _tx("parent", 5, 10, _coinbase()),
        _tx("left", 40, 10, _parent("parent")),
        _tx("right", 15, 10, _parent("parent")),
    ], 20))
    assert any(row["outcome"] == "negative_gain" and row["move"] == "conflict_replace" for row in conflict["proposals"])
    both = score_candidate(pd.DataFrame([
        _tx("parent", 5, 10, _coinbase()),
        _tx("left", 40, 10, _parent("parent")),
        _tx("right", 15, 10, _parent("parent")),
    ]), 40, 45.0, ["parent", "left", "right"])
    assert both["outcome"] == "invalid"
    assert both["reason"] == "conflict"
    assert both["validated_fee_delta"] is None
    zero_fee = score_candidate(
        pd.DataFrame([
            _tx("kept", 10, 10, _coinbase()),
            _tx("blank", 0, 10, _coinbase()),
        ]),
        20,
        10.0,
        ["kept", "blank"],
    )
    assert zero_fee["outcome"] == "unscorable"
    assert zero_fee["validated_fee_delta"] is None
    assert zero_fee["reason"] == "candidate_fee_unreliable"
    for row in equal["proposals"] + worse["proposals"] + parent["proposals"] + conflict["proposals"]:
        if row["outcome"] in {"invalid", "unscorable"}:
            assert row["validated_fee_delta"] is None
            assert row["validated_fee"] is None


def test_accounting_filter_rejects_remain_in_the_label_file():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, _coinbase()),
        _tx("child", 100, 50, _parent("parent")),
        _tx("other", 60, 50, _coinbase()),
    ])
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 100}
    filtered = enumerate_baseline_moves(frame, capacity)
    labeled = label_instance(_item("swap", [
        _tx("parent", 10, 50, _coinbase()),
        _tx("child", 100, 50, _parent("parent")),
        _tx("other", 60, 50, _coinbase()),
    ], 100))
    assert filtered["moves"]
    assert all(move["beneficial"] for move in filtered["moves"])
    rejected = [row for row in labeled["proposals"] if row["accounting_filter_would_keep"] is False]
    assert rejected
    assert any(row["outcome"] in {"negative_gain", "zero_gain", "invalid"} for row in rejected)
    kept_sets = {tuple(sorted(row["candidate_txids"])) for row in labeled["proposals"] if row["accounting_filter_would_keep"]}
    assert kept_sets


def test_duplicate_proposal_identifiers_and_candidate_sets_are_unique():
    labeled = label_instance(_item("dup", [
        _tx("a", 30, 10, _coinbase()),
        _tx("b", 20, 10, _coinbase()),
        _tx("c", 12, 10, _coinbase()),
    ], 10))
    identifiers = [row["proposal_id"] for row in labeled["proposals"]]
    selections = [(row["move"], tuple(row["candidate_txids"])) for row in labeled["proposals"]]
    assert len(identifiers) == len(set(identifiers))
    assert len(selections) == len(set(selections))
    assert labeled["duplicate_candidate_selections"] >= 0


def test_feature_columns_exclude_post_evaluation_fields_and_splits_stay_with_the_instance():
    rows, labeled, _audit = build_rows()
    splits = {}
    for row in rows:
        assert list(row["features"]) == list(FEATURE_COLUMNS)
        assert_feature_schema(row["features"])
        assert not set(row["features"]).intersection(FORBIDDEN_FEATURE_COLUMNS)
        splits.setdefault(row["instance_id"], set()).add(row["split"])
    assert all(len(values) == 1 for values in splits.values())
    test_ids = tuple(item["instance_id"] for item in training_instances() if item["split"] == "test")
    assert test_ids == FROZEN_TEST_INSTANCES
    assert not any(row["split"] == "train" and row["instance_id"] in FROZEN_TEST_INSTANCES for row in rows)
    frames = {item["instance_id"]: item for item in training_instances()}
    for row in rows:
        if row["outcome"] in {"beneficial", "zero_gain", "negative_gain"}:
            source = frames[row["instance_id"]]
            incumbent = next(item["incumbent_fee"] for item in labeled if item["instance_id"] == row["instance_id"])
            verify_row(source["frame"], int(source["capacity"]), row, float(incumbent))


def test_regeneration_from_the_frozen_seeds_is_deterministic():
    first, _, first_audit = build_rows()
    second, _, second_audit = build_rows()
    assert [row["proposal_id"] for row in first] == [row["proposal_id"] for row in second]
    assert first_audit["outcome_counts"] == second_audit["outcome_counts"]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_production_search_fee_is_unchanged_on_the_swap_fixture():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, _coinbase()),
        _tx("child", 100, 50, _parent("parent")),
        _tx("other", 60, 50, _coinbase()),
    ])
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 100}
    first = select_fee_improving_local_search(frame, capacity)
    second = select_fee_improving_local_search(frame, capacity)
    assert first["total_fee_satoshis"] == second["total_fee_satoshis"] == 110
    assert first["block_hash"] == second["block_hash"]
    assert first["validation"]["status"] == "pass"


def test_saved_dataset_matches_its_manifest_and_leaves_the_old_labels_in_place():
    root = Path(__file__).resolve().parents[1]
    proposals = (OUTPUT_DIR / "proposals.jsonl").read_text(encoding="utf-8").splitlines()
    manifest = json.loads((OUTPUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in proposals if line]
    assert len(rows) == manifest["audit"]["proposals"]
    counts = {}
    for row in rows:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    assert counts == manifest["audit"]["outcome_counts"]
    assert manifest["frozen_test_instances"] == list(FROZEN_TEST_INSTANCES)
    old_labels = root / "experiment_outputs" / "ml_local_search" / "labels.jsonl"
    ranker = root / "experiments" / "ml_local_search" / "artifacts" / "move_ranker.joblib"
    assert old_labels.exists() and ranker.exists()
    assert manifest["preserved_artifacts"]["labels_sha256"]
    assert manifest["preserved_artifacts"]["ranker_sha256"]
    assert manifest["base_proposals_sha256"] == BASE_PROPOSALS_SHA256
    assert manifest["batch_93001_sha256"] == BATCH_93001_SHA256
    assert manifest["combined_142_sha256"] == COMBINED_142_SHA256
    base_rows = [json.loads(line) for line in (BASE_DIR / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if line]
    batch_rows = [json.loads(line) for line in (BATCH_DIR / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if line]
    next_rows = [json.loads(line) for line in (BATCH_93009_DIR / "proposals.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(base_rows) == 95
    assert len(batch_rows) == 47
    assert len(rows) == len(base_rows) + len(batch_rows) + len(next_rows)
    preserved_ids = {row["proposal_id"] for row in base_rows} | {row["proposal_id"] for row in batch_rows}
    assert preserved_ids.isdisjoint(row["proposal_id"] for row in next_rows)
    assert all(row["split"] == "train" for row in batch_rows + next_rows)
    assert all(row["source_batch"] == "batch_93009_93048" for row in next_rows)
    assert not any(row["instance_id"] in FROZEN_TEST_INSTANCES for row in next_rows)
    assert manifest["audit"]["duplicate_proposal_ids"] == 0
    assert manifest["audit"]["schema_violations"] == 0
    assert manifest["audit"]["split_counts"]["test"] == 34
    assert manifest["audit"]["split_counts"]["validation"] == 16
    assert hashlib.sha256((BASE_DIR / "proposals.jsonl").read_bytes()).hexdigest() == BASE_PROPOSALS_SHA256
    assert hashlib.sha256((BATCH_DIR / "proposals.jsonl").read_bytes()).hexdigest() == BATCH_93001_SHA256


def test_preregistered_training_batch_is_deterministic_and_stays_in_train():
    first = preregistered_train_instances()
    second = preregistered_train_instances()
    assert [item["instance_id"] for item in first] == [
        f"synthetic-{seed}-cap{capacity}" for seed, capacity in PREREGISTERED_TRAIN_SEEDS
    ]
    assert all(item["split"] == "train" for item in first)
    assert [item["fingerprint"] for item in first] == [item["fingerprint"] for item in second]
    rows_a, _, audit_a = build_rows(first, require_frozen_tests=False)
    rows_b, _, audit_b = build_rows(second, require_frozen_tests=False)
    assert [row["proposal_id"] for row in rows_a] == [row["proposal_id"] for row in rows_b]
    assert audit_a["outcome_counts"] == audit_b["outcome_counts"]
    assert not any(row["instance_id"] in FROZEN_TEST_INSTANCES for row in rows_a)


def test_the_93009_batch_is_registered_as_train_before_labeling():
    first = preregistered_train_instances_93009()
    second = preregistered_train_instances_93009()
    assert len(first) == 40
    assert [item["instance_id"] for item in first] == [
        f"synthetic-{seed}-cap{capacity}" for seed, capacity in PREREGISTERED_TRAIN_SEEDS_93009
    ]
    assert PREREGISTERED_TRAIN_SEEDS_93009[0] == (93009, 16)
    assert PREREGISTERED_TRAIN_SEEDS_93009[-1] == (93048, 24)
    assert all(item["split"] == "train" for item in first)
    assert [item["fingerprint"] for item in first] == [item["fingerprint"] for item in second]
    assert not any(item["instance_id"] in FROZEN_TEST_INSTANCES for item in first)
