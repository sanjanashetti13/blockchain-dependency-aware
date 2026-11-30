"""Label every local-search proposal, including those the fee filter drops.

This module does not train a model and does not change which moves the
production search accepts. The accounting filter in ``fee_local_search``
still discards a proposal before the live search sees it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from candidate_validation import validate_candidate
from data_contract import dependency_data_coverage
from dependency_graph import build_dependency_graph
from dependency_selector import _eligible, _package_conflicts, _rows, _topological, select_dependency_fee_rate
from experiments.ml_local_search.run import _synthetic, training_instances
from fee_local_search import MAX_DROPS, _descendants, _heads
from hybrid_optimizer import incremental_package
from strategy_comparison import valid_revenue

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "experiment_outputs" / "ml_unbiased_labels"
PROPOSALS_PATH = OUTPUT_DIR / "proposals.jsonl"
MANIFEST_PATH = OUTPUT_DIR / "manifest.json"
BASE_DIR = OUTPUT_DIR / "base_95"
BATCH_DIR = OUTPUT_DIR / "batch_93001_93008"
BATCH_93009_DIR = OUTPUT_DIR / "batch_93009_93048"
COMBINED_142_DIR = OUTPUT_DIR / "combined_142"
SCHEMA_VERSION = "unbiased-move-features-1"
BASE_PROPOSALS_SHA256 = "581c4cdca0f7e986919f5adfa2e764f0136ab8ccb06908019892666a931438dd"
BATCH_93001_SHA256 = "21a47814d5a22ee388ba6a42284d24823fc889ee2a525e8f32588a3d6ea193bc"
COMBINED_142_SHA256 = "5ae49b0332452a4a3cbff188e5d67040a9f53bc7ef4250e49ef206963b5fde46"
# Capacities alternate 16, 24. The training split is fixed here, before any fee is read.
PREREGISTERED_TRAIN_SEEDS = (
    (93001, 16),
    (93002, 24),
    (93003, 16),
    (93004, 24),
    (93005, 16),
    (93006, 24),
    (93007, 16),
    (93008, 24),
)
PREREGISTERED_TRAIN_SEEDS_93009 = tuple((93009 + index, 16 if index % 2 == 0 else 24) for index in range(40))
EPSILON = 1e-9
FROZEN_TEST_INSTANCES = (
    "synthetic-92375-cap24",
    "synthetic-92481-cap16",
    "synthetic-92047-cap20",
    "swap-3",
    "exact-independent-71011",
)
FEATURE_COLUMNS = (
    "move_add",
    "move_conflict_replace",
    "move_capacity_swap",
    "added_count",
    "added_size",
    "closure_count",
    "removed_count",
    "conflict_count",
    "remaining_capacity",
    "selected_count",
    "proposed_count",
    "proposed_size",
    "incumbent_count",
    "incumbent_size",
    "head_ancestor_count",
)
FORBIDDEN_FEATURE_COLUMNS = (
    "added_fee",
    "added_fee_rate",
    "removed_fee",
    "validated_fee_delta",
    "accounting_fee",
    "accounting_fee_delta",
    "accounting_filter_would_keep",
    "outcome",
    "validation_status",
    "beneficial",
    "valid",
)
FEATURE_SOURCES = {
    "move_add": "1 when the proposal adds a package and removes no conflicting spend. Known when the package is assembled.",
    "move_conflict_replace": "1 when the added package spends an output already spent by the incumbent. Known at assembly.",
    "move_capacity_swap": "1 when the proposal also drops incumbent transactions to make room. Known at assembly.",
    "added_count": "Transactions in the dependency closure that are not already selected. Known from the incumbent and the graph.",
    "added_size": "Sum of those transactions' virtual sizes. Known before validation.",
    "closure_count": "Transactions in the head's dependency closure, including ones already selected. Known from the graph.",
    "removed_count": "Incumbent transactions removed by the conflict or the capacity drop. Known at assembly.",
    "conflict_count": "Incumbent transactions whose outpoints collide with the added package. Known at assembly.",
    "remaining_capacity": "Capacity left by the incumbent block. Known from the incumbent size and the capacity limit.",
    "selected_count": "Transactions in the incumbent ancestor block. Known before any proposal is scored.",
    "proposed_count": "Transactions in the candidate set. Known when the set is assembled.",
    "proposed_size": "Sum of candidate virtual sizes. Known before validation.",
    "incumbent_count": "Same count as selected_count, repeated under the incumbent name. Known before scoring.",
    "incumbent_size": "Virtual size of the incumbent block. Known before scoring.",
    "head_ancestor_count": "Ancestors of the unselected head, excluding the head. Known from the graph.",
}


def assert_feature_schema(columns: list[str] | tuple[str, ...]) -> None:
    """Reject a matrix that contains post-evaluation or fee-filter fields."""
    forbidden = [column for column in columns if column in FORBIDDEN_FEATURE_COLUMNS]
    if forbidden:
        raise ValueError("Forbidden feature columns: " + ", ".join(forbidden))
    unknown = [column for column in columns if column not in FEATURE_COLUMNS]
    if unknown:
        raise ValueError("Unknown feature columns: " + ", ".join(unknown))


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selection_fingerprint(txids: list[str]) -> str:
    return _sha256_bytes("\n".join(sorted(txids)).encode())


def _proposal_id(instance_id: str, incumbent_fingerprint: str, move: str, txids: list[str], head: str, reason: str) -> str:
    body = "|".join((
        instance_id,
        incumbent_fingerprint,
        move,
        ",".join(txids),
        head,
        reason,
    ))
    return _sha256_bytes(body.encode())


def _fail_reason(checked: dict[str, Any]) -> str:
    if checked.get("duplicate_count"):
        return "duplicate_txid"
    if checked.get("missing_from_snapshot"):
        return "missing_from_snapshot"
    if checked.get("order_violations"):
        return "dependency_order"
    if checked.get("conflicts"):
        return "conflict"
    if checked.get("within_capacity") is False:
        return "over_capacity"
    if checked.get("undetermined_dependency_txids"):
        return "undetermined_dependency"
    if not checked.get("total_fee_reliable"):
        return "candidate_fee_unreliable"
    return "validation_failed"


def _structure_ok(checked: dict[str, Any]) -> bool:
    if checked.get("status") in {"pass", "empty"}:
        return True
    return not any((
        checked.get("duplicate_count"),
        checked.get("missing_from_snapshot"),
        checked.get("order_violations"),
        checked.get("conflicts"),
        checked.get("within_capacity") is False,
        checked.get("undetermined_dependency_txids"),
        checked.get("size_reliable") is False,
    ))


def _classify(checked: Optional[dict[str, Any]], incumbent_fee: Optional[float], structural_reason: Optional[str]) -> tuple[str, Optional[float], Optional[str]]:
    """Score a proposal. Invalid and unscorable rows never receive a numeric delta."""
    if incumbent_fee is None:
        return "unscorable", None, "incumbent_fee_unreliable"
    if structural_reason:
        return "invalid", None, structural_reason
    if not checked:
        return "invalid", None, "not_validated"
    status = checked.get("status")
    fee = checked.get("total_fee_satoshis")
    if not _structure_ok(checked):
        return "invalid", None, _fail_reason(checked)
    reliable = bool(checked.get("total_fee_reliable")) and status in {"pass", "empty"} and fee is not None
    if not reliable:
        return "unscorable", None, "candidate_fee_unreliable"
    delta = float(fee) - float(incumbent_fee)
    if delta > EPSILON:
        return "beneficial", delta, None
    if delta < -EPSILON:
        return "negative_gain", delta, None
    return "zero_gain", 0.0, None


def _features(move: str, added: set[str], closure: set[str], removed: set[str], conflicts: set[str], eligible: dict[str, dict[str, Any]], selected: set[str], proposed: set[str], limit: float, head: str) -> dict[str, float]:
    added_size = sum(float(eligible[txid]["size"]) for txid in added if txid in eligible)
    selected_size = sum(float(eligible[txid]["size"]) for txid in selected if txid in eligible)
    proposed_size = sum(float(eligible[txid]["size"]) for txid in proposed if txid in eligible)
    ancestors = eligible.get(head, {}).get("ancestors") or []
    row = {
        "move_add": float(move == "add"),
        "move_conflict_replace": float(move == "conflict_replace"),
        "move_capacity_swap": float(move == "capacity_swap"),
        "added_count": float(len(added)),
        "added_size": float(added_size),
        "closure_count": float(len(closure)),
        "removed_count": float(len(removed)),
        "conflict_count": float(len(conflicts)),
        "remaining_capacity": float(limit - selected_size),
        "selected_count": float(len(selected)),
        "proposed_count": float(len(proposed)),
        "proposed_size": float(proposed_size),
        "incumbent_count": float(len(selected)),
        "incumbent_size": float(selected_size),
        "head_ancestor_count": float(len(ancestors)),
    }
    assert_feature_schema(tuple(row))
    return row


def score_candidate(
    frame: pd.DataFrame,
    capacity_limit: float,
    incumbent_fee: Optional[float],
    txids: list[str],
    structural_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Validate one candidate with the same rules the dataset uses."""
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": capacity_limit}
    built = build_dependency_graph(frame)
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    ordered, order_error = _topological(list(txids), built)
    checked = None
    if order_error and structural_reason is None:
        structural_reason = "dependency_cycle"
    elif not order_error:
        checked = validate_candidate(frame, ordered, capacity, built, rows=rows, nodes=nodes)
    outcome, delta, reason = _classify(checked, incumbent_fee, structural_reason)
    scorable = outcome in {"beneficial", "zero_gain", "negative_gain"}
    return {
        "outcome": outcome,
        "validated_fee_delta": delta if scorable else None,
        "reason": reason,
        "validation_status": None if checked is None else checked.get("status"),
    }


def label_instance(item: dict[str, Any]) -> dict[str, Any]:
    """Record the ancestor-block neighborhood, including accounting-fee rejects."""
    frame = item["frame"]
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
    built = build_dependency_graph(frame)
    baseline = select_dependency_fee_rate(frame, capacity, graph=built, trace_memory=False)
    validation = baseline.get("validation") or {}
    incumbent_fee = valid_revenue(validation)
    incumbent_txids = [str(txid) for txid in baseline.get("txids") or []]
    incumbent_fingerprint = _selection_fingerprint(incumbent_txids)
    if incumbent_fee is None:
        return {
            "instance_id": item["instance_id"],
            "split": item["split"],
            "fingerprint": item["fingerprint"],
            "status": "incumbent_unscorable",
            "incumbent_fee": None,
            "incumbent_txids": incumbent_txids,
            "incumbent_fingerprint": incumbent_fingerprint,
            "proposals": [],
            "unscorable_reason": "incumbent_fee_unreliable",
        }
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    coverage = dependency_data_coverage(frame, built)
    eligible, _decisions = _eligible(
        rows, nodes, coverage["input_status_by_txid"], capacity, None,
        outpoints=built.get("outpoints_by_txid"),
    )
    children: dict[str, list[str]] = {txid: [] for txid in eligible}
    for txid, record in eligible.items():
        for parent in record.get("direct_parents") or []:
            if parent in children:
                children[parent].append(txid)
    selected = set(incumbent_txids)
    incumbent_accounting = sum(float(eligible[txid]["fee"]) for txid in selected if txid in eligible)
    limit = float(item["capacity"])
    proposals: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0

    def add_row(head: str, move: str, added: set[str], closure: set[str], conflicts: set[str], extra: set[str], structural_reason: Optional[str]) -> None:
        nonlocal duplicates
        removed = (conflicts | extra) - closure
        proposed = (selected - removed) | added
        txids = sorted(proposed)
        candidate_key = "|".join((item["instance_id"], move, ",".join(txids)))
        if candidate_key in seen:
            duplicates += 1
            return
        seen.add(candidate_key)
        accounting_fee = None
        if proposed and all(txid in eligible for txid in proposed):
            accounting_fee = sum(float(eligible[txid]["fee"]) for txid in proposed)
        checked = None
        if txids:
            ordered, order_error = _topological(txids, built)
            if order_error and structural_reason is None:
                structural_reason = "dependency_cycle"
            elif not order_error:
                checked = validate_candidate(frame, ordered, capacity, built, rows=rows, nodes=nodes)
        outcome, delta, reason = _classify(checked, incumbent_fee, structural_reason)
        accounting_delta = None if accounting_fee is None else float(accounting_fee) - float(incumbent_accounting)
        filter_would_keep = bool(
            accounting_fee is not None and accounting_fee > incumbent_accounting + EPSILON and structural_reason is None
        )
        scorable = outcome in {"beneficial", "zero_gain", "negative_gain"}
        proposals.append({
            "instance_id": item["instance_id"],
            "fingerprint": item["fingerprint"],
            "split": item["split"],
            "proposal_id": _proposal_id(item["instance_id"], incumbent_fingerprint, move, txids, head, reason or ""),
            "move": move,
            "head": head,
            "incumbent_fingerprint": incumbent_fingerprint,
            "incumbent_txids": incumbent_txids,
            "candidate_txids": txids,
            "accounting_fee_delta": accounting_delta,
            "structurally_feasible": structural_reason is None and bool(checked) and _structure_ok(checked),
            "validation_status": None if not checked else checked.get("status"),
            "validated_fee": checked.get("total_fee_satoshis") if scorable else None,
            "validated_fee_delta": delta if scorable else None,
            "outcome": outcome,
            "reason": reason,
            "accounting_filter_would_keep": filter_would_keep,
            "features": _features(move, added, closure, removed, conflicts, eligible, selected, proposed, limit, head),
        })

    for head in _heads(eligible, selected, {}, "fee_rate"):
        package = incremental_package(head, selected, eligible)
        if package is None or not package["added"]:
            continue
        added = set(package["added"])
        closure = set(package["closure"])
        if _package_conflicts(sorted(added), eligible, {}):
            add_row(head, "add", added, closure, set(), set(), "package_conflict")
            continue
        spent: dict[tuple[str, int], str] = {}
        for txid in selected:
            for outpoint in eligible[txid]["outpoints"]:
                spent.setdefault(outpoint, txid)
        conflicts: set[str] = set()
        for txid in added:
            for outpoint in eligible[txid]["outpoints"]:
                owner = spent.get(outpoint)
                if owner and owner not in closure:
                    conflicts.add(owner)
        conflicts.update(_descendants(conflicts, selected, children))
        if conflicts & closure:
            add_row(head, "conflict_replace", added, closure, conflicts, set(), "conflict_overlaps_package")
            continue
        move = "add" if not conflicts else "conflict_replace"
        removed = conflicts - closure
        proposed = (selected - removed) | added
        reason = None
        if any(txid not in eligible for txid in proposed):
            reason = "ineligible_member"
        elif sum(float(eligible[txid]["size"]) for txid in proposed) > limit + EPSILON:
            reason = "over_capacity"
        elif _package_conflicts(sorted(proposed), eligible, {}):
            reason = "internal_conflict"
        add_row(head, move, added, closure, conflicts, set(), reason)
        outside = [txid for txid in selected if txid not in closure and txid not in conflicts]
        roots = sorted(outside, key=lambda txid: (float(eligible[txid]["fee"]), txid))[:MAX_DROPS]
        for root in roots:
            extra = {root}
            extra.update(_descendants({root}, selected, children))
            swap_removed = (conflicts | extra) - closure
            swap_proposed = (selected - swap_removed) | added
            swap_reason = None
            if any(txid not in eligible for txid in swap_proposed):
                swap_reason = "ineligible_member"
            elif sum(float(eligible[txid]["size"]) for txid in swap_proposed if txid in eligible) > limit + EPSILON:
                swap_reason = "over_capacity"
            elif _package_conflicts(sorted(txid for txid in swap_proposed if txid in eligible), eligible, {}):
                swap_reason = "internal_conflict"
            add_row(head, "capacity_swap", added, closure, conflicts, extra, swap_reason)
    return {
        "instance_id": item["instance_id"],
        "split": item["split"],
        "fingerprint": item["fingerprint"],
        "capacity": item["capacity"],
        "status": "ok",
        "incumbent_fee": incumbent_fee,
        "incumbent_txids": incumbent_txids,
        "incumbent_fingerprint": incumbent_fingerprint,
        "duplicate_candidate_selections": duplicates,
        "proposals": proposals,
    }


def _audit(rows: list[dict[str, Any]], instances: list[dict[str, Any]]) -> dict[str, Any]:
    def count(key: str) -> dict[str, int]:
        totals: dict[str, int] = {}
        for row in rows:
            totals[str(row[key])] = totals.get(str(row[key]), 0) + 1
        return totals

    by_instance: dict[str, set[str]] = {}
    for row in rows:
        by_instance.setdefault(row["instance_id"], set()).add(row["outcome"])
    positive_instances = sorted(instance for instance, outcomes in by_instance.items() if "beneficial" in outcomes)
    nonpositive_instances = sorted(
        instance for instance, outcomes in by_instance.items()
        if outcomes.intersection({"zero_gain", "negative_gain", "invalid", "unscorable"})
    )
    train_rows = [row for row in rows if row["split"] == "train"]
    train_positive = sum(1 for row in train_rows if row["outcome"] == "beneficial")
    train_nonpositive = sum(1 for row in train_rows if row["outcome"] in {"zero_gain", "negative_gain", "invalid"})
    return {
        "proposals": len(rows),
        "instances": len(instances),
        "instances_with_proposals": len(by_instance),
        "outcome_counts": count("outcome"),
        "move_counts": count("move"),
        "split_counts": count("split"),
        "move_by_split": {
            split: dict(sorted(
                (move, sum(1 for row in rows if row["split"] == split and row["move"] == move))
                for move in sorted({row["move"] for row in rows if row["split"] == split})
            ))
            for split in ("train", "validation", "test")
        },
        "outcome_by_split": {
            split: {
                outcome: sum(1 for row in rows if row["split"] == split and row["outcome"] == outcome)
                for outcome in ("beneficial", "zero_gain", "negative_gain", "invalid", "unscorable")
            }
            for split in ("train", "validation", "test")
        },
        "positive_instances": positive_instances,
        "nonpositive_or_invalid_instances": nonpositive_instances,
        "train_positive": train_positive,
        "train_nonpositive_or_invalid": train_nonpositive,
        "unscorable": sum(1 for row in rows if row["outcome"] == "unscorable"),
        "unscorable_reasons": dict(sorted(
            (reason, sum(1 for row in rows if row["outcome"] == "unscorable" and row["reason"] == reason))
            for reason in {row["reason"] for row in rows if row["outcome"] == "unscorable"}
        )),
        "accounting_filter_rejects": sum(1 for row in rows if row["accounting_filter_would_keep"] is False),
        "accounting_filter_kept": sum(1 for row in rows if row["accounting_filter_would_keep"] is True),
        "accounting_filter_kept_beneficial": sum(
            1 for row in rows if row["accounting_filter_would_keep"] is True and row["outcome"] == "beneficial"
        ),
        "minimum_instances": 20,
        "minimum_train_positive": 30,
        "minimum_train_nonpositive_or_invalid": 30,
        "meets_minimum_for_a_later_model": (
            len(instances) >= 20 and train_positive >= 30 and train_nonpositive >= 30
        ),
    }


def _train_instances(seeds: tuple[tuple[int, int], ...]) -> list[dict[str, Any]]:
    """Training pools registered before their fees or labels were inspected."""
    instances = [_synthetic(seed, capacity, "train") for seed, capacity in seeds]
    expected = tuple(f"synthetic-{seed}-cap{capacity}" for seed, capacity in seeds)
    found = tuple(item["instance_id"] for item in instances)
    if found != expected:
        raise RuntimeError("A pre-registered training batch changed.")
    if any(item["split"] != "train" for item in instances):
        raise RuntimeError("A pre-registered instance left the training split.")
    if any(item["instance_id"] in FROZEN_TEST_INSTANCES for item in instances):
        raise RuntimeError("A frozen test instance was included in a training batch.")
    return instances


def preregistered_train_instances() -> list[dict[str, Any]]:
    return _train_instances(PREREGISTERED_TRAIN_SEEDS)


def preregistered_train_instances_93009() -> list[dict[str, Any]]:
    return _train_instances(PREREGISTERED_TRAIN_SEEDS_93009)


def build_rows(instances: Optional[list[dict[str, Any]]] = None, *, require_frozen_tests: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    instances = list(instances) if instances is not None else training_instances()
    test_ids = tuple(item["instance_id"] for item in instances if item["split"] == "test")
    if require_frozen_tests and test_ids != FROZEN_TEST_INSTANCES:
        raise RuntimeError("The frozen test instance list changed.")
    if not require_frozen_tests and test_ids:
        raise RuntimeError("This batch was not allowed to include test instances.")
    if any(item["instance_id"] in FROZEN_TEST_INSTANCES and item["split"] != "test" for item in instances):
        raise RuntimeError("A frozen test instance moved out of the test split.")
    labeled = [label_instance(item) for item in instances]
    rows: list[dict[str, Any]] = []
    for item in labeled:
        rows.extend(item["proposals"])
    rows.sort(key=lambda row: (row["instance_id"], row["proposal_id"]))
    return rows, labeled, _audit(rows, instances)


def verify_row(frame: pd.DataFrame, capacity_limit: int, row: dict[str, Any], incumbent_fee: float) -> None:
    """Recompute the validated fee with the same prototype checker."""
    if row["outcome"] in {"invalid", "unscorable"}:
        if row["validated_fee_delta"] is not None:
            raise AssertionError("An invalid or unscorable row stored a numeric fee delta.")
        return
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": capacity_limit}
    built = build_dependency_graph(frame)
    rows = _rows(frame)
    nodes = {node["txid"]: node for node in built.get("nodes") or []}
    ordered, order_error = _topological(list(row["candidate_txids"]), built)
    if order_error:
        raise AssertionError("A scorable proposal has no topological order.")
    checked = validate_candidate(frame, ordered, capacity, built, rows=rows, nodes=nodes)
    fee = valid_revenue(checked)
    if fee is None:
        raise AssertionError("A scorable proposal did not validate on the independent check.")
    delta = float(fee) - float(incumbent_fee)
    if row["outcome"] == "beneficial" and not delta > EPSILON:
        raise AssertionError("Beneficial label does not match the independent fee.")
    if row["outcome"] == "negative_gain" and not delta < -EPSILON:
        raise AssertionError("Negative label does not match the independent fee.")
    if row["outcome"] == "zero_gain" and abs(delta) > EPSILON:
        raise AssertionError("Zero-gain label does not match the independent fee.")
    if abs(float(row["validated_fee_delta"]) - (0.0 if abs(delta) <= EPSILON else delta)) > 1e-6:
        raise AssertionError("Stored fee delta does not match the independent check.")


def _payload(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _instance_meta(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "instance_id": item["instance_id"],
        "split": item["split"],
        "fingerprint": item["fingerprint"],
        "capacity": item.get("capacity"),
        "incumbent_fee": item.get("incumbent_fee"),
        "incumbent_fingerprint": item.get("incumbent_fingerprint"),
        "proposals": len(item["proposals"]) if "proposals" in item and isinstance(item["proposals"], list) else item.get("proposals"),
        "duplicate_candidate_selections": item.get("duplicate_candidate_selections", 0),
        "status": item.get("status"),
        "source_batch": item.get("source_batch"),
    }


def _archive_hash(source: Path, destination: Path, expected: str, names: tuple[str, ...]) -> None:
    archived = destination / "proposals.jsonl"
    if archived.exists():
        if _sha256_file(archived) != expected:
            raise SystemExit(f"{destination.name} no longer matches its fingerprint.")
        return
    if _sha256_file(source) != expected:
        raise SystemExit(f"{source} does not match the recorded fingerprint, so it was not overwritten.")
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        item = source.parent / name if source.name == "proposals.jsonl" else source / name
        if item.exists():
            shutil.copyfile(item, destination / name)
    if _sha256_file(archived) != expected:
        raise SystemExit(f"Archiving {destination.name} changed its bytes.")


def _archive_base() -> None:
    archived = BASE_DIR / "proposals.jsonl"
    if archived.exists():
        if _sha256_file(archived) != BASE_PROPOSALS_SHA256:
            raise SystemExit("The archived 95-row dataset no longer matches its fingerprint.")
        return
    if _sha256_file(PROPOSALS_PATH) != BASE_PROPOSALS_SHA256:
        raise SystemExit("The original proposal file does not match the recorded fingerprint, so it was not overwritten.")
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("proposals.jsonl", "manifest.json", "REPORT.md", "feature_schema.json"):
        source = OUTPUT_DIR / name
        if source.exists():
            shutil.copyfile(source, BASE_DIR / name)
    if _sha256_file(archived) != BASE_PROPOSALS_SHA256:
        raise SystemExit("Archiving the 95-row dataset changed its bytes.")


def _check_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    identifiers = [row["proposal_id"] for row in rows]
    violations = 0
    for row in rows:
        try:
            assert_feature_schema(row["features"])
        except ValueError:
            violations += 1
        if row["outcome"] in {"invalid", "unscorable"} and row["validated_fee_delta"] is not None:
            raise SystemExit("An invalid or unscorable row stored a numeric fee delta.")
        if set(row["features"]).intersection(FORBIDDEN_FEATURE_COLUMNS):
            violations += 1
    return {
        "duplicate_proposal_ids": len(identifiers) - len(set(identifiers)),
        "schema_violations": violations,
    }


def main() -> None:
    preserved = {
        "labels_sha256": _sha256_file(ROOT / "experiment_outputs" / "ml_local_search" / "labels.jsonl"),
        "ranker_sha256": _sha256_file(ROOT / "experiments" / "ml_local_search" / "artifacts" / "move_ranker.joblib"),
        "git_status_short": subprocess.run(
            ["git", "status", "--short", "--", "fee_local_search.py", "experiments/ml_local_search", "experiment_outputs/ml_local_search", "experiment_outputs/ml_unbiased_labels"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        "tests_before_this_batch": "29 passed: tests/test_unbiased_move_labels.py tests/test_ml_local_search.py tests/test_fee_local_search.py tests/test_ml_guidance.py",
    }
    _archive_base()
    _archive_hash(
        PROPOSALS_PATH,
        COMBINED_142_DIR,
        COMBINED_142_SHA256,
        ("proposals.jsonl", "manifest.json", "REPORT.md", "feature_schema.json"),
    )
    if _sha256_file(BATCH_DIR / "proposals.jsonl") != BATCH_93001_SHA256:
        raise SystemExit("The eight-seed batch no longer matches its fingerprint.")
    base_rows = _read_jsonl(BASE_DIR / "proposals.jsonl")
    batch_rows = _read_jsonl(BATCH_DIR / "proposals.jsonl")
    if len(base_rows) != 95 or _sha256_file(BASE_DIR / "proposals.jsonl") != BASE_PROPOSALS_SHA256:
        raise SystemExit("The preserved 95-row dataset failed its fingerprint check.")
    prior_rows = []
    for row in base_rows:
        copied = dict(row)
        copied["source_batch"] = "base_95"
        prior_rows.append(copied)
    prior_rows.extend(batch_rows)
    prior_rows.sort(key=lambda row: (row["instance_id"], row["proposal_id"]))
    archived_rows = _read_jsonl(COMBINED_142_DIR / "proposals.jsonl")
    if _payload(prior_rows) != _payload(archived_rows):
        raise SystemExit("Rebuilding the 142-row dataset changed an existing row.")
    next_instances = preregistered_train_instances_93009()
    next_rows, next_labeled, next_audit = build_rows(next_instances, require_frozen_tests=False)
    by_instance = {item["instance_id"]: item for item in next_labeled}
    frames = {item["instance_id"]: item for item in next_instances}
    for row in next_rows:
        source = frames[row["instance_id"]]
        verify_row(source["frame"], int(source["capacity"]), row, float(by_instance[row["instance_id"]]["incumbent_fee"]))
    for row in next_rows:
        row["source_batch"] = "batch_93009_93048"
    next_integrity = _check_rows(next_rows)
    if next_integrity["duplicate_proposal_ids"] or next_integrity["schema_violations"]:
        raise SystemExit("The new batch failed the duplicate or feature-schema check.")
    if any(row["split"] != "train" for row in next_rows):
        raise SystemExit("A new proposal left the training split.")
    known_ids = {row["proposal_id"] for row in prior_rows}
    if known_ids.intersection(row["proposal_id"] for row in next_rows):
        raise SystemExit("A new proposal id collides with a preserved row.")
    next_payload = _payload(next_rows)
    base_manifest = json.loads((BASE_DIR / "manifest.json").read_text(encoding="utf-8"))
    prior_manifest = json.loads((COMBINED_142_DIR / "manifest.json").read_text(encoding="utf-8"))
    combined_rows = list(prior_rows)
    combined_rows.extend(next_rows)
    combined_rows.sort(key=lambda row: (row["instance_id"], row["proposal_id"]))
    combined_integrity = _check_rows(combined_rows)
    if combined_integrity["duplicate_proposal_ids"] or combined_integrity["schema_violations"]:
        raise SystemExit("The combined dataset failed the duplicate or feature-schema check.")
    base_meta = [{**item, "source_batch": "base_95"} for item in base_manifest["instances"]]
    batch_meta = [item for item in prior_manifest["instances"] if item.get("source_batch") == "batch_93001_93008"]
    next_meta = [{**_instance_meta(item), "source_batch": "batch_93009_93048"} for item in next_labeled]
    combined_audit = _audit(combined_rows, base_meta + batch_meta + next_meta)
    combined_audit.update(combined_integrity)
    combined_audit["duplicate_candidate_selections"] = sum(
        int(item.get("duplicate_candidate_selections") or 0) for item in base_meta + batch_meta + next_meta
    )
    new_ids = {item["instance_id"] for item in next_meta}
    combined_audit["new_instances_with_beneficial"] = len(new_ids.intersection(combined_audit["positive_instances"]))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "feature_columns": list(FEATURE_COLUMNS),
        "forbidden_feature_columns": list(FORBIDDEN_FEATURE_COLUMNS),
        "feature_sources": FEATURE_SOURCES,
        "generator": "python -m experiments.ml_local_search.unbiased_labels",
        "seed_policy": "Seeds 93009-93048 were assigned to train before labeling, with capacities alternating 16 and 24 vB. Earlier rows were loaded from their archived files.",
        "generator_settings": "generate_synthetic_mempool(6, seed, capacity_vb, max_depth=3, fanout=2, independent_fraction=0.4, conflict_rate=0.3, fee_low=3, fee_high=40, vsize_low=2, vsize_high=8)",
        "preregistered_train_seeds": [
            {"seed": seed, "capacity_vb": capacity, "split": "train"}
            for seed, capacity in PREREGISTERED_TRAIN_SEEDS + PREREGISTERED_TRAIN_SEEDS_93009
        ],
        "frozen_test_instances": list(FROZEN_TEST_INSTANCES),
        "max_drops": MAX_DROPS,
        "neighborhood": "Every unselected eligible head from the ancestor block, plus at most four lowest-fee capacity drops. This is wider than the live search cap of 12 heads.",
        "duplicates": "A second proposal with the same instance, move type, and candidate transaction set is counted and not written again.",
        "preserved_artifacts": preserved,
        "base_proposals_sha256": BASE_PROPOSALS_SHA256,
        "batch_93001_sha256": BATCH_93001_SHA256,
        "combined_142_sha256": COMBINED_142_SHA256,
        "batches": {
            "base_95": {"proposals": len(base_rows), "proposals_sha256": BASE_PROPOSALS_SHA256, "instances": len(base_meta)},
            "batch_93001_93008": {
                "proposals": len(batch_rows),
                "proposals_sha256": BATCH_93001_SHA256,
                "instances": len(batch_meta),
                "audit": prior_manifest["batches"]["batch_93001_93008"]["audit"],
            },
            "batch_93009_93048": {"proposals": len(next_rows), "instances": len(next_meta), "audit": next_audit},
        },
        "instances": base_meta + batch_meta + next_meta,
        "audit": combined_audit,
        "python": sys.version.split()[0],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BATCH_93009_DIR.mkdir(parents=True, exist_ok=True)
    next_manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_batch": "batch_93009_93048",
        "split": "train",
        "preregistered_train_seeds": [
            {"seed": seed, "capacity_vb": capacity, "split": "train"}
            for seed, capacity in PREREGISTERED_TRAIN_SEEDS_93009
        ],
        "generator_settings": manifest["generator_settings"],
        "feature_columns": list(FEATURE_COLUMNS),
        "forbidden_feature_columns": list(FORBIDDEN_FEATURE_COLUMNS),
        "instances": next_meta,
        "audit": next_audit,
        "integrity": next_integrity,
        "proposals_sha256": _sha256_bytes(next_payload.encode()),
    }
    (BATCH_93009_DIR / "proposals.jsonl").write_text(next_payload, encoding="utf-8")
    next_manifest["proposals_sha256"] = _sha256_file(BATCH_93009_DIR / "proposals.jsonl")
    (BATCH_93009_DIR / "manifest.json").write_text(json.dumps(next_manifest, indent=2) + "\n", encoding="utf-8")
    manifest["batches"]["batch_93009_93048"]["proposals_sha256"] = next_manifest["proposals_sha256"]
    PROPOSALS_PATH.write_text(_payload(combined_rows), encoding="utf-8")
    manifest["proposals_sha256"] = _sha256_file(PROPOSALS_PATH)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    schema_text = json.dumps({
        "schema_version": SCHEMA_VERSION,
        "available_before_validation": True,
        "columns": [
            {"name": name, "source": FEATURE_SOURCES[name]}
            for name in FEATURE_COLUMNS
        ],
        "forbidden_columns": list(FORBIDDEN_FEATURE_COLUMNS),
    }, indent=2) + "\n"
    (OUTPUT_DIR / "feature_schema.json").write_text(schema_text, encoding="utf-8")
    (BATCH_93009_DIR / "feature_schema.json").write_text(schema_text, encoding="utf-8")
    if _sha256_file(BASE_DIR / "proposals.jsonl") != BASE_PROPOSALS_SHA256:
        raise SystemExit("Writing the expanded dataset changed the archived 95-row file.")
    if _sha256_file(BATCH_DIR / "proposals.jsonl") != BATCH_93001_SHA256:
        raise SystemExit("Writing the expanded dataset changed the eight-seed batch.")
    if _sha256_file(COMBINED_142_DIR / "proposals.jsonl") != COMBINED_142_SHA256:
        raise SystemExit("Writing the expanded dataset changed the 142-row archive.")
    if _sha256_file(ROOT / "experiment_outputs" / "ml_local_search" / "labels.jsonl") != preserved["labels_sha256"]:
        raise SystemExit("The existing 33-row label file changed.")
    if _sha256_file(ROOT / "experiments" / "ml_local_search" / "artifacts" / "move_ranker.joblib") != preserved["ranker_sha256"]:
        raise SystemExit("The saved ranker changed.")
    if manifest["audit"]["split_counts"].get("test") != prior_manifest["audit"]["split_counts"].get("test"):
        raise SystemExit("The frozen test split changed.")
    if manifest["audit"]["split_counts"].get("validation") != prior_manifest["audit"]["split_counts"].get("validation"):
        raise SystemExit("The frozen validation split changed.")
    (OUTPUT_DIR / "REPORT.md").write_text(_report(manifest), encoding="utf-8")
    print(json.dumps({
        "base_proposals": len(base_rows),
        "batch_93001_proposals": len(batch_rows),
        "batch_93009_proposals": len(next_rows),
        "proposals": combined_audit["proposals"],
        "instances": combined_audit["instances"],
        "train_positive": combined_audit["train_positive"],
        "train_nonpositive_or_invalid": combined_audit["train_nonpositive_or_invalid"],
        "new_instances_with_beneficial": combined_audit["new_instances_with_beneficial"],
        "meets_minimum_for_a_later_model": combined_audit["meets_minimum_for_a_later_model"],
        "outcome_counts": combined_audit["outcome_counts"],
    }, indent=2))


def _report(manifest: dict[str, Any]) -> str:
    audit = manifest["audit"]
    outcomes = audit["outcome_counts"]
    gap = []
    if audit["instances"] < 20:
        gap.append(f"The dataset has {audit['instances']} distinct instances. The later-model gate asks for 20.")
    if audit["train_positive"] < 30:
        gap.append(f"The training split has {audit['train_positive']} positive proposals. The gate asks for 30.")
    if audit["train_nonpositive_or_invalid"] < 30:
        gap.append(f"The training split has {audit['train_nonpositive_or_invalid']} non-positive or invalid proposals. The gate asks for 30.")
    gate = "The recorded rows meet the minimum count gate for a later model. That gate is not evidence that a model would improve the search, and this collection step does not train one."
    if gap:
        added = manifest.get("batches", {}).get("batch_93009_93048", {}).get("audit", {}).get("train_positive")
        added_note = ""
        if added is not None:
            added_note = f" Seeds 93009-93048 contributed {added} beneficial training rows."
        gate = " ".join(gap) + added_note + " No rows were invented, generator settings were not changed after seeing outcomes, and no frozen test instance was moved into training. The next pre-registered training block is seeds 93049 through 93088, capacities alternating between 16 and 24 vB, using the same generator settings and assigned to train before their fees are read. Keep every current row."
    lines = [
        "# Unbiased local-search proposal labels",
        "",
        "Every proposal below was recorded before the accounting-fee filter used by the live search. The live search, the saved ranker, and the 33-row label file were not changed. No model was trained.",
        "",
        "Reproduce with `python -m experiments.ml_local_search.unbiased_labels`.",
        "",
        f"Schema `{manifest['schema_version']}`. Combined proposal file SHA-256 `{manifest['proposals_sha256']}`.",
        "",
        f"Preserved files: `base_95/proposals.jsonl` `{manifest.get('base_proposals_sha256', '')}`, `batch_93001_93008/proposals.jsonl` `{manifest.get('batch_93001_sha256', '')}`, `combined_142/proposals.jsonl` `{manifest.get('combined_142_sha256', '')}`. The new training rows are in `batch_93009_93048/`.",
        "",
        f"New instances with at least one beneficial proposal: {audit.get('new_instances_with_beneficial', 'not recorded')}. Duplicate candidate selections: {audit.get('duplicate_candidate_selections', 0)}.",
        "",
        f"Proposals: {audit['proposals']}. Distinct instances: {audit['instances']}. Instances with at least one proposal: {audit['instances_with_proposals']}.",
        "",
        "Outcome counts: " + ", ".join(f"{name} {outcomes.get(name, 0)}" for name in ("beneficial", "zero_gain", "negative_gain", "invalid", "unscorable")) + ".",
        "",
        "Move counts: " + ", ".join(f"{name} {count}" for name, count in sorted(audit["move_counts"].items())) + ".",
        "",
        "Split counts: " + ", ".join(f"{name} {audit['split_counts'].get(name, 0)}" for name in ("train", "validation", "test")) + ".",
        "",
        "Moves by split:",
        "",
    ]
    for split, moves in audit["move_by_split"].items():
        rendered = ", ".join(f"{name} {count}" for name, count in moves.items()) or "none"
        lines.append(f"- {split}: {rendered}")
    lines.extend(["", "Outcomes by split:", ""])
    for split, outcomes_for_split in audit["outcome_by_split"].items():
        rendered = ", ".join(f"{name} {count}" for name, count in outcomes_for_split.items())
        lines.append(f"- {split}: {rendered}")
    missing_positive = sorted(set(audit["nonpositive_or_invalid_instances"]) - set(audit["positive_instances"]))
    lines.extend([
        "",
        f"Instances with a beneficial proposal: {len(audit['positive_instances'])}. Instances with a zero-gain, negative, invalid, or unscorable proposal: {len(audit['nonpositive_or_invalid_instances'])}.",
        "",
        "Instances with no beneficial proposal: " + (", ".join(missing_positive) if missing_positive else "none") + ".",
        "",
        f"Unscorable proposals: {audit['unscorable']}. Reasons: {audit['unscorable_reasons'] or 'none'}.",
        "",
        f"Duplicate proposal ids: {audit.get('duplicate_proposal_ids', 0)}. Schema violations: {audit.get('schema_violations', 0)}.",
        "",
        f"Training positive proposals: {audit['train_positive']}. Training non-positive or invalid proposals: {audit['train_nonpositive_or_invalid']}.",
        "",
        f"Rows the old accounting filter would discard: {audit['accounting_filter_rejects']}. Those rows stay in the file. The filter decision is stored beside the features and is not a feature.",
        "",
        (
            f"The accounting filter would keep {audit['accounting_filter_kept']} proposals, "
            f"of which {audit['accounting_filter_kept_beneficial']} are beneficial."
        ),
        "",
        "The old 33-row file kept only proposals whose accounting fee was already higher than the ancestor block, and every one of those rows was beneficial. This file keeps capacity failures, conflict failures, equal-fee moves, and fee-decreasing moves. Sampling is still the ancestor-block neighborhood with at most four capacity drops, so it is not a uniform sample of every possible block.",
        "",
        gate,
        "",
        "Feature columns describe the incumbent, the move type, package size, capacity, and dependency context known when the proposal is assembled. `added_fee`, `added_fee_rate`, `removed_fee`, the validated fee delta, the outcome, the validation status, and the accounting-filter flag are excluded. Each feature's source is in `manifest.json`.",
        "",
        "Frozen test instances, unused for feature choices in this step: " + ", ".join(manifest["frozen_test_instances"]) + ".",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
