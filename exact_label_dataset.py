"""Exact-solution labels for small simultaneous DCK snapshots.

The label is whether a transaction is in every maximum-fee feasible subset.
That bit is unique when several subsets share the optimal fee. Solver status,
the chosen transaction ids, and the optimal fee are metadata, not features.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from dck_pathwidth import SOLVER_VERSION, select_pathwidth_exact
from synthetic_mempool import generate_synthetic_mempool

DATASET_VERSION = "exact-dck-labels-1"
FEATURE_COLUMNS = (
    "fee_rate",
    "size",
    "weight",
    "fee_per_weight",
    "pending_count",
    "fee_rank",
    "higher_fee_competitor_count",
    "fee_gap_to_pool_max",
)
LABEL_COLUMN = "in_every_optimum"
OUTPUT_DIR = Path(__file__).resolve().parent / "datasets" / "exact_dck_labels"
ENUMERATION_LIMIT = 8

# Simultaneous synthetic snapshots. found_at is identical inside an instance,
# so pool-relative ranks describe that frozen candidate set, not a later block.
_FOUND_AT = "2026-01-01T00:00:00+00:00"


def _generated_specs() -> list[dict[str, Any]]:
    specs = []
    for seed in (71001, 71002, 71003, 71004, 71005, 71006):
        specs.append({
            "instance_id": f"independent-{seed}",
            "seed": seed,
            "structure": "independent",
            "n": 6,
            "capacity": 12,
            "max_depth": 0,
            "fanout": 1,
            "independent_fraction": 1.0,
            "conflict_rate": 0.0,
        })
    for seed in (72001, 72002, 72003, 72004):
        specs.append({
            "instance_id": f"chain-{seed}",
            "seed": seed,
            "structure": "chain",
            "n": 6,
            "capacity": 14,
            "max_depth": 20,
            "fanout": 1,
            "independent_fraction": 0.0,
            "conflict_rate": 0.0,
        })
    for seed in (73001, 73002, 73003, 73004):
        specs.append({
            "instance_id": f"conflicts-{seed}",
            "seed": seed,
            "structure": "conflicts",
            "n": 6,
            "capacity": 12,
            "max_depth": 2,
            "fanout": 2,
            "independent_fraction": 0.3,
            "conflict_rate": 0.7,
        })
    return specs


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
        "weight_from_api": False,
        "found_at": _FOUND_AT,
        "input_refs": refs,
    }


def _coinbase() -> list[dict[str, Any]]:
    return [{"kind": "coinbase"}]


def _parent(txid: str, vout: int) -> dict[str, Any]:
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": False}


def _hand_instances() -> list[tuple[str, pd.DataFrame, int]]:
    tie = pd.DataFrame([
        _row("tie-a", 5, 1, _coinbase()),
        _row("tie-b", 5, 1, _coinbase()),
    ])
    tight = pd.DataFrame([
        _row("a1", 9, 4, _coinbase()),
        _row("a2", 8, 4, _coinbase()),
        _row("b1", 7, 3, _coinbase()),
        _row("b2", 6, 3, _coinbase()),
    ])
    return [("tie-equal-fee", tie, 1), ("tight-two-components", tight, 6)]


def _rejected_instances() -> list[tuple[str, pd.DataFrame, int, str]]:
    wide = [_row("hub", 1, 1, _coinbase())]
    for index in range(9):
        wide.append(_row(f"leaf{index}", 3, 1, [_parent("hub", 0)]))
    duplicate = pd.DataFrame([
        _row("same", 1, 1, _coinbase()),
        _row("same", 9, 1, _coinbase()),
    ])
    repeated = pd.DataFrame([
        _row("parent", 1, 1, _coinbase()),
        _row("child", 10, 1, [_parent("parent", 0), _parent("parent", 0)]),
    ])
    zero_fee = pd.DataFrame([
        _row("parent", 0, 1, _coinbase()),
        _row("child", 10, 1, [_parent("parent", 0)]),
    ])
    return [
        ("reject-above-layout-cutoff", pd.DataFrame(wide), 4, "expected_unsupported"),
        ("reject-duplicate-txid", duplicate, 1, "expected_duplicate_txid"),
        ("reject-repeated-outpoint", repeated, 5, "expected_repeated_outpoint"),
        ("reject-zero-fee-parent", zero_fee, 2, "expected_unreliable_fee"),
    ]


def _fingerprint(frame: pd.DataFrame) -> str:
    payload = frame.to_dict(orient="records")
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _relations(frame: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    rows = {}
    for record in frame.to_dict(orient="records"):
        txid = str(record["txid"])
        parents = []
        outpoints = []
        for ref in record.get("input_refs") or []:
            if not isinstance(ref, dict) or ref.get("kind") != "parent":
                continue
            parent = str(ref.get("txid") or "")
            vout = ref.get("vout")
            if not isinstance(vout, int) or not parent:
                continue
            outpoints.append((parent, vout))
            if parent in set(frame["txid"].astype(str)) and parent != txid:
                parents.append(parent)
        rows[txid] = {
            "fee": int(record["fee"]),
            "size": int(record["vsize_vb"]),
            "parents": parents,
            "outpoints": outpoints,
            "fee_rate": float(record["fee_rate"]),
            "weight": int(record["weight"]),
            "stored_size": int(record["size"]),
        }
    conflicts = []
    groups: dict[tuple[str, int], list[str]] = {}
    for txid, item in rows.items():
        for outpoint in item["outpoints"]:
            groups.setdefault(outpoint, []).append(txid)
    for users in groups.values():
        unique = list(dict.fromkeys(users))
        for left_index, left in enumerate(unique):
            for right in unique[left_index + 1:]:
                conflicts.append((left, right))
    return rows, conflicts


def _enumerate(rows: dict[str, dict[str, Any]], conflicts: list[tuple[str, str]], capacity: int) -> tuple[int, list[frozenset[str]]]:
    names = list(rows)
    if len(names) > ENUMERATION_LIMIT:
        raise ValueError(f"Enumeration is limited to {ENUMERATION_LIMIT} transactions.")
    best = 0
    optima: list[frozenset[str]] = [frozenset()]
    for mask in range(1 << len(names)):
        chosen = [names[index] for index in range(len(names)) if mask & (1 << index)]
        ids = set(chosen)
        if any(parent not in ids for name in chosen for parent in rows[name]["parents"]):
            continue
        if any(left in ids and right in ids for left, right in conflicts):
            continue
        seen: set[tuple[str, int]] = set()
        repeated = False
        size = 0
        fee = 0
        for name in chosen:
            fee += rows[name]["fee"]
            size += rows[name]["size"]
            for outpoint in rows[name]["outpoints"]:
                if outpoint in seen:
                    repeated = True
                seen.add(outpoint)
        if repeated or size > capacity:
            continue
        if fee > best:
            best = fee
            optima = [frozenset(ids)]
        elif fee == best:
            optima.append(frozenset(ids))
    return best, optima


def _reliable(frame: pd.DataFrame) -> Optional[str]:
    if frame["txid"].astype(str).duplicated().any():
        return "duplicate_txid"
    for record in frame.to_dict(orient="records"):
        fee = record.get("fee")
        size = record.get("vsize_vb")
        if not isinstance(fee, (int, float)) or float(fee) <= 0 or float(fee) != int(fee):
            return "unreliable_fee"
        if not isinstance(size, (int, float)) or float(size) <= 0 or float(size) != int(size):
            return "unreliable_size"
        for ref in record.get("input_refs") or []:
            if isinstance(ref, dict) and ref.get("kind") == "parent":
                vout = ref.get("vout")
                if not isinstance(vout, int):
                    return "unresolved_parent"
    return None


def _features(frame: pd.DataFrame) -> list[dict[str, Any]]:
    work = frame.drop_duplicates("txid", keep="last")
    pending = int(len(work))
    rates = work["fee_rate"].astype(float)
    gap_base = float(rates.max())
    rank = rates.rank(ascending=False, method="min")
    records = []
    for position, record in enumerate(work.to_dict(orient="records")):
        rate = float(record["fee_rate"])
        weight = int(record["weight"])
        records.append({
            "txid": str(record["txid"]),
            "fee_rate": rate,
            "size": int(record["size"]),
            "weight": weight,
            "fee_per_weight": rate / weight,
            "pending_count": pending,
            "fee_rank": float(rank.iloc[position]),
            "higher_fee_competitor_count": int(rank.iloc[position] - 1),
            "fee_gap_to_pool_max": gap_base - rate,
        })
    return records


def _accept(instance_id: str, frame: pd.DataFrame, capacity: int, provenance: dict[str, Any]) -> dict[str, Any]:
    reason = _reliable(frame)
    fingerprint = _fingerprint(frame)
    base = {"instance_id": instance_id, "fingerprint": fingerprint, "capacity_vb": capacity, **provenance}
    if reason:
        return {"accepted": False, "reason": reason, **base}
    solved = select_pathwidth_exact(frame, {"column": "vsize_vb", "unit": "vB", "limit": capacity})
    if solved.get("status") != "success" or solved.get("optimal") is not True or solved.get("exactness") != "exact":
        return {
            "accepted": False,
            "reason": f"solver_{solved.get('status')}",
            "solver_status": solved.get("status"),
            "exactness": solved.get("exactness"),
            **base,
        }
    validation = solved.get("validation") or {}
    if validation.get("status") != "pass":
        return {"accepted": False, "reason": f"validation_{validation.get('status')}", **base}
    eligible = (solved.get("eligibility") or {}).get("eligible_transactions")
    if eligible != len(frame):
        return {"accepted": False, "reason": "eligible_subset_smaller_than_snapshot", "eligible_transactions": eligible, **base}
    if len(frame) > ENUMERATION_LIMIT:
        return {"accepted": False, "reason": "too_large_to_enumerate", **base}
    rows, conflicts = _relations(frame)
    try:
        optimal_fee, optima = _enumerate(rows, conflicts, capacity)
    except ValueError as exc:
        return {"accepted": False, "reason": str(exc), **base}
    solver_ids = frozenset(solved.get("txids") or [])
    if int(solved["total_fee_satoshis"]) != int(optimal_fee) or solver_ids not in optima:
        return {
            "accepted": False,
            "reason": "enumeration_disagreement",
            "solver_fee": solved.get("total_fee_satoshis"),
            "enumerated_fee": optimal_fee,
            **base,
        }
    # F* is optimal_fee. M is the intersection of every feasible subset with that fee.
    # solver_ids is one member of that family and is not the label source.
    intersection = set(optima[0]).intersection(*optima[1:]) if optima else set()
    union = set(optima[0]).union(*optima[1:]) if optima else set()
    labeled = []
    for features in _features(frame):
        txid = features["txid"]
        labeled.append({
            "instance_id": instance_id,
            **features,
            LABEL_COLUMN: int(txid in intersection),
        })
    return {
        "accepted": True,
        "reason": None,
        "optimal_fee_satoshis": int(optimal_fee),
        "optimal_solution_count": len(optima),
        "solver_txids": sorted(solver_ids),
        "transactions_in_every_optimum": sorted(intersection),
        "transactions_in_some_optimum": sorted(union),
        "rows": labeled,
        **base,
    }


def _assign_splits(accepted: list[dict[str, Any]]) -> None:
    ordered = sorted(accepted, key=lambda item: item["instance_id"])
    count = len(ordered)
    if count < 3:
        raise ValueError("At least three accepted instances are required for a split.")
    train_end = max(1, int(count * 0.70))
    validation_end = max(train_end + 1, int(count * 0.85))
    if validation_end >= count:
        validation_end = count - 1
    for index, item in enumerate(ordered):
        if index < train_end:
            item["split"] = "train"
        elif index < validation_end:
            item["split"] = "validation"
        else:
            item["split"] = "test"
        for row in item["rows"]:
            row["split"] = item["split"]


def build_exact_label_dataset() -> dict[str, Any]:
    """Return the dataset in memory. The same seeds always rebuild the same rows."""
    accepted = []
    excluded = []
    for spec in _generated_specs():
        frame, _truth = generate_synthetic_mempool(
            spec["n"],
            spec["seed"],
            capacity_vb=spec["capacity"],
            max_depth=spec["max_depth"],
            fanout=spec["fanout"],
            independent_fraction=spec["independent_fraction"],
            conflict_rate=spec["conflict_rate"],
            fee_low=3,
            fee_high=20,
            vsize_low=2,
            vsize_high=4,
        )
        result = _accept(spec["instance_id"], frame, spec["capacity"], {
            "source": "generate_synthetic_mempool",
            "seed": spec["seed"],
            "structure": spec["structure"],
            "transactions": int(len(frame)),
        })
        (accepted if result["accepted"] else excluded).append(result)
    for instance_id, frame, capacity in _hand_instances():
        result = _accept(instance_id, frame, capacity, {
            "source": "hand_constructed",
            "seed": None,
            "structure": instance_id,
            "note": "fixed rows, not a random draw",
            "transactions": int(len(frame)),
        })
        (accepted if result["accepted"] else excluded).append(result)
    for instance_id, frame, capacity, note in _rejected_instances():
        result = _accept(instance_id, frame, capacity, {
            "source": "negative_control",
            "seed": None,
            "structure": note,
            "transactions": int(len(set(frame["txid"].astype(str)))),
        })
        if result["accepted"]:
            raise RuntimeError(f"{instance_id} was accepted; negative controls must be excluded.")
        result["control"] = note
        excluded.append(result)
    _assign_splits(accepted)
    rows = [row for item in sorted(accepted, key=lambda record: record["instance_id"]) for row in item["rows"]]
    return {
        "dataset_version": DATASET_VERSION,
        "solver_version": SOLVER_VERSION,
        "target": LABEL_COLUMN,
        "target_definition": (
            "1 when the transaction is in every maximum-fee feasible subset of its frozen instance; "
            "0 otherwise. Transactions that belong to only some optimal subsets are 0."
        ),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_note": (
            "Features are computed from the frozen instance before the label is attached. "
            "pending_count, fee_rank, higher_fee_competitor_count, and fee_gap_to_pool_max "
            "use the whole simultaneous candidate pool. They do not use confirmation time."
        ),
        "not_features": [LABEL_COLUMN, "split", "optimal_fee_satoshis", "solver_txids", "exactness"],
        "found_at": _FOUND_AT,
        "accepted_instances": len(accepted),
        "excluded_instances": len(excluded),
        "accepted": [{key: value for key, value in item.items() if key != "rows"} for item in accepted],
        "excluded": excluded,
        "rows": rows,
    }


def write_exact_label_dataset(directory: Path = OUTPUT_DIR) -> dict[str, Any]:
    dataset = build_exact_label_dataset()
    directory.mkdir(parents=True, exist_ok=True)
    rows_path = directory / "rows.jsonl"
    manifest_path = directory / "manifest.json"
    with rows_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in dataset["rows"]:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    manifest = {key: value for key, value in dataset.items() if key != "rows"}
    manifest["rows_sha256"] = hashlib.sha256(rows_path.read_bytes()).hexdigest()
    manifest["row_count"] = len(dataset["rows"])
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dataset
