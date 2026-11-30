"""Audit the dashboard full-dataset run without changing builders or saved experiments.

Reads the append-only research-run files for snapshot 10dcb8a6769846e8a3ea71a1f913f24a
and checks fees, miner overlap, and the common validator. Writes a new directory.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SNAPSHOT = "10dcb8a6769846e8a3ea71a1f913f24a"
RUNS = {
    "miner": "2b18b9b597da49aba0a135cdb59c4f0a",
    "optimize": "3bdd349f957a49d68a973756e4c7f990",
    "dependency_ml": "e22e7b99d50549e68139c453fc30f819",
    "dependency_fee": "4dede06afb7347a39d5551377ebd75bd",
}
OUT = ROOT / "experiment_outputs" / "full_dataset_dashboard_audit"


def _load_run(run_id: str) -> dict:
    path = ROOT / "experiment_outputs" / "research_runs" / f"{run_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _summary_rows() -> list[dict]:
    path = ROOT / "experiment_outputs" / "research_runs" / "runs.jsonl"
    wanted = set(RUNS.values())
    found = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("run_id") in wanted:
            found.append(row)
    return found


def _txids(detail: dict) -> list[str]:
    return [str(item) for item in detail.get("txids") or []]


def _decision_stats(detail: dict) -> dict:
    reasons = Counter()
    outcomes = Counter()
    package_fee = Counter()
    package_size = Counter()
    package_count = Counter()
    package_tx_count = Counter()
    seen_package = set()
    for item in detail.get("decisions") or []:
        outcome = str(item.get("outcome") or "")
        reason = str(item.get("reason") or "")
        outcomes[outcome] += 1
        reasons[f"{outcome}:{reason}"] += 1
        fee = item.get("package_fee_satoshis")
        size = item.get("package_size")
        if fee is None or size is None:
            continue
        key = (reason, tuple(item.get("package_txids") or []))
        if key in seen_package:
            continue
        seen_package.add(key)
        package_fee[reason] += float(fee)
        package_size[reason] += float(size)
        package_count[reason] += 1
        package_tx_count[reason] += len(item.get("package_txids") or [])
    return {
        "decision_count": sum(outcomes.values()),
        "outcomes": dict(outcomes),
        "reasons": dict(reasons),
        "unique_package_fee_satoshis": dict(package_fee),
        "unique_package_size": dict(package_size),
        "unique_package_count": dict(package_count),
        "unique_package_txid_slots": dict(package_tx_count),
    }


def _validation_brief(validation: dict | None) -> dict:
    if not isinstance(validation, dict):
        return {}
    violations = validation.get("order_violations") or []
    missing_parent = sum(1 for item in violations if item.get("missing"))
    wrong_order = len(violations) - missing_parent
    conflicts = validation.get("conflicts") or []
    return {
        "status": validation.get("status"),
        "consensus_validation": validation.get("consensus_validation"),
        "duplicate_count": validation.get("duplicate_count"),
        "missing_from_snapshot_count": len(validation.get("missing_from_snapshot") or []),
        "order_violation_count": len(violations),
        "missing_in_snapshot_parent_count": missing_parent,
        "parent_after_child_count": wrong_order,
        "unique_txs_with_order_violation": len({item.get("txid") for item in violations}),
        "conflict_count": len(conflicts),
        "unique_txs_in_conflicts": len({txid for item in conflicts for txid in item.get("txids") or []}),
        "conflict_free": validation.get("conflict_free"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "within_capacity": validation.get("within_capacity"),
        "ancestor_inclusion_rate": validation.get("ancestor_inclusion_rate"),
        "total_fee_satoshis": validation.get("total_fee_satoshis"),
        "total_size": validation.get("total_size"),
        "size_reliable": validation.get("size_reliable"),
        "total_fee_reliable": validation.get("total_fee_reliable"),
        "undetermined_count": len(validation.get("undetermined_dependency_txids") or []),
        "capacity_limit": validation.get("capacity_limit"),
        "capacity_unit": validation.get("capacity_unit"),
    }


def _fee_size(frame_maps: dict, txids: list[str]) -> dict:
    fees = frame_maps["fee"]
    sizes = frame_maps["size"]
    missing = [txid for txid in txids if txid not in fees]
    unique = list(dict.fromkeys(txids))
    fee = sum(fees[txid] for txid in unique if txid in fees)
    size = sum(sizes[txid] for txid in unique if txid in sizes)
    return {
        "listed": len(txids),
        "unique": len(unique),
        "duplicate_listings": len(txids) - len(unique),
        "missing_from_frame": len(missing),
        "fee_satoshis": fee,
        "vsize_vb": size,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {row["builder"]: row for row in _summary_rows()}
    details = {}
    briefs = {}
    txid_sets = {}
    for name, run_id in RUNS.items():
        detail = _load_run(run_id)
        txids = _txids(detail)
        txid_sets[name] = txids
        briefs[name] = {
            "run_id": run_id,
            "source_file": f"experiment_outputs/research_runs/{run_id}.json",
            "summary": summaries.get(name),
            "saved_validation": _validation_brief(detail.get("validation")),
            "decision_stats": _decision_stats(detail) if name != "miner" else None,
        }
        del detail
        print(name, "txids", len(txids), flush=True)

    from comparison_cycle import resolve_capacity
    from dataset_import import load_snapshot_frame

    started = time.perf_counter()
    frame, summary = load_snapshot_frame(limit=None)
    frame, capacity = resolve_capacity(frame, 1_000_000)
    print("frame", len(frame), "seconds", round(time.perf_counter() - started, 3), flush=True)
    fees = {}
    sizes = {}
    rates = {}
    duplicate_txids = int(frame["txid"].astype(str).duplicated().sum()) if "txid" in frame.columns else None
    for record in frame.loc[:, ["txid", "fee", "vsize_vb", "fee_rate"]].to_dict(orient="records"):
        txid = str(record["txid"])
        fees[txid] = float(record["fee"])
        sizes[txid] = float(record["vsize_vb"])
        rates[txid] = float(record["fee_rate"])
    maps = {"fee": fees, "size": sizes}

    recomputed = {name: _fee_size(maps, txids) for name, txids in txid_sets.items()}

    from block_builder import build_miner_block

    miner_started = time.perf_counter()
    miner_frame = build_miner_block(frame, size_col="vsize_vb", block_size_limit=1_000_000)
    miner_recomputed = [str(value) for value in miner_frame["txid"].tolist()]
    miner_match = miner_recomputed == txid_sets["miner"]
    print("miner recompute", len(miner_recomputed), "match", miner_match, "seconds", round(time.perf_counter() - miner_started, 3), flush=True)

    miner_set = set(txid_sets["miner"])
    opt = txid_sets["optimize"]
    opt_set = set(opt)
    ancestor = set(txid_sets["dependency_fee"])
    ai = set(txid_sets["dependency_ml"])
    kept = [txid for txid in txid_sets["miner"] if txid in opt_set]
    removed = [txid for txid in txid_sets["miner"] if txid not in opt_set]
    added = [txid for txid in opt if txid not in miner_set]

    def group(txids: list[str]) -> dict:
        stats = _fee_size(maps, txids)
        positive = [rates[txid] for txid in txids if txid in rates and rates[txid] > 0]
        stats["median_fee_rate_sat_per_vb"] = None if not positive else sorted(positive)[len(positive) // 2]
        return stats

    only_ancestor = [txid for txid in txid_sets["dependency_fee"] if txid not in opt_set]
    only_opt = [txid for txid in opt if txid not in ancestor]
    both = [txid for txid in opt if txid in ancestor]

    from candidate_validation import validate_candidate
    from dependency_graph import build_dependency_graph

    graph_started = time.perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = time.perf_counter() - graph_started
    print("graph", round(graph_seconds, 3), flush=True)
    fresh_validation = {}
    for name, txids in txid_sets.items():
        check_started = time.perf_counter()
        result = validate_candidate(frame, txids, capacity, graph)
        fresh_validation[name] = _validation_brief(result)
        fresh_validation[name]["validator_seconds"] = round(time.perf_counter() - check_started, 3)
        print(name, fresh_validation[name]["status"], fresh_validation[name]["validator_seconds"], flush=True)

    conflict_txids = set()
    order_txids = set()
    miner_validation = json.loads(
        (ROOT / "experiment_outputs" / "research_runs" / f"{RUNS['miner']}.json").read_text(encoding="utf-8")
    ).get("validation") or {}
    for item in miner_validation.get("conflicts") or []:
        conflict_txids.update(str(txid) for txid in item.get("txids") or [])
    for item in miner_validation.get("order_violations") or []:
        order_txids.add(str(item.get("txid")))
    removed_set = set(removed)
    kept_set = set(kept)

    server = None
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/snapshots", timeout=10) as response:
            server = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        server = {"error": str(exc)}

    report = {
        "label": "Dashboard full-dataset audit. Original research_runs files were not modified.",
        "snapshot_id": SNAPSHOT,
        "dataset_summary": {
            "loaded_transactions": int(len(frame)),
            "full_dataset": summary.get("full_dataset"),
            "database_row_count": summary.get("database_row_count") or summary.get("imported_transactions"),
            "scope": summary.get("scope"),
            "entry_time_min": summary.get("entry_time_min"),
            "entry_time_max": summary.get("entry_time_max"),
            "duplicate_txid_rows": duplicate_txids,
        },
        "capacity": capacity,
        "run_ids": RUNS,
        "builders": briefs,
        "recomputed_from_frame": recomputed,
        "miner_recompute_matches_saved_txids": miner_match,
        "miner_recompute_count": len(miner_recomputed),
        "optimized_versus_miner": {
            "kept": group(kept),
            "removed": group(removed),
            "added": group(added),
            "kept_and_in_conflict": group([txid for txid in kept if txid in conflict_txids]),
            "removed_and_in_conflict": group([txid for txid in removed if txid in conflict_txids]),
            "kept_with_order_violation": group([txid for txid in kept if txid in order_txids]),
            "removed_with_order_violation": group([txid for txid in removed if txid in order_txids]),
        },
        "optimized_versus_ancestor_fee_rate": {
            "shared": group(both),
            "ancestor_only": group(only_ancestor),
            "optimized_only": group(only_opt),
            "shared_count": len(both),
            "ancestor_count": len(ancestor),
            "optimized_count": len(opt_set),
            "ai_count": len(ai),
            "ai_overlap_with_ancestor": len(ai & ancestor),
            "ai_overlap_with_optimized": len(ai & opt_set),
        },
        "fresh_validation": fresh_validation,
        "graph_build_seconds": round(graph_seconds, 3),
        "server_snapshots": server,
        "txid_sha256": {},
    }
    import hashlib

    for name, txids in txid_sets.items():
        digest = hashlib.sha256("\n".join(txids).encode("utf-8")).hexdigest()
        report["txid_sha256"][name] = digest
        (OUT / f"{name}_txids.txt").write_text("\n".join(txids) + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("wrote", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
