"""Why ancestor fee-rate collects more satoshis than the AI selector.

Writes only experiment_outputs/ancestor_ai_revenue_gap_diagnostic/.
Does not change selectors, models, or earlier experiment files.

Prior experiment rows do not store the transaction pools, so this run
regenerates them with the same generator, sizes, plans, and seeds.
That is the same deterministic procedure, not the same in-memory frame.

tracemalloc is off. Validation is the prototype check. Fees from a failed
check are not revenue. Three seeds are not a significance test.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import _score_pool_for_ai
from candidate_validation import validate_candidate
from config import HYBRID_SCORE_COL
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate, select_dependency_ml
from hybrid_optimizer import select_hybrid_repair
from model_registry import describe_models, load_active_models
from synthetic_mempool import generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "ancestor_ai_revenue_gap_diagnostic"
PROTECTED = (
    ROOT / "experiment_outputs" / "hybrid_wallclock_scalability",
    ROOT / "experiment_outputs" / "hybrid_scalability",
    ROOT / "experiment_outputs" / "hybrid_seed_reuse_ablation",
    ROOT / "experiment_outputs" / "hybrid_repair_value_experiment",
    ROOT / "experiment_outputs" / "scalability_primary",
    ROOT / "experiment_outputs" / "hybrid_stage_profile",
    ROOT / "experiment_outputs" / "hybrid_performance_optimization",
    ROOT / "experiment_outputs" / "full_dataset_dashboard_audit",
)
CAPACITY_VB = 1_000_000
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}
SEEDS = (11001, 11002, 11003)
GENERATION_LIMIT_SECONDS = 1200.0
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "shallow", "max_depth": 2, "fanout": 4, "independent_fraction": 0.7, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "fanout", "max_depth": 3, "fanout": 8, "independent_fraction": 0.1, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)
SIZES = (20_000, 100_000)


def refuse_protected(path: Path) -> None:
    resolved = path.resolve()
    for protected in PROTECTED:
        if resolved == protected.resolve():
            raise RuntimeError(f"Refusing to write the protected directory {protected}.")
    if resolved.name != "ancestor_ai_revenue_gap_diagnostic":
        raise RuntimeError(f"Unexpected output directory {resolved}.")


def valid_fee(validation: dict | None) -> float | None:
    if not validation or validation.get("status") not in {"pass", "empty"}:
        return None
    if not validation.get("total_fee_reliable"):
        return None
    fee = validation.get("total_fee_satoshis")
    return None if fee is None else float(fee)


def percentage_change(new: float | None, base: float | None) -> float | None:
    if new is None or base is None or base == 0:
        return None
    return 100.0 * (float(new) - float(base)) / float(base)


def _median(values: list[float]) -> float | None:
    return None if not values else float(statistics.median(values))


def selection_difference(
    left_ids: list[str],
    right_ids: list[str],
    fee_of: dict[str, float],
    size_of: dict[str, float],
    has_parent: dict[str, bool],
    in_conflict: set[str],
) -> dict:
    """Compare two validated selections by transaction id.

    Summing fees on the exclusive sets equals the block-fee gap when every
    selected transaction contributes its own fee once. It does not explain
    which ancestor packages or conflicts made those transactions feasible.
    """
    left = set(left_ids)
    right = set(right_ids)
    both = left & right
    only_left = left - right
    only_right = right - left

    def pack(ids: set[str]) -> dict:
        fees = []
        sizes = []
        rates = []
        parents = 0
        conflicts = 0
        for txid in ids:
            fee = float(fee_of.get(txid, 0.0))
            size = float(size_of.get(txid, 0.0))
            fees.append(fee)
            sizes.append(size)
            if size > 0:
                rates.append(fee / size)
            if has_parent.get(txid):
                parents += 1
            if txid in in_conflict:
                conflicts += 1
        return {
            "count": len(ids),
            "fee_satoshis": float(sum(fees)),
            "vsize": float(sum(sizes)),
            "median_fee_per_vbyte": _median(rates),
            "with_in_snapshot_parent": parents,
            "in_conflict_group": conflicts,
        }

    left_fee = pack(left)["fee_satoshis"]
    right_fee = pack(right)["fee_satoshis"]
    exclusive_gap = pack(only_left)["fee_satoshis"] - pack(only_right)["fee_satoshis"]
    return {
        "both": pack(both),
        "only_left": pack(only_left),
        "only_right": pack(only_right),
        "block_fee_gap_satoshis": left_fee - right_fee,
        "exclusive_fee_gap_satoshis": exclusive_gap,
        "exclusive_gap_matches_block_gap": abs((left_fee - right_fee) - exclusive_gap) <= 1e-6,
    }


def _stat(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"count": len(values), "median": statistics.median(values), "minimum": min(values), "maximum": max(values)}


def summarize(rows: list[dict]) -> dict:
    completed = [row for row in rows if row.get("status") == "completed"]
    comparable = []
    for row in completed:
        fee = ((row.get("candidates") or {}).get("ancestor_fee_rate") or {}).get("total_fee_satoshis")
        ai = ((row.get("candidates") or {}).get("ai_seed") or {}).get("total_fee_satoshis")
        hybrid = ((row.get("candidates") or {}).get("hybrid_repair") or {}).get("total_fee_satoshis")
        diff = (row.get("fee_rate_vs_ai") or {})
        comparable.append({
            "plan": row.get("plan"),
            "n": row.get("n"),
            "fee": fee,
            "ai": ai,
            "hybrid": hybrid,
            "gap": None if fee is None or ai is None else fee - ai,
            "gap_pct": percentage_change(ai, fee),
            "hybrid_gap": None if fee is None or hybrid is None else hybrid - fee,
            "both": (diff.get("both") or {}).get("count"),
            "only_fee": (diff.get("only_ancestor_fee_rate") or {}).get("count"),
            "only_ai": (diff.get("only_ai") or {}).get("count"),
            "only_fee_rate": (diff.get("only_ancestor_fee_rate") or {}).get("median_fee_per_vbyte"),
            "only_ai_rate": (diff.get("only_ai") or {}).get("median_fee_per_vbyte"),
            "only_fee_parents": (diff.get("only_ancestor_fee_rate") or {}).get("with_in_snapshot_parent"),
            "only_ai_parents": (diff.get("only_ai") or {}).get("with_in_snapshot_parent"),
            "only_fee_conflicts": (diff.get("only_ancestor_fee_rate") or {}).get("in_conflict_group"),
            "only_ai_conflicts": (diff.get("only_ai") or {}).get("in_conflict_group"),
            "matched": diff.get("exclusive_gap_matches_block_gap"),
            "fee_util": ((row.get("candidates") or {}).get("ancestor_fee_rate") or {}).get("capacity_utilization"),
            "ai_util": ((row.get("candidates") or {}).get("ai_seed") or {}).get("capacity_utilization"),
        })
    both_fees = [item for item in comparable if item["gap"] is not None]
    groups = []
    seen = []
    for item in comparable:
        key = (item["plan"], item["n"])
        if key not in seen:
            seen.append(key)
    for plan, size in seen:
        group = [item for item in comparable if item["plan"] == plan and item["n"] == size]
        gaps = [item["gap"] for item in group if item["gap"] is not None]
        pcts = [item["gap_pct"] for item in group if item["gap_pct"] is not None]
        groups.append({
            "plan": plan,
            "n": size,
            "cells": len(group),
            "ai_below_fee_rate": sum(item["gap"] is not None and item["gap"] > 1e-6 for item in group),
            "fee_gap_satoshis": _stat(gaps),
            "ai_versus_fee_rate_percent": _stat(pcts),
            "overlap_count": _stat([item["both"] for item in group if item["both"] is not None]),
            "only_fee_rate_count": _stat([item["only_fee"] for item in group if item["only_fee"] is not None]),
            "only_ai_count": _stat([item["only_ai"] for item in group if item["only_ai"] is not None]),
            "only_fee_rate_median_sat_per_vb": _stat([item["only_fee_rate"] for item in group if item["only_fee_rate"] is not None]),
            "only_ai_median_sat_per_vb": _stat([item["only_ai_rate"] for item in group if item["only_ai_rate"] is not None]),
            "only_fee_rate_with_parent": _stat([item["only_fee_parents"] for item in group if item["only_fee_parents"] is not None]),
            "only_ai_with_parent": _stat([item["only_ai_parents"] for item in group if item["only_ai_parents"] is not None]),
            "only_fee_rate_in_conflict": _stat([item["only_fee_conflicts"] for item in group if item["only_fee_conflicts"] is not None]),
            "only_ai_in_conflict": _stat([item["only_ai_conflicts"] for item in group if item["only_ai_conflicts"] is not None]),
            "exclusive_gap_matches_block_gap": sum(bool(item["matched"]) for item in group),
            "fee_rate_utilization": _stat([item["fee_util"] for item in group if item["fee_util"] is not None]),
            "ai_utilization": _stat([item["ai_util"] for item in group if item["ai_util"] is not None]),
        })
    return {
        "completed": len(completed),
        "failed": sum(row.get("status") == "failed" for row in rows),
        "skipped": sum(row.get("status") == "skipped" for row in rows),
        "rows": len(rows),
        "revenue_compared": len(both_fees),
        "ai_below_fee_rate": sum(item["gap"] > 1e-6 for item in both_fees),
        "ai_tied_fee_rate": sum(abs(item["gap"]) <= 1e-6 for item in both_fees),
        "ai_above_fee_rate": sum(item["gap"] < -1e-6 for item in both_fees),
        "fee_gap_satoshis": _stat([item["gap"] for item in both_fees]),
        "ai_versus_fee_rate_percent": _stat([item["gap_pct"] for item in both_fees if item["gap_pct"] is not None]),
        "hybrid_below_fee_rate": sum(item["hybrid_gap"] is not None and item["hybrid_gap"] < -1e-6 for item in comparable),
        "exclusive_gap_matches_block_gap": sum(bool(item["matched"]) for item in comparable),
        "groups": groups,
    }


def _versions() -> dict[str, str]:
    found = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "pandas", "xgboost", "scikit-learn"):
        try:
            found[name] = version(name)
        except Exception:
            found[name] = "unavailable"
    return found


def _scores(frame, ranker, features, calibrator) -> tuple[dict[str, float], float]:
    started = perf_counter()
    scored = _score_pool_for_ai(frame, ranker, features, calibrator, economic_mode=True)
    elapsed = perf_counter() - started
    scores: dict[str, float] = {}
    if "txid" in scored.columns and HYBRID_SCORE_COL in scored.columns:
        for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist()):
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if txid and number == number:
                scores[txid] = number
    return scores, elapsed


def _checked(name: str, result: dict | None, error: str | None, frame, graph, call_seconds: float) -> dict:
    validation = None
    txids: list[str] = []
    if result is not None and not error:
        txids = [str(txid) for txid in result.get("txids") or []]
        validation = validate_candidate(frame, txids, CAPACITY, graph)
    fee = valid_fee(validation)
    valid = validation is not None and validation.get("status") in {"pass", "empty"}
    size = validation.get("total_size") if valid else None
    runtime = (result or {}).get("runtime") or {}
    return {
        "name": name,
        "error": error,
        "optimal": False if result is None else result.get("optimal"),
        "validation_status": None if validation is None else validation.get("status"),
        "consensus_validation": None if validation is None else validation.get("consensus_validation"),
        "order_violation_count": None if validation is None else len(validation.get("order_violations") or []),
        "conflict_count": None if validation is None else len(validation.get("conflicts") or []),
        "total_fee_satoshis": fee,
        "tx_count": len(txids) if valid else None,
        "txids": txids if valid else [],
        "total_size": size,
        "capacity_utilization": None if size is None else float(size) / CAPACITY_VB,
        "call_seconds": call_seconds,
        "selection_seconds": runtime.get("selection_seconds"),
    }


def _indexes(frame, graph) -> tuple[dict[str, float], dict[str, float], dict[str, bool], set[str]]:
    fee_of: dict[str, float] = {}
    size_of: dict[str, float] = {}
    if "txid" in frame.columns:
        fees = frame["fee"].tolist() if "fee" in frame.columns else [0] * len(frame)
        sizes = frame["vsize_vb"].tolist() if "vsize_vb" in frame.columns else [0] * len(frame)
        for txid, fee, size in zip(frame["txid"].astype(str).tolist(), fees, sizes):
            try:
                fee_of[txid] = float(fee)
            except (TypeError, ValueError):
                fee_of[txid] = 0.0
            try:
                size_of[txid] = float(size)
            except (TypeError, ValueError):
                size_of[txid] = 0.0
    has_parent = {}
    for node in graph.get("nodes") or []:
        txid = str(node.get("txid"))
        has_parent[txid] = any((parent.get("role") == "in_snapshot") for parent in (node.get("parents") or []))
    conflicted: set[str] = set()
    for group in graph.get("conflicts") or []:
        conflicted.update(str(txid) for txid in group.get("txids") or [])
    return fee_of, size_of, has_parent, conflicted


def _done(path: Path) -> set[tuple]:
    found = set()
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") in {"completed", "failed", "skipped"}:
            found.add((row.get("plan"), row.get("n"), row.get("seed")))
    return found


def _cell(plan, size, seed, ranker, calibrator, features, model) -> dict:
    load_started = perf_counter()
    frame, _truth = generate_synthetic_mempool(
        size, seed, capacity_vb=CAPACITY_VB,
        max_depth=plan["max_depth"], fanout=plan["fanout"],
        independent_fraction=plan["independent_fraction"], conflict_rate=plan["conflict_rate"],
    )
    load_seconds = perf_counter() - load_started
    if load_seconds > GENERATION_LIMIT_SECONDS:
        return {"plan": plan["name"], "n": size, "seed": seed, "status": "skipped", "skip_reason": f"Generation took {load_seconds:.1f}s.", "load_seconds": load_seconds}
    graph_started = perf_counter()
    graph = build_dependency_graph(frame)
    graph_seconds = perf_counter() - graph_started
    scores, score_seconds = _scores(frame, ranker, features, calibrator)
    fee_started = perf_counter()
    try:
        fee_result = select_dependency_fee_rate(frame, CAPACITY, graph=graph, trace_memory=False)
        fee_error = None
    except Exception as exc:
        fee_result, fee_error = None, str(exc)
    fee_call = perf_counter() - fee_started
    ai_started = perf_counter()
    try:
        ai_result = select_dependency_ml(frame, CAPACITY, scores, model=model, graph=graph, trace_memory=False)
        ai_error = None
    except Exception as exc:
        ai_result, ai_error = None, str(exc)
    ai_call = perf_counter() - ai_started
    ai_checked = _checked("ai_seed", ai_result, ai_error, frame, graph, ai_call)
    fee_checked = _checked("ancestor_fee_rate", fee_result, fee_error, frame, graph, fee_call)
    ai_ids = ai_checked["txids"] if ai_checked["validation_status"] in {"pass", "empty"} else []
    hybrid_error = None
    hybrid_result = None
    hybrid_call = 0.0
    if not ai_ids:
        hybrid_error = "AI seed did not validate."
    else:
        started = perf_counter()
        try:
            hybrid_result = select_hybrid_repair(
                frame, CAPACITY, scores, model=model, graph=graph,
                seed_txids=ai_ids, engine="cached", adaptive=size >= 20_000, trace_memory=False,
            )
        except Exception as exc:
            hybrid_error = str(exc)
        hybrid_call = perf_counter() - started
    hybrid_checked = _checked("hybrid_repair", hybrid_result, hybrid_error, frame, graph, hybrid_call)
    fee_of, size_of, has_parent, conflicted = _indexes(frame, graph)
    difference = None
    if fee_checked["total_fee_satoshis"] is not None and ai_checked["total_fee_satoshis"] is not None:
        difference = selection_difference(fee_checked["txids"], ai_checked["txids"], fee_of, size_of, has_parent, conflicted)
        difference["only_ancestor_fee_rate"] = difference.pop("only_left")
        difference["only_ai"] = difference.pop("only_right")
    for candidate in (fee_checked, ai_checked, hybrid_checked):
        candidate.pop("txids", None)
    status = "failed" if fee_error or ai_error or hybrid_error else "completed"
    return {
        "plan": plan["name"],
        "n": size,
        "seed": seed,
        "capacity_vb": CAPACITY_VB,
        "status": status,
        "measurement": "wall_clock",
        "trace_memory": False,
        "input_note": "Regenerated with generate_synthetic_mempool. Earlier rows do not store pools.",
        "load_seconds": load_seconds,
        "graph_seconds": graph_seconds,
        "score_seconds": score_seconds,
        "workflow_seconds": score_seconds + fee_call + ai_call + hybrid_call,
        "candidates": {"ancestor_fee_rate": fee_checked, "ai_seed": ai_checked, "hybrid_repair": hybrid_checked},
        "fee_rate_vs_ai": difference,
        "hybrid_seed_reused": None if hybrid_result is None else hybrid_result.get("seed_source") == "provided_ai_selection",
        "ai_below_fee_rate_satoshis": None if fee_checked["total_fee_satoshis"] is None or ai_checked["total_fee_satoshis"] is None else fee_checked["total_fee_satoshis"] - ai_checked["total_fee_satoshis"],
        "ai_versus_fee_rate_percent": percentage_change(ai_checked["total_fee_satoshis"], fee_checked["total_fee_satoshis"]),
    }


def _report(summary: dict) -> str:
    gap = summary.get("fee_gap_satoshis") or {}
    pct = summary.get("ai_versus_fee_rate_percent") or {}
    lines = [
        "# Ancestor fee-rate versus AI revenue gap",
        "",
        "Prototype validation only. Capacity is 1,000,000 experimental vbytes. Hybrid is not optimal. Synthetic pools are not live Bitcoin traffic. Three seeds are not a significance test.",
        "",
        "Earlier experiment files do not contain the transaction pools. Cells were regenerated with `generate_synthetic_mempool` using the same plans, sizes, seeds, and capacity. They are not a replay of a saved frame.",
        "",
        f"Completed {summary['completed']}, failed {summary['failed']}, skipped {summary['skipped']}. Revenue comparisons: {summary['revenue_compared']}.",
        f"AI below ancestor fee-rate: {summary['ai_below_fee_rate']}. Tied: {summary['ai_tied_fee_rate']}. AI above: {summary['ai_above_fee_rate']}.",
        f"Fee-rate minus AI satoshis: median {gap.get('median')}, min {gap.get('minimum')}, max {gap.get('maximum')}.",
        f"AI as a percent of the fee-rate change: median {pct.get('median')}, min {pct.get('minimum')}, max {pct.get('maximum')}.",
        f"Hybrid below fee-rate: {summary['hybrid_below_fee_rate']}. Exclusive-fee identity held on {summary['exclusive_gap_matches_block_gap']} compared cells.",
        "",
        "The block-fee gap equals the sum of fees on fee-rate-only transactions minus the sum on AI-only transactions when both candidates are valid. That identity does not say why one selector could take a transaction the other did not. Ancestor closures and conflicts decide feasibility.",
        "",
        "## By structure and size",
        "",
    ]
    for group in summary.get("groups") or []:
        lines.append(
            f"- {group['plan']} n={group['n']}: AI below fee-rate in {group['ai_below_fee_rate']}/{group['cells']}, "
            f"gap satoshis {group['fee_gap_satoshis']}, percent {group['ai_versus_fee_rate_percent']}, "
            f"overlap {group['overlap_count']}, only fee-rate {group['only_fee_rate_count']}, only AI {group['only_ai_count']}, "
            f"median sat/vB only fee-rate {group['only_fee_rate_median_sat_per_vb']}, only AI {group['only_ai_median_sat_per_vb']}."
        )
    lines.extend([
        "",
        "## Code-backed mechanism",
        "",
        "Both selectors call `_greedy` in `dependency_selector.py`. Closure size, incremental fee subtraction, conflict checks, capacity, and lexicographic tie-break are shared. Fee-rate sets the package numerator to incremental satoshis. AI sets it to the sum of `final_score` divided by incremental size (`select_dependency_ml`). `final_score` is a hybrid rank signal from `block_builder._score_pool_for_ai` and `scoring.py`. It is not a satoshi fee.",
        "",
        "A lower AI block fee is the expected result when high hybrid scores are not the same ordering as ancestor satoshis per vbyte. It is not, by itself, evidence that the ranker failed to predict its training target.",
        "",
        "## Recommendation",
        "",
        "Keep the current algorithms and document the trade-off. The measured gap is the ancestor-fee ordering versus the hybrid-score ordering on the same packages. A separate experiment would be required before changing the AI numerator, and that experiment would need a stated fee target rather than a change made inside this diagnostic.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    refuse_protected(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sink = OUTPUT / "rows.jsonl"
    done = _done(sink)
    _regressor, ranker, calibrator, features = load_active_models()
    model = describe_models()
    warmup, _truth = generate_synthetic_mempool(400, SEEDS[0], capacity_vb=CAPACITY_VB, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)
    select_dependency_fee_rate(warmup, CAPACITY, trace_memory=False)
    for size in SIZES:
        for plan in PLANS:
            for seed in SEEDS:
                if (plan["name"], size, seed) in done:
                    continue
                print(f"cell {plan['name']} n={size} seed={seed}", flush=True)
                try:
                    row = _cell(plan, size, seed, ranker, calibrator, features, model)
                except Exception as exc:
                    row = {"plan": plan["name"], "n": size, "seed": seed, "status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
                with sink.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                diff = row.get("fee_rate_vs_ai") or {}
                only_fee = (diff.get("only_ancestor_fee_rate") or {}).get("median_fee_per_vbyte")
                only_ai = (diff.get("only_ai") or {}).get("median_fee_per_vbyte")
                print(f"  {row.get('status')} gap={row.get('ai_below_fee_rate_satoshis')} only_fee_rate={only_fee} only_ai_rate={only_ai}", flush=True)
    rows = [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = summarize(rows)
    summary.update({
        "experiment": "ancestor_ai_revenue_gap_diagnostic",
        "versions": _versions(),
        "expected": len(PLANS) * len(SIZES) * len(SEEDS),
        "trace_memory": False,
        "capacity_vb": CAPACITY_VB,
        "input_reuse": "Not possible. Previous rows do not store transaction pools. Regeneration uses the same generator arguments.",
        "not_consensus_validation": True,
        "not_a_significance_test": True,
    })
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT / "REPORT.md").write_text(_report(summary), encoding="utf-8")
    print(f"completed {summary['completed']} failed {summary['failed']} skipped {summary['skipped']} / {summary['expected']}")


if __name__ == "__main__":
    main()
