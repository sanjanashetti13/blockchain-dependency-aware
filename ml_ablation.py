"""Controlled ablation of the learned rank term in AI Block.

The production selector is called as-is. Full AI uses the production hybrid
weights. The no-ML arm is the same call with learned_ranking=False, which
sets only the rank weight to zero. Ancestor fee-rate is the existing
dependency-aware baseline. Miner is recorded as a reference and its raw fee
is not treated as revenue when the candidate is invalid.

This grid is a synthetic controlled workload. It is not the 2021 log and not
the Sipa dump.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block, build_miner_block
from candidate_validation import validate_candidate
from dependency_selector import select_dependency_fee_rate
from synthetic_mempool import STRUCTURES, generate_synthetic_mempool

OUTPUT = ROOT / "experiment_outputs" / "ml_ablation"
CAPACITY_VB = 50_000
POOL_SIZE = 400
SEEDS = (11001, 11002)
PLANS = ("independent", "shallow", "conflicts")
TIMING_REPEATS = 3


def _git() -> dict[str, Any]:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"revision": None, "dirty": None, "error": str(exc)}
    return {"revision": revision, "dirty": bool(status.strip()), "error": None}


def _fingerprint(frame) -> str:
    rows = frame.loc[:, [column for column in ("txid", "fee", "vsize_vb", "input_refs") if column in frame.columns]]
    payload = rows.to_json(orient="records", date_format="iso").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _metrics(name: str, raw: dict[str, Any] | None, error: str | None = None) -> dict[str, Any]:
    if raw is None:
        return {"algorithm": name, "status": "failed", "error": error}
    validation = raw.get("validation") or {}
    runtime = raw.get("runtime") or {}
    valid = validation.get("status") in {"pass", "empty"} and raw.get("status") == "success"
    fee = _finite(raw.get("total_fee_satoshis")) if raw.get("total_fee_reliable") else None
    size = _finite(raw.get("total_size") if raw.get("total_size") is not None else validation.get("total_size"))
    tx_count = len(raw.get("txids") or [])
    selection = _finite(runtime.get("selection_seconds"))
    total = _finite(runtime.get("total_seconds"))
    return {
        "algorithm": name,
        "status": raw.get("status"),
        "error": raw.get("error") or error,
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "within_capacity": validation.get("within_capacity"),
        "order_violation_count": (
            len(validation["order_violations"]) if isinstance(validation.get("order_violations"), list) else None
        ),
        "missing_ancestor_count": (
            sum(1 for row in validation["order_violations"] if isinstance(row, dict) and row.get("missing"))
            if isinstance(validation.get("order_violations"), list) else None
        ),
        "conflict_count": len(validation["conflicts"]) if isinstance(validation.get("conflicts"), list) else None,
        "valid_fee_satoshis": fee if valid else None,
        "attempted_raw_fee_satoshis": _finite(validation.get("total_fee_satoshis")),
        "fee_is_valid_revenue": bool(valid and fee is not None),
        "tx_count": tx_count,
        "total_size": size,
        "capacity_utilization": None if size is None else size / CAPACITY_VB,
        "average_fee_rate_sat_per_vb": None if not valid or fee is None or size is None or size <= 0 else fee / size,
        "selection_seconds": selection,
        "total_seconds": total,
        "score_seconds": _finite(runtime.get("score_seconds")),
        "graph_seconds": _finite(runtime.get("graph_seconds")),
        "validation_seconds": _finite(runtime.get("validation_seconds")),
        "selection_throughput_tx_per_s": None if selection is None or selection <= 0 else tx_count / selection,
        "end_to_end_throughput_tx_per_s": None if total is None or total <= 0 else tx_count / total,
        "peak_traced_bytes": runtime.get("peak_memory_bytes"),
        "txids": list(raw.get("txids") or []),
        "ablation": raw.get("ablation"),
        "policy": raw.get("policy"),
    }


def _median(values: list[float]) -> float | None:
    clean = sorted(value for value in values if value is not None)
    if not clean:
        return None
    mid = len(clean) // 2
    if len(clean) % 2:
        return clean[mid]
    return (clean[mid - 1] + clean[mid]) / 2


def _percent(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline == 0:
        return None
    return (value - baseline) / baseline * 100.0


def _ratio(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline == 0:
        return None
    return value / baseline


def summarize_cell(record: dict[str, Any]) -> dict[str, Any]:
    """Compare full AI with the no-ML arm and with ancestor fee-rate. Fees must be valid."""
    arms = {item["algorithm"]: item for item in record["arms"]}
    full = arms.get("ai_full")
    plain = arms.get("ai_no_ml")
    ancestor = arms.get("ancestor_fee_rate")
    def fee(arm: dict[str, Any] | None) -> float | None:
        if not arm or not arm.get("fee_is_valid_revenue"):
            return None
        return arm.get("valid_fee_satoshis")
    return {
        "plan": record["plan"],
        "n": record["n"],
        "seed": record["seed"],
        "fingerprint": record["fingerprint"],
        "full_minus_no_ml_fee_pct": _percent(fee(full), fee(plain)),
        "full_minus_ancestor_fee_pct": _percent(fee(full), fee(ancestor)),
        "full_over_no_ml_total_seconds": _ratio(
            (full or {}).get("timing_median", {}).get("total_seconds"),
            (plain or {}).get("timing_median", {}).get("total_seconds"),
        ),
        "full_over_ancestor_total_seconds": _ratio(
            (full or {}).get("timing_median", {}).get("total_seconds"),
            (ancestor or {}).get("timing_median", {}).get("total_seconds"),
        ),
        "full_over_no_ml_throughput": _ratio(
            (full or {}).get("timing_median", {}).get("end_to_end_throughput_tx_per_s"),
            (plain or {}).get("timing_median", {}).get("end_to_end_throughput_tx_per_s"),
        ),
        "full_over_ancestor_throughput": _ratio(
            (full or {}).get("timing_median", {}).get("end_to_end_throughput_tx_per_s"),
            (ancestor or {}).get("timing_median", {}).get("end_to_end_throughput_tx_per_s"),
        ),
        "full_over_no_ml_peak_bytes": _ratio(
            (full or {}).get("peak_traced_bytes"),
            (plain or {}).get("peak_traced_bytes"),
        ),
        "full_over_ancestor_peak_bytes": _ratio(
            (full or {}).get("peak_traced_bytes"),
            (ancestor or {}).get("peak_traced_bytes"),
        ),
        "selection_identical_across_repeats": record.get("selection_identical_across_repeats"),
    }


def _bounds(values: list[float | None]) -> tuple[float | None, float | None]:
    clean = [value for value in values if value is not None]
    if not clean:
        return None, None
    return min(clean), max(clean)


def _time_arm(call, repeats: int) -> tuple[dict[str, Any], dict[str, Any]]:
    samples = []
    first = None
    identical = True
    for _ in range(repeats):
        raw = call(False)
        metrics = _metrics(raw.get("builder") or "arm", raw)
        if first is None:
            first = metrics
        elif metrics.get("txids") != first.get("txids") or metrics.get("valid_fee_satoshis") != first.get("valid_fee_satoshis"):
            identical = False
        samples.append(metrics)
    assert first is not None
    selection_min, selection_max = _bounds([item.get("selection_seconds") for item in samples])
    total_min, total_max = _bounds([item.get("total_seconds") for item in samples])
    timing = {
        "repeats": repeats,
        "selection_seconds": _median([item.get("selection_seconds") for item in samples]),
        "selection_min": selection_min,
        "selection_max": selection_max,
        "total_seconds": _median([item.get("total_seconds") for item in samples]),
        "total_min": total_min,
        "total_max": total_max,
        "end_to_end_throughput_tx_per_s": _median([item.get("end_to_end_throughput_tx_per_s") for item in samples]),
        "selection_throughput_tx_per_s": _median([item.get("selection_throughput_tx_per_s") for item in samples]),
        "aggregation": "median; variability is the minimum and maximum of the untraced repeats",
    }
    traced = _metrics(first["algorithm"], call(True))
    first["timing_median"] = timing
    first["timing_identical_selection"] = identical
    first["peak_traced_bytes"] = traced.get("peak_traced_bytes")
    first["peak_memory_note"] = "tracemalloc peak from one separate call. It is not included in the timing median and is not process RSS."
    first.pop("txids", None)
    return first, {"identical": identical}


def run(output: Path = OUTPUT) -> dict[str, Any]:
    from model_registry import describe_models, load_active_models

    output.mkdir(parents=True, exist_ok=True)
    load_started = perf_counter()
    _regressor, ranker, calibrator, features = load_active_models()
    model_load_seconds = perf_counter() - load_started
    model = describe_models()
    rows = []
    for plan_name in PLANS:
        plan = STRUCTURES[plan_name]
        for seed in SEEDS:
            frame, truth = generate_synthetic_mempool(
                POOL_SIZE,
                seed,
                capacity_vb=CAPACITY_VB,
                max_depth=plan["max_depth"],
                fanout=plan["fanout"],
                independent_fraction=plan["independent_fraction"],
                conflict_rate=plan["conflict_rate"],
            )
            fingerprint = _fingerprint(frame)
            graph_started = perf_counter()
            from dependency_graph import build_dependency_graph
            graph = build_dependency_graph(frame)
            graph_seconds = perf_counter() - graph_started
            capacity = {"column": "vsize_vb", "unit": "vB", "limit": CAPACITY_VB}

            def miner(trace: bool):
                import tracemalloc
                started = perf_counter()
                if trace and not tracemalloc.is_tracing():
                    tracemalloc.start()
                    started_trace = True
                else:
                    started_trace = False
                try:
                    block = build_miner_block(frame, size_col="vsize_vb", block_size_limit=CAPACITY_VB)
                    txids = [str(item) for item in block["txid"].tolist()] if "txid" in block.columns else []
                    validation = validate_candidate(frame, txids, capacity, graph)
                    peak = tracemalloc.get_traced_memory()[1] if started_trace else None
                finally:
                    if started_trace:
                        tracemalloc.stop()
                elapsed = perf_counter() - started
                status = "success" if validation.get("status") in {"pass", "empty"} else "invalid_selection"
                return {
                    "builder": "miner",
                    "status": status,
                    "txids": txids,
                    "total_fee_satoshis": validation.get("total_fee_satoshis"),
                    "total_fee_reliable": bool(validation.get("total_fee_reliable")),
                    "total_size": validation.get("total_size"),
                    "validation": validation,
                    "runtime": {"selection_seconds": None, "total_seconds": elapsed, "peak_memory_bytes": peak},
                }

            def ancestor(trace: bool):
                return select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=trace)

            def full(trace: bool):
                return build_dependency_aware_ai_block(
                    frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph,
                    trace_memory=trace, learned_ranking=True,
                )

            def no_ml(trace: bool):
                return build_dependency_aware_ai_block(
                    frame, ranker, features, capacity, calibrator=calibrator, model=model, graph=graph,
                    trace_memory=trace, learned_ranking=False,
                )

            arms = []
            identical = True
            for name, function in (
                ("miner", miner),
                ("ancestor_fee_rate", ancestor),
                ("ai_full", full),
                ("ai_no_ml", no_ml),
            ):
                measured, flag = _time_arm(function, TIMING_REPEATS)
                measured["algorithm"] = name
                if name == "miner":
                    measured["peak_memory_note"] = "tracemalloc peak around the existing miner call. Selection time is not split out by that builder."
                    measured["timing_median"]["selection_seconds"] = None
                    measured["timing_median"]["selection_throughput_tx_per_s"] = None
                identical = identical and flag["identical"]
                arms.append(measured)
            record = {
                "plan": plan_name,
                "n": POOL_SIZE,
                "seed": seed,
                "capacity_vb": CAPACITY_VB,
                "dataset_type": "synthetic_controlled",
                "dataset_note": "Generated by synthetic_mempool.generate_synthetic_mempool. Not a Bitcoin network snapshot.",
                "fingerprint": fingerprint,
                "edge_count": len(truth.get("edges") or []),
                "conflict_count_in_generator": len(truth.get("conflicts") or []),
                "graph_build_seconds": graph_seconds,
                "graph_build_note": "Shared graph build for every arm. It is not added again into each arm total.",
                "selection_identical_across_repeats": identical,
                "arms": arms,
            }
            record["comparison"] = summarize_cell(record)
            rows.append(record)
            print(f"{plan_name} seed {seed} fee% vs no-ml {record['comparison']['full_minus_no_ml_fee_pct']}", flush=True)
    catalog = {
        "experiment": "ml_ablation",
        "definition": (
            "ai_full is build_dependency_aware_ai_block with learned_ranking=True. "
            "ai_no_ml is the same function with learned_ranking=False, which sets HYBRID_RANK_WEIGHT to 0 "
            "before positive-term renormalization. Ancestor fee-rate is select_dependency_fee_rate. "
            "The same frame, fingerprint, capacity, graph, and validation are used for every arm."
        ),
        "pool_size": POOL_SIZE,
        "seeds": list(SEEDS),
        "plans": list(PLANS),
        "capacity_vb": CAPACITY_VB,
        "timing_repeats": TIMING_REPEATS,
        "cells": len(rows),
        "model_load_seconds": model_load_seconds,
        "model_load_note": "One-time load. It is not included in arm totals.",
        "model": {
            "active_version": model.get("active_version"),
            "feature_schema_id": model.get("feature_schema_id"),
            "predictions_are_validated": model.get("predictions_are_validated"),
            "warning": model.get("warning"),
        },
        "code": _git(),
        "throughput": {
            "selection": "transactions selected / runtime.selection_seconds. N/A when that interval is missing or not positive.",
            "end_to_end": "transactions selected / runtime.total_seconds. For AI arms, total_seconds includes score_seconds. Not Bitcoin network TPS.",
        },
        "peak_memory": "tracemalloc peak of one extra call per dependency-aware arm. RSS was not measured.",
        "rows": rows,
    }
    (output / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text(_report(catalog), encoding="utf-8")
    return catalog


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _report(catalog: dict[str, Any]) -> str:
    lines = [
        "# ML ranking ablation",
        "",
        catalog["definition"],
        "",
        f"Cells: {catalog['cells']}. Plans: {', '.join(catalog['plans'])}. Seeds: {catalog['seeds']}. Pool: {catalog['pool_size']}. Capacity: {catalog['capacity_vb']} vB. Timing repeats: {catalog['timing_repeats']}.",
        f"Model version: {catalog['model'].get('active_version')}. Code: {catalog['code'].get('revision')} dirty={catalog['code'].get('dirty')}.",
        "",
        "Miner raw fees are reference-only when validation fails. Valid revenue is N/A in that case.",
        "",
        "| Plan | Seed | Full AI fee | No-ML fee | Ancestor fee | Full vs no-ML fee % | Full vs ancestor fee % | Full/no-ML time | Full/ancestor time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in catalog["rows"]:
        arms = {item["algorithm"]: item for item in row["arms"]}
        comparison = row["comparison"]
        lines.append(
            "| {plan} | {seed} | {full} | {plain} | {ancestor} | {fee_plain} | {fee_ancestor} | {time_plain} | {time_ancestor} |".format(
                plan=row["plan"],
                seed=row["seed"],
                full=_fmt(arms["ai_full"].get("valid_fee_satoshis"), 0),
                plain=_fmt(arms["ai_no_ml"].get("valid_fee_satoshis"), 0),
                ancestor=_fmt(arms["ancestor_fee_rate"].get("valid_fee_satoshis"), 0),
                fee_plain=_fmt(comparison["full_minus_no_ml_fee_pct"], 2),
                fee_ancestor=_fmt(comparison["full_minus_ancestor_fee_pct"], 2),
                time_plain=_fmt(comparison["full_over_no_ml_total_seconds"], 3),
                time_ancestor=_fmt(comparison["full_over_ancestor_total_seconds"], 3),
            )
        )
    lines.extend([
        "",
        "Fee percentages are (full AI valid fee - baseline valid fee) / baseline valid fee × 100. A negative value means full AI collected less valid fee. Time ratios above 1 mean full AI took longer.",
        "Selection throughput is transactions selected divided by selection_seconds. End-to-end builder throughput is transactions selected divided by total_seconds. Neither is Bitcoin network TPS.",
        "Peak memory is tracemalloc on a separate call. Process RSS was not measured.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
