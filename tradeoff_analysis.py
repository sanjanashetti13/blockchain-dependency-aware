"""Trade-off summaries from the recorded ablation and scalability artifacts.

Reads experiment_outputs/scalability_phase2/rows.jsonl and the ablation summary.
Does not rewrite those files and does not run the builders.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scalability_phase2 import iqr, median

ROOT = Path(__file__).resolve().parent
PHASE2_ROWS = ROOT / "experiment_outputs" / "scalability_phase2" / "rows.jsonl"
ABLATION_SUMMARY = ROOT / "experiment_outputs" / "ml_ablation" / "summary.json"
OUTPUT = ROOT / "experiment_outputs" / "tradeoff_analysis"
ALGORITHMS = ("miner", "ancestor_fee_rate", "ai_full", "ai_no_ml")


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def percent_difference(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline == 0:
        return None
    return (value - baseline) / baseline * 100.0


def ratio(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline == 0:
        return None
    return value / baseline


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def valid_fee(arm: dict[str, Any] | None) -> float | None:
    if not arm or not arm.get("fee_is_valid_revenue"):
        return None
    fee = _finite(arm.get("valid_fee_satoshis"))
    if arm.get("validation_status") not in {"pass", "empty"}:
        return None
    return fee


def arm_point(arm: dict[str, Any] | None) -> dict[str, Any]:
    """One seed's median-of-repeats view. Missing timings stay None, never zero."""
    if not arm or arm.get("status") == "failed":
        return {"present": False, "failed": True}
    timing = arm.get("timing") or {}
    fee = valid_fee(arm)
    valid = fee is not None
    selection = _finite(timing.get("selection_seconds"))
    total = _finite(timing.get("total_seconds"))
    return {
        "present": True,
        "failed": False,
        "valid": valid,
        "fee": fee,
        "tx_count": arm.get("tx_count"),
        "total_size": _finite(arm.get("total_size")),
        "utilization": _finite(arm.get("capacity_utilization")) if valid else None,
        "attempted_utilization": _finite(arm.get("capacity_utilization")),
        "average_fee_rate": _finite(arm.get("average_fee_rate_sat_per_vb")) if valid else None,
        "total_seconds": total if total is not None and total > 0 else None,
        "total_iqr_within_seed": _finite(timing.get("total_iqr")),
        "selection_seconds": selection if selection is not None and selection > 0 else None,
        "selection_throughput": _finite(timing.get("selection_throughput_tx_per_s")) if selection is not None and selection > 0 else None,
        "end_to_end_throughput": _finite(timing.get("end_to_end_throughput_tx_per_s")) if total is not None and total > 0 else None,
        "peak_traced_bytes": _finite(arm.get("peak_traced_bytes")),
        "repeats": timing.get("repeats"),
    }


def _group_key(row: dict[str, Any]) -> tuple:
    return (
        row.get("experiment_id"),
        row.get("dataset_type"),
        row.get("capacity_vb"),
        row.get("plan"),
        row.get("n"),
    )


def summarize_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") != "completed":
            continue
        buckets.setdefault(_group_key(row), []).append(row)
    summaries = []
    for key, cells in buckets.items():
        experiment_id, dataset_type, capacity, plan, size = key
        algorithms = {}
        for name in ALGORITHMS:
            points = [arm_point((cell.get("algorithms") or {}).get(name)) for cell in cells]
            present = [point for point in points if point.get("present")]
            valid_points = [point for point in present if point.get("valid")]
            algorithms[name] = {
                "seeds": len(cells),
                "present_runs": len(present),
                "failed_runs": sum(1 for point in points if point.get("failed")),
                "valid_candidates": len(valid_points),
                "validity_rate": None if not cells else len(valid_points) / len(cells),
                "timing_repeats_per_seed": next((point.get("repeats") for point in present if point.get("repeats")), None),
                "median_valid_fee_satoshis": median([point.get("fee") for point in valid_points]),
                "valid_fee_iqr": iqr([point.get("fee") for point in valid_points]),
                "median_tx_count": median([point.get("tx_count") for point in present]),
                "median_virtual_size": median([point.get("total_size") for point in present]),
                "median_utilization": median([point.get("utilization") for point in valid_points]),
                "median_average_fee_rate": median([point.get("average_fee_rate") for point in valid_points]),
                "median_total_seconds": median([point.get("total_seconds") for point in present]),
                "total_seconds_iqr_across_seeds": iqr([point.get("total_seconds") for point in present]),
                "median_within_seed_total_iqr": median([point.get("total_iqr_within_seed") for point in present]),
                "median_selection_seconds": median([point.get("selection_seconds") for point in present]),
                "median_selection_throughput": median([point.get("selection_throughput") for point in present]),
                "median_end_to_end_throughput": median([point.get("end_to_end_throughput") for point in present]),
                "throughput_iqr_across_seeds": iqr([point.get("end_to_end_throughput") for point in present]),
                "median_peak_traced_bytes": median([point.get("peak_traced_bytes") for point in present]),
            }
        paired = []
        for cell in cells:
            arms = {name: arm_point((cell.get("algorithms") or {}).get(name)) for name in ALGORITHMS}
            if not all(arms[name].get("present") for name in ("ancestor_fee_rate", "ai_full", "ai_no_ml")):
                continue
            paired.append({
                "seed": cell.get("seed"),
                "fingerprint": cell.get("fingerprint"),
                "full_vs_ancestor_fee_pct": percent_difference(arms["ai_full"].get("fee"), arms["ancestor_fee_rate"].get("fee")),
                "full_vs_no_ml_fee_pct": percent_difference(arms["ai_full"].get("fee"), arms["ai_no_ml"].get("fee")),
                "runtime_ratio_vs_ancestor": ratio(arms["ai_full"].get("total_seconds"), arms["ancestor_fee_rate"].get("total_seconds")),
                "throughput_ratio_vs_ancestor": ratio(arms["ai_full"].get("end_to_end_throughput"), arms["ancestor_fee_rate"].get("end_to_end_throughput")),
                "memory_ratio_vs_ancestor": ratio(arms["ai_full"].get("peak_traced_bytes"), arms["ancestor_fee_rate"].get("peak_traced_bytes")),
                "full_valid": arms["ai_full"].get("valid"),
                "ancestor_valid": arms["ancestor_fee_rate"].get("valid"),
                "no_ml_valid": arms["ai_no_ml"].get("valid"),
                "miner_valid": arms["miner"].get("valid"),
            })
        fee_vs_ancestor = [item["full_vs_ancestor_fee_pct"] for item in paired]
        fee_vs_no_ml = [item["full_vs_no_ml_fee_pct"] for item in paired]
        summaries.append({
            "experiment_id": experiment_id,
            "dataset_type": dataset_type,
            "capacity_vb": capacity,
            "plan": plan,
            "n": size,
            "seeds": len(cells),
            "timing_runs": sum(int((cell.get("algorithms") or {}).get("ai_full", {}).get("timing", {}).get("repeats") or 0) for cell in cells),
            "algorithms": algorithms,
            "matched_seeds": len(paired),
            "median_full_vs_ancestor_fee_pct": median(fee_vs_ancestor),
            "full_vs_ancestor_fee_iqr": iqr(fee_vs_ancestor),
            "seeds_ai_fee_above_ancestor": sum(1 for value in fee_vs_ancestor if value is not None and value > 0),
            "seeds_ai_fee_below_ancestor": sum(1 for value in fee_vs_ancestor if value is not None and value < 0),
            "seeds_ai_fee_tie_ancestor": sum(1 for value in fee_vs_ancestor if value == 0),
            "median_full_vs_no_ml_fee_pct": median(fee_vs_no_ml),
            "full_vs_no_ml_fee_iqr": iqr(fee_vs_no_ml),
            "seeds_rank_improves_fee": sum(1 for value in fee_vs_no_ml if value is not None and value > 0),
            "seeds_rank_worsens_fee": sum(1 for value in fee_vs_no_ml if value is not None and value < 0),
            "seeds_rank_ties_fee": sum(1 for value in fee_vs_no_ml if value == 0),
            "median_runtime_ratio_vs_ancestor": median([item["runtime_ratio_vs_ancestor"] for item in paired]),
            "runtime_ratio_iqr": iqr([item["runtime_ratio_vs_ancestor"] for item in paired]),
            "median_throughput_ratio_vs_ancestor": median([item["throughput_ratio_vs_ancestor"] for item in paired]),
            "median_memory_ratio_vs_ancestor": median([item["memory_ratio_vs_ancestor"] for item in paired]),
        })
    return sorted(summaries, key=lambda item: (str(item["plan"]), int(item["n"] or 0)))


def ablation_check(summary_path: Path = ABLATION_SUMMARY) -> dict[str, Any]:
    if not summary_path.is_file():
        return {"available": False}
    catalog = json.loads(summary_path.read_text(encoding="utf-8"))
    checks = []
    for row in catalog.get("rows") or []:
        arms = {item["algorithm"]: item for item in row.get("arms") or []}
        checks.append({
            "plan": row.get("plan"),
            "n": row.get("n"),
            "seed": row.get("seed"),
            "fingerprint": row.get("fingerprint"),
            "full_fee": valid_fee(arms.get("ai_full")),
            "no_ml_fee": valid_fee(arms.get("ai_no_ml")),
            "ancestor_fee": valid_fee(arms.get("ancestor_fee_rate")),
            "full_vs_no_ml_fee_pct": (row.get("comparison") or {}).get("full_minus_no_ml_fee_pct"),
            "full_vs_ancestor_fee_pct": (row.get("comparison") or {}).get("full_minus_ancestor_fee_pct"),
        })
    return {
        "available": True,
        "cells": len(checks),
        "pool_size": catalog.get("pool_size"),
        "seeds": catalog.get("seeds"),
        "capacity_vb": catalog.get("capacity_vb"),
        "note": "Shown only as the earlier ablation. These seeds are not added again to the phase-2 medians.",
        "cells_detail": checks,
    }


def build_catalog(rows: list[dict[str, Any]], ablation: dict[str, Any] | None = None) -> dict[str, Any]:
    completed = [row for row in rows if row.get("status") == "completed"]
    return {
        "source": "experiment_outputs/scalability_phase2/rows.jsonl",
        "dataset_type": "synthetic_controlled",
        "dataset_note": "Synthetic controlled workload. Not the 2021 historical log, not the Sipa dump, and not Bitcoin network TPS.",
        "completed_cells": len(completed),
        "failed_cells": sum(1 for row in rows if row.get("status") == "failed"),
        "not_run": [{"plan": row.get("plan"), "n": row.get("n"), "reason": row.get("reason")} for row in rows if row.get("status") == "not_run"],
        "aggregation": (
            "Each seed already stores the median of its untraced timing repeats. "
            "Tables then take the median and interquartile range across seeds. "
            "Pairwise fee, runtime, throughput, and memory ratios are computed per matched seed, then median-aggregated. "
            "This is not a significance test."
        ),
        "memory": "Ratios use peak_traced_bytes only. Process RSS and the lifetime working-set peak are not compared across algorithms.",
        "groups": summarize_groups(rows),
        "ablation": ablation if ablation is not None else {"available": False},
    }


def _fmt(value: Any, digits: int = 2) -> str:
    number = _finite(value)
    if number is None:
        return "N/A"
    if digits == 0:
        return f"{number:,.0f}"
    return f"{number:,.{digits}f}"


def _pct(value: Any) -> str:
    number = _finite(value)
    if number is None:
        return "N/A"
    return f"{number:+.2f}%"


def render_report(catalog: dict[str, Any]) -> str:
    lines = [
        "# Trade-off analysis",
        "",
        catalog["dataset_note"],
        "",
        catalog["aggregation"],
        "",
        f"Completed phase-2 cells: {catalog['completed_cells']}. Failed cells: {catalog['failed_cells']}.",
        catalog["memory"],
        "",
        "## Valid fee revenue",
        "",
        "Median across seeds. A cell with no valid candidate is N/A, not zero.",
        "",
        "| Plan | Pool | Seeds | Miner | Ancestor | Full AI | No ML | AI vs ancestor | AI vs no ML |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in catalog["groups"]:
        algorithms = group["algorithms"]
        lines.append(
            "| {plan} | {n} | {seeds} | {miner} | {ancestor} | {full} | {plain} | {versus_ancestor} | {versus_plain} |".format(
                plan=group["plan"],
                n=group["n"],
                seeds=group["seeds"],
                miner=_fmt(algorithms["miner"]["median_valid_fee_satoshis"], 0),
                ancestor=_fmt(algorithms["ancestor_fee_rate"]["median_valid_fee_satoshis"], 0),
                full=_fmt(algorithms["ai_full"]["median_valid_fee_satoshis"], 0),
                plain=_fmt(algorithms["ai_no_ml"]["median_valid_fee_satoshis"], 0),
                versus_ancestor=_pct(group["median_full_vs_ancestor_fee_pct"]),
                versus_plain=_pct(group["median_full_vs_no_ml_fee_pct"]),
            )
        )
    lines.extend([
        "",
        "## Validity",
        "",
        "| Plan | Pool | Miner valid | Ancestor valid | Full AI valid | No ML valid |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group in catalog["groups"]:
        algorithms = group["algorithms"]
        lines.append(
            f"| {group['plan']} | {group['n']} | {algorithms['miner']['valid_candidates']}/{algorithms['miner']['seeds']} | {algorithms['ancestor_fee_rate']['valid_candidates']}/{algorithms['ancestor_fee_rate']['seeds']} | {algorithms['ai_full']['valid_candidates']}/{algorithms['ai_full']['seeds']} | {algorithms['ai_no_ml']['valid_candidates']}/{algorithms['ai_no_ml']['seeds']} |"
        )
    lines.extend([
        "",
        "## End-to-end time and throughput",
        "",
        "Time is seconds. Throughput is selected transactions divided by that seed's median total construction time, then median across seeds. It is local builder throughput, not Bitcoin network TPS. Miner has no selection-time split, so its selection throughput is N/A.",
        "",
        "| Plan | Pool | Ancestor s | Full AI s | AI/ancestor time | Ancestor tx/s | Full AI tx/s | AI/ancestor throughput |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for group in catalog["groups"]:
        ancestor = group["algorithms"]["ancestor_fee_rate"]
        full = group["algorithms"]["ai_full"]
        lines.append(
            f"| {group['plan']} | {group['n']} | {_fmt(ancestor['median_total_seconds'], 3)} | {_fmt(full['median_total_seconds'], 3)} | {_fmt(group['median_runtime_ratio_vs_ancestor'], 3)} | {_fmt(ancestor['median_end_to_end_throughput'], 1)} | {_fmt(full['median_end_to_end_throughput'], 1)} | {_fmt(group['median_throughput_ratio_vs_ancestor'], 3)} |"
        )
    lines.extend([
        "",
        "## Tracemalloc peak",
        "",
        "Bytes, median across seeds. This is not process RSS.",
        "",
        "| Plan | Pool | Ancestor | Full AI | AI/ancestor |",
        "|---|---:|---:|---:|---:|",
    ])
    for group in catalog["groups"]:
        lines.append(
            f"| {group['plan']} | {group['n']} | {_fmt(group['algorithms']['ancestor_fee_rate']['median_peak_traced_bytes'], 0)} | {_fmt(group['algorithms']['ai_full']['median_peak_traced_bytes'], 0)} | {_fmt(group['median_memory_ratio_vs_ancestor'], 3)} |"
        )
    lines.extend([
        "",
        "## Learned rank term",
        "",
        "Full AI versus no-ML on matched seeds. A positive fee percent means the rank term raised valid fee. Both arms still run the ranker, so the runtime gap does not isolate inference cost.",
        "",
        "| Plan | Pool | Seeds rank helps | Seeds rank hurts | Seeds tie | Median fee difference | IQR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for group in catalog["groups"]:
        lines.append(
            f"| {group['plan']} | {group['n']} | {group['seeds_rank_improves_fee']} | {group['seeds_rank_worsens_fee']} | {group['seeds_rank_ties_fee']} | {_pct(group['median_full_vs_no_ml_fee_pct'])} | {_fmt(group['full_vs_no_ml_fee_iqr'], 2)} |"
        )
    for skipped in catalog["not_run"]:
        lines.append("")
        lines.append(f"Not run: {skipped.get('plan')} at {skipped.get('n')} transactions. {skipped.get('reason')}")
    lines.extend([
        "",
        "## Size, utilization, and selection time",
        "",
        "Virtual size and transaction count include every completed candidate. Utilization and average fee rate use valid candidates only. Selection time is the median of the per-seed timing medians. Miner does not record a selection split.",
        "",
        "| Plan | Pool | Timed runs | AI tx | AI vsize | AI fill | AI sat/vB | AI selection s | Ancestor selection s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for group in catalog["groups"]:
        full = group["algorithms"]["ai_full"]
        ancestor = group["algorithms"]["ancestor_fee_rate"]
        fill = full["median_utilization"]
        lines.append(
            f"| {group['plan']} | {group['n']} | {group['timing_runs']} | {_fmt(full['median_tx_count'], 0)} | {_fmt(full['median_virtual_size'], 0)} | {('N/A' if fill is None else f'{fill * 100:.2f}%')} | {_fmt(full['median_average_fee_rate'], 3)} | {_fmt(full['median_selection_seconds'], 3)} | {_fmt(ancestor['median_selection_seconds'], 3)} |"
        )
    lines.extend([
        "",
        "The fee-difference column is the median of per-seed percentages. It can differ from the percentage gap between the two median fees. Within-seed timing variation is the median of each seed's three-repeat interquartile range and is stored in summary.json as median_within_seed_total_iqr. The fee and runtime interquartile ranges in that file are across seeds.",
        "",
        "Charts in this directory are redrawn from these matched cells. The five phase-2 charts remain in experiment_outputs/scalability_phase2/ and were not rewritten.",
        "",
        "## Research answers",
        "",
    ])
    lines.extend(_answers(catalog))
    return "\n".join(lines) + "\n"


def _answers(catalog: dict[str, Any]) -> list[str]:
    groups = [group for group in catalog["groups"] if group.get("dataset_type") == "synthetic_controlled"]
    below = sum(group["seeds_ai_fee_below_ancestor"] for group in groups)
    above = sum(group["seeds_ai_fee_above_ancestor"] for group in groups)
    tie = sum(group["seeds_ai_fee_tie_ancestor"] for group in groups)
    help_rank = sum(group["seeds_rank_improves_fee"] for group in groups)
    hurt_rank = sum(group["seeds_rank_worsens_fee"] for group in groups)
    tie_rank = sum(group["seeds_rank_ties_fee"] for group in groups)
    independent = [group for group in groups if group["plan"] == "independent"]
    independent_times = ", ".join(
        f"{group['n']} tx: ancestor {_fmt(group['algorithms']['ancestor_fee_rate']['median_total_seconds'], 3)} s, full AI {_fmt(group['algorithms']['ai_full']['median_total_seconds'], 3)} s"
        for group in independent
    )
    deep = [group for group in groups if group["plan"] == "deep_chain"]
    deep_text = ", ".join(
        f"{group['n']} tx AI/ancestor time {_fmt(group['median_runtime_ratio_vs_ancestor'], 3)}, fee {_pct(group['median_full_vs_ancestor_fee_pct'])}"
        for group in deep
    ) or "no deep-chain cells"
    memory_ratios = [group["median_memory_ratio_vs_ancestor"] for group in groups if group["median_memory_ratio_vs_ancestor"] is not None]
    memory_text = "N/A" if not memory_ratios else f"{min(memory_ratios):.3f} to {max(memory_ratios):.3f}"
    return [
        f"1. Full AI does not outperform Ancestor Fee-Rate on valid fee in this synthetic grid. Matched seeds with AI below the ancestor fee: {below}. Above: {above}. Ties: {tie}.",
        f"2. The learned rank term is not consistently beneficial. Matched seeds where it raises valid fee: {help_rank}. Where it lowers valid fee: {hurt_rank}. Ties: {tie_rank}. Both AI arms execute the ranker, so their runtime difference is not an inference-cost measurement.",
        f"3. On independent pools, median end-to-end time grows with pool size but not as a network-throughput result. {independent_times}.",
        f"4. Dependency structure changes the cost more than it creates an AI fee win. Miner is valid on independent pools and invalid where dependencies or conflicts bind. Deep chain: {deep_text}. Deep chains at 5,000 and 10,000 were not run.",
        f"5. Comparable memory is the per-call tracemalloc peak. Full AI over Ancestor Fee-Rate spans {memory_text}. Process RSS is recorded on the raw rows and is not used, because it is a process working set rather than an algorithm peak.",
        "6. Supported: on these synthetic cells, ancestor fee-rate wins valid fee wherever the algorithms differ; AI is slower; chain pools cost more time and traced memory; the rank term sometimes helps and sometimes hurts. Not supported: a general fee-optimization improvement, statistical significance from these seeds, or any Bitcoin network throughput claim.",
    ]


def write_catalog(rows_path: Path = PHASE2_ROWS, ablation_path: Path = ABLATION_SUMMARY, output: Path = OUTPUT) -> dict[str, Any]:
    if output.resolve() in {rows_path.resolve().parent, ablation_path.resolve().parent}:
        raise RuntimeError("Refusing to write the trade-off analysis into an experiment directory.")
    catalog = build_catalog(load_jsonl(rows_path), ablation_check(ablation_path))
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    (output / "REPORT.md").write_text(render_report(catalog), encoding="utf-8")
    groups = catalog["groups"]
    _comparison_chart(output / "fee.svg", "Median valid fee, satoshis", groups, "median_valid_fee_satoshis")
    _comparison_chart(output / "runtime.svg", "Median end-to-end seconds", groups, "median_total_seconds")
    _comparison_chart(output / "throughput.svg", "Median local builder throughput, tx/s", groups, "median_end_to_end_throughput")
    _comparison_chart(output / "memory.svg", "Median tracemalloc peak, bytes", groups, "median_peak_traced_bytes")
    return catalog


def _comparison_chart(path: Path, title: str, groups: list[dict[str, Any]], metric: str) -> None:
    colors = {"miner": "#fbbf24", "ancestor_fee_rate": "#34d399", "ai_full": "#22d3ee", "ai_no_ml": "#a78bfa"}
    width, row_height, left = 780, 150, 56
    plans = []
    for group in groups:
        if group["plan"] not in plans:
            plans.append(group["plan"])
    height = 36 + row_height * max(len(plans), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#07111f"/>',
        f'<text x="16" y="20" fill="#dbeafe" font-size="13">{title}. Synthetic controlled workload. Gaps mean the value was unavailable.</text>',
    ]
    for row_index, plan in enumerate(plans):
        series = [group for group in groups if group["plan"] == plan]
        values = [
            _finite(group["algorithms"][name].get(metric))
            for group in series
            for name in ALGORITHMS
        ]
        numbers = [value for value in values if value is not None]
        top = 36 + row_index * row_height
        parts.append(f'<text x="8" y="{top + 14}" fill="#94a3b8" font-size="11">{plan}</text>')
        if not numbers:
            continue
        low, high = min(numbers), max(numbers)
        span = high - low or 1
        for name in ALGORITHMS:
            coords = []
            for group in series:
                number = _finite(group["algorithms"][name].get(metric))
                if number is None:
                    continue
                x = left + (int(group["n"]) / 10000) * (width - left - 16)
                y = top + 24 + (1 - (number - low) / span) * (row_height - 48)
                coords.append(f"{x:.1f},{y:.1f}")
            if coords:
                parts.append(f'<polyline fill="none" stroke="{colors[name]}" stroke-width="2" points="{" ".join(coords)}"/>')
    legend = " ".join(name for name in ALGORITHMS)
    parts.append(f'<text x="{left}" y="{height - 8}" fill="#94a3b8" font-size="11">{legend}: gold, green, cyan, violet</text></svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_catalog()
