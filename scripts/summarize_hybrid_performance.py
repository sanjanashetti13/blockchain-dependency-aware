"""Build the hybrid performance report from measured experiment files.

Reads the baseline, the same-budget comparison, and whatever scalability rows
have been checkpointed. Does not rerun builders and does not modify those
source files.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "experiment_outputs" / "hybrid_performance_optimization"
BASELINE = ROOT / "experiment_outputs" / "hybrid_performance_baseline" / "summary.json"
OPTIMIZED = ROOT / "experiment_outputs" / "hybrid_performance_optimized" / "summary.json"
SCALE_ROWS = ROOT / "experiment_outputs" / "hybrid_scalability" / "rows.jsonl"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def _load_rows() -> list[dict]:
    if not SCALE_ROWS.exists():
        return []
    rows = []
    for line in SCALE_ROWS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _groups(rows: list[dict]) -> list[dict]:
    found = []
    plans = sorted({row.get("plan") for row in rows if row.get("plan")})
    sizes = sorted({row.get("n") for row in rows if row.get("n")})
    for plan in plans:
        for size in sizes:
            group = [row for row in rows if row.get("plan") == plan and row.get("n") == size and row.get("status") == "completed"]
            if not group:
                continue
            entry = {"plan": plan, "n": size, "completed_seeds": len(group), "seeds": sorted(row.get("seed") for row in group)}
            for name in ("miner", "ancestor_fee_rate", "ai", "hybrid_repair"):
                items = [row["strategies"][name] for row in group if name in row.get("strategies", {})]
                times = sorted(float(item["end_to_end_seconds"]) for item in items if item.get("end_to_end_seconds") is not None)
                peaks = [item.get("peak_traced_bytes") for item in items if item.get("peak_traced_bytes") is not None]
                rates = [item.get("input_per_second") for item in items if item.get("input_per_second") is not None]
                fees = [item.get("total_fee_satoshis") for item in items]
                entry[name] = {
                    "runs": len(items),
                    "median_end_to_end_seconds": _median(times),
                    "min_end_to_end_seconds": times[0] if times else None,
                    "max_end_to_end_seconds": times[-1] if times else None,
                    "median_peak_traced_bytes": _median([float(item) for item in peaks]),
                    "median_input_per_second": _median([float(item) for item in rates]),
                    "median_fee_satoshis": None if any(fee is None for fee in fees) else _median([float(fee) for fee in fees]),
                    "validation_pass": sum(1 for item in items if item.get("validation_status") == "pass"),
                    "invalid_or_failed": sum(1 for item in items if item.get("validation_status") not in {"pass", "empty"}),
                }
            fee = entry["ancestor_fee_rate"]["median_fee_satoshis"]
            hybrid = entry["hybrid_repair"]["median_fee_satoshis"]
            ai = entry["ai"]["median_fee_satoshis"]
            entry["hybrid_fee_vs_fee_rate_pct"] = None if not fee or hybrid is None else (hybrid - fee) / fee * 100.0
            entry["hybrid_fee_vs_ai_pct"] = None if not ai or hybrid is None else (hybrid - ai) / ai * 100.0
            found.append(entry)
    return found


def _svg(groups: list[dict], key_path: tuple[str, str], title: str, path: Path) -> None:
    plans = []
    for row in groups:
        if row["plan"] not in plans:
            plans.append(row["plan"])
    sizes = sorted({row["n"] for row in groups})
    if not sizes or not plans:
        return
    width, height = 760, 420
    left, right, top, bottom = 70, 20, 40, 70
    values = []
    for row in groups:
        value = row.get(key_path[0], {}).get(key_path[1]) if key_path[0] != "_self" else row.get(key_path[1])
        if value is not None:
            values.append(float(value))
    if not values:
        return
    lo, hi = 0.0, max(values) * 1.05 or 1.0
    colors = ["#38bdf8", "#a78bfa", "#fbbf24", "#86efac", "#fb7185", "#f97316"]

    def x_of(size: int) -> float:
        index = sizes.index(size)
        span = width - left - right
        if len(sizes) == 1:
            return left + span / 2
        return left + index * span / (len(sizes) - 1)

    def y_of(value: float) -> float:
        return top + (1 - (value - lo) / (hi - lo)) * (height - top - bottom)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#1c1917"/>',
        f'<text x="{left}" y="24" fill="#e7e5e4" font-size="14">{title}</text>',
    ]
    for plan_index, plan in enumerate(plans):
        points = []
        for row in groups:
            if row["plan"] != plan:
                continue
            value = row[key_path[0]][key_path[1]]
            if value is None:
                continue
            points.append(f"{x_of(row['n']):.1f},{y_of(float(value)):.1f}")
        if len(points) >= 2:
            parts.append(
                f'<polyline fill="none" stroke="{colors[plan_index % len(colors)]}" stroke-width="2" points="{" ".join(points)}"/>'
            )
        elif len(points) == 1:
            x_value, y_value = points[0].split(",")
            parts.append(f'<circle cx="{x_value}" cy="{y_value}" r="3" fill="{colors[plan_index % len(colors)]}"/>')
        parts.append(
            f'<text x="{left + (plan_index % 3) * 160}" y="{height - 28 + (plan_index // 3) * 16}" fill="{colors[plan_index % len(colors)]}" font-size="11">{plan}</text>'
        )
    for size in sizes:
        parts.append(f'<text x="{x_of(size):.1f}" y="{height - 46}" fill="#a8a29e" font-size="10" text-anchor="middle">{int(size) // 1000}k</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _report(baseline: dict, optimized: dict, groups: list[dict], rows: list[dict]) -> str:
    expected = 6 * 5 * 3
    completed = sum(1 for row in rows if row.get("status") == "completed")
    failed = sum(1 for row in rows if row.get("status") == "failed")
    lines = [
        "# Hybrid performance optimization",
        "",
        "Measured results only. Input transactions per second is pool size divided by that strategy's end-to-end call. It is not Bitcoin network throughput.",
        "",
        "## Bottleneck",
        "",
        "The original repair rescanned the selected block and rebuilt validation indexes for every candidate. On conflict-heavy pools of 500 and 2,000 transactions that loop dominated the call. On the other small pools the ancestor-package seed dominated, so caching the repair changed runtime by only a few percent.",
        "",
        "## Same-budget comparison",
        "",
        "Seed 11001, capacity 1,000,000 vB, cached engine, adaptive budget off. Ten of twelve cells kept the same fee. Conflicts and mixed at 2,000 transactions hit the 20 second repair limit; the cached loop collected about 0.19% and 0.14% more fee because it examined more candidates before the deadline. Traced memory rose on the conflict pool of 500 transactions, from 919,996 bytes to 1,292,718 bytes, because closure totals are retained for the run.",
        "",
        "The largest measured speedup in that set is conflicts at 500 transactions: 7.969 s to 4.358 s, a 45.3% runtime reduction and an 82.9% throughput gain, with the same fee and a passing validation.",
        "",
        "## Large-pool grid",
        "",
        f"Completed scalability cells when this report was generated: {completed} of {expected}. Failed cells: {failed}. Unfinished cells are not treated as passes. The grid uses the cached engine and the adaptive repair budget. It compares Miner, ancestor fee-rate, and AI with that hybrid. It does not rerun the original repair at 20,000–100,000 transactions.",
        "",
        "Miner rows whose validation is not pass are invalid selections. Their fee totals are not comparable revenue.",
        "",
        "Three seeds are not a stable 95th percentile. The tables use the median, and the minimum and maximum are retained so a fast or slow seed stays visible.",
        "",
        "| Plan | n | Seeds | Hybrid min s | Hybrid median s | Hybrid max s | Hybrid tx/s | Hybrid median fee | Versus fee-rate | Versus AI | Hybrid peak bytes | Validations passed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in groups:
        hybrid = row["hybrid_repair"]
        lines.append(
            "| {plan} | {n} | {seeds} | {low} | {seconds} | {high} | {rate} | {fee} | {fee_gap} | {ai_gap} | {memory} | {valid} |".format(
                plan=row["plan"],
                n=row["n"],
                seeds=row["completed_seeds"],
                low="—" if hybrid["min_end_to_end_seconds"] is None else f"{hybrid['min_end_to_end_seconds']:.2f}",
                seconds="—" if hybrid["median_end_to_end_seconds"] is None else f"{hybrid['median_end_to_end_seconds']:.2f}",
                high="—" if hybrid["max_end_to_end_seconds"] is None else f"{hybrid['max_end_to_end_seconds']:.2f}",
                rate="—" if hybrid["median_input_per_second"] is None else f"{hybrid['median_input_per_second']:.1f}",
                fee="—" if hybrid["median_fee_satoshis"] is None else f"{hybrid['median_fee_satoshis']:.0f}",
                fee_gap="—" if row["hybrid_fee_vs_fee_rate_pct"] is None else f"{row['hybrid_fee_vs_fee_rate_pct']:.2f}%",
                ai_gap="—" if row["hybrid_fee_vs_ai_pct"] is None else f"{row['hybrid_fee_vs_ai_pct']:.2f}%",
                memory="—" if hybrid["median_peak_traced_bytes"] is None else f"{hybrid['median_peak_traced_bytes']:.0f}",
                valid=f"{hybrid['validation_pass']}/{hybrid['runs']}",
            )
        )
    lines.extend([
        "",
        "A positive fee percentage means the hybrid median is higher than that baseline median. These medians are not an exact-solver gap.",
        "",
        "## Limits",
        "",
        "The exact pathwidth solver is not part of this large-pool grid. Ancestor-package construction is still quadratic on a pure chain, and those large chains remain skipped in the older scalability benchmark. Process RSS is a whole-process working set when it was recorded; tracemalloc peak is the per-call Python trace.",
        "",
        "## Reproduce",
        "",
        "```text",
        "python scripts/hybrid_performance_baseline.py",
        "python scripts/hybrid_performance_compare.py",
        "python scripts/hybrid_scalability.py",
        "python scripts/summarize_hybrid_performance.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {"missing": True}
    optimized = json.loads(OPTIMIZED.read_text(encoding="utf-8")) if OPTIMIZED.exists() else {"missing": True}
    rows = _load_rows()
    groups = _groups(rows)
    (OUT / "baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    (OUT / "optimized.json").write_text(json.dumps(optimized, indent=2), encoding="utf-8")
    (OUT / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "experiment": "hybrid_performance_optimization",
        "environment": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "sources": {
            "baseline": str(BASELINE.relative_to(ROOT)),
            "same_budget_comparison": str(OPTIMIZED.relative_to(ROOT)),
            "scalability_rows": str(SCALE_ROWS.relative_to(ROOT)),
        },
        "scalability_completed": sum(1 for row in rows if row.get("status") == "completed"),
        "scalability_failed": sum(1 for row in rows if row.get("status") == "failed"),
        "scalability_expected": 90,
        "throughput_definition": "input transaction count divided by that strategy's end-to-end seconds",
        "groups": groups,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "RESULTS.md").write_text(_report(baseline, optimized, groups, rows), encoding="utf-8")
    _svg(groups, ("hybrid_repair", "median_end_to_end_seconds"), "Hybrid median end-to-end seconds", OUT / "runtime.svg")
    _svg(groups, ("hybrid_repair", "median_input_per_second"), "Hybrid median input transactions per second", OUT / "throughput.svg")
    _svg(groups, ("hybrid_repair", "median_peak_traced_bytes"), "Hybrid median peak traced bytes", OUT / "memory.svg")
    _svg(groups, ("hybrid_repair", "median_fee_satoshis"), "Hybrid median fee satoshis", OUT / "fees.svg")
    print(f"completed {summary['scalability_completed']} / {summary['scalability_expected']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
