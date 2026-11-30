"""Checkpoint summary for scalability_primary/rows.jsonl. Does not run selectors."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiment_outputs" / "scalability_primary" / "rows.jsonl"
OUT = ROOT / "experiment_outputs" / "scalability_primary" / "summary_through_checkpoint.json"


def main() -> None:
    rows = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = [row for row in rows if row.get("status") == "completed"]
    summary = []
    for plan in ("independent", "shallow", "deep", "fanout", "conflicts", "mixed"):
        for size in (20000, 30000, 50000, 75000, 100000):
            group = [row for row in done if row["plan"] == plan and row["n"] == size]
            if not group:
                continue
            gaps = [row["fee_gap_ml_minus_fee_rate"] for row in group]
            summary.append({
                "plan": plan,
                "n": size,
                "seeds": len(group),
                "mean_fee_satoshis": round(statistics.fmean(row["fee_satoshis"] for row in group), 1),
                "mean_ml_fee_satoshis": round(statistics.fmean(row["ml_fee_satoshis"] for row in group), 1),
                "mean_gap_ml_minus_fee_rate": round(statistics.fmean(gaps), 1),
                "stdev_gap": round(statistics.stdev(gaps), 1) if len(gaps) > 1 else 0.0,
                "ml_higher_fee": sum(1 for gap in gaps if gap > 0),
                "mean_graph_cold_seconds": round(statistics.fmean(row["graph_cold_seconds"] for row in group), 3),
                "mean_fee_cold_seconds": round(statistics.fmean(row["fee_cold_seconds"] for row in group), 3),
                "mean_ml_cached_seconds": round(statistics.fmean(row["ml_cached_seconds"] for row in group), 3),
                "mean_peak_traced_bytes": round(statistics.fmean(row["peak_traced_bytes"] for row in group)),
                "mean_eligible": round(statistics.fmean(row["eligible_transactions"] for row in group)),
                "validations_pass": all(row["fee_validation"] == "pass" and row["ml_validation"] == "pass" for row in group),
                "graphs_match_ground_truth": all(row["graph_matches_ground_truth"] for row in group),
            })
    OUT.write_text(json.dumps({"completed_rows": len(done), "summary": summary}, indent=2), encoding="utf-8")
    print("completed", len(done))
    print("100k", sum(1 for row in done if row["n"] == 100000))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
