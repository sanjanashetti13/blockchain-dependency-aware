"""Append-only local store for builder runs.

Each run gets a new id. Rerunning a builder does not overwrite an older run.
"""

from __future__ import annotations

import csv
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config import PROJECT_ROOT


def experiment_directory() -> Optional[Path]:
    raw = os.environ.get("BLOCKCHAIN_AI_EXPERIMENT_DIR")
    if raw is None:
        return PROJECT_ROOT / "experiment_outputs" / "research_runs"
    if not str(raw).strip():
        return None
    return Path(raw)


class ExperimentStore:
    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = experiment_directory() if root is None else root

    def append(self, summary: dict[str, Any], detail: Optional[dict[str, Any]] = None) -> Optional[str]:
        if self.root is None:
            return None
        self.root.mkdir(parents=True, exist_ok=True)
        run_id = str(summary.get("run_id") or uuid.uuid4().hex)
        record = dict(summary)
        record["run_id"] = run_id
        record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        with (self.root / "runs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        if detail is not None:
            body = dict(detail)
            body["run_id"] = run_id
            (self.root / f"{run_id}.json").write_text(json.dumps(body, default=str, indent=2), encoding="utf-8")
        return run_id

    def runs(self) -> list[dict[str, Any]]:
        if self.root is None:
            return []
        path = self.root / "runs.jsonl"
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def export_json(self) -> str:
        return json.dumps({"runs": self.runs()}, default=str, indent=2)

    def export_csv(self) -> str:
        rows = self.runs()
        columns = [
            "run_id",
            "experiment_id",
            "created_at",
            "source",
            "congestion",
            "snapshot_id",
            "captured_at",
            "snapshot_transactions",
            "builder",
            "builder_version",
            "model_version",
            "model_role",
            "predictions_are_validated",
            "capacity_limit",
            "capacity_unit",
            "graph_version",
            "status",
            "tx_count",
            "total_fee_satoshis",
            "total_fee_reliable",
            "total_size",
            "fill_pct",
            "fee_per_capacity",
            "validation_status",
            "ancestor_inclusion_rate",
            "dependency_order_valid",
            "conflict_free",
            "duplicate_count",
            "duration_seconds",
            "graph_seconds",
            "selection_seconds",
            "score_seconds",
            "peak_memory_bytes",
            "complete_inputs",
            "partial_inputs",
            "unavailable_inputs",
        ]
        from io import StringIO

        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        return buffer.getvalue()
