"""Matched comparison on the first snapshot of two Sipa mempool dumps.

Does not change the production AI block. Does not start a new selector.
Writes only experiment_outputs/real_mempool_pilot/.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from block_builder import build_dependency_aware_ai_block, build_miner_block  # noqa: E402
from candidate_validation import validate_candidate  # noqa: E402
from config import BLOCK_SIZE_LIMIT  # noqa: E402
from dependency_graph import build_dependency_graph  # noqa: E402
from dependency_selector import select_dependency_fee_rate  # noqa: E402
from model_registry import load_active_models  # noqa: E402
from sipa_mempool import PARSER_VERSION, file_sha256, load_first_snapshot  # noqa: E402

OUTPUT = ROOT / "experiment_outputs" / "real_mempool_pilot"
DEST = ROOT / "data" / "sipa_mempool"
SOURCES = [
    "https://bitcoin.sipa.be/mempool_dumps/recent/20251011_60s.dat.xz",
    "https://bitcoin.sipa.be/mempool_dumps/recent/20260215_60s.dat.xz",
]


def ensure(url: str) -> Path:
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / url.rsplit("/", 1)[-1]
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def valid_fee(validation: dict, status: str, fee) -> int | None:
    if status == "success" and validation.get("status") in {"pass", "empty"} and fee is not None:
        return int(fee)
    return None


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _regressor, ranker, calibrator, features = load_active_models()
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": BLOCK_SIZE_LIMIT}
    rows_out = []
    downloaded_at = datetime.now(timezone.utc).isoformat()
    for url in SOURCES:
        path = ensure(url)
        parse_started = perf_counter()
        records, quality = load_first_snapshot(path)
        parse_seconds = perf_counter() - parse_started
        frame = pd.DataFrame(records)
        graph_started = perf_counter()
        graph = build_dependency_graph(frame)
        graph_seconds = perf_counter() - graph_started
        quality.update({
            "source_url": url,
            "sha256": file_sha256(path),
            "bytes": path.stat().st_size,
            "downloaded_at_utc": downloaded_at,
            "parser_version": PARSER_VERSION,
            "parse_seconds": round(parse_seconds, 6),
            "graph_seconds": round(graph_seconds, 6),
            "capacity_vb": BLOCK_SIZE_LIMIT,
            "capacity_note": (
                "1,000,000 vB is this project's experimental cap and equals 4,000,000 weight units. "
                "Selection still does not run Bitcoin script or consensus checks."
            ),
        })
        miner_started = perf_counter()
        miner_df = build_miner_block(frame, size_col="vsize_vb", block_size_limit=BLOCK_SIZE_LIMIT)
        miner_ids = miner_df["txid"].astype(str).tolist() if "txid" in miner_df.columns else []
        miner_validation = validate_candidate(frame, miner_ids, capacity, graph)
        miner_seconds = perf_counter() - miner_started
        ancestor = select_dependency_fee_rate(frame, capacity, graph=graph, trace_memory=False)
        ai = build_dependency_aware_ai_block(
            frame, ranker, features, capacity, calibrator=calibrator, graph=graph, trace_memory=False,
        )
        arms = {
            "miner": {
                "status": "success" if miner_validation.get("status") in {"pass", "empty"} else "invalid_selection",
                "validation": miner_validation,
                "total_fee_satoshis": miner_validation.get("total_fee_satoshis"),
                "txids": miner_ids,
                "runtime": {"total_seconds": miner_seconds},
                "optimal": False,
            },
            "current_ai": ai,
            "ancestor_fee_rate": ancestor,
        }
        for name, result in arms.items():
            validation = result.get("validation") or {}
            raw = result.get("total_fee_satoshis")
            status = str(result.get("status") or "")
            if name == "miner" and validation.get("status") not in {"pass", "empty"}:
                status = "invalid_selection"
            revenue = valid_fee(validation, "success" if validation.get("status") in {"pass", "empty"} else status, raw)
            if validation.get("status") not in {"pass", "empty"}:
                revenue = None
            size = validation.get("total_size")
            limit = BLOCK_SIZE_LIMIT
            rows_out.append({
                "source_url": url,
                "sha256": quality["sha256"],
                "snapshot_time_utc": quality["snapshot_time_utc"],
                "parsed_transactions": quality["parsed_transactions"],
                "rows_for_selection": quality["rows_for_selection"],
                "dropped": quality["dropped"],
                "parent_edges_in_dump": quality["parent_edges_in_dump"],
                "conflicts_in_dump": None,
                "strategy": name,
                "status": status,
                "validation_status": validation.get("status"),
                "consensus_validation": False,
                "raw_fee_satoshis": raw,
                "valid_fee_satoshis": revenue,
                "tx_count": None if revenue is None else len(result.get("txids") or []),
                "total_size_vb": None if revenue is None else size,
                "capacity_utilization": None if revenue is None or not size else float(size) / float(limit),
                "optimal": bool(result.get("optimal")) if name == "pathwidth_exact" else False,
                "selection_seconds": (result.get("runtime") or {}).get("total_seconds"),
                "parse_seconds": quality["parse_seconds"],
                "graph_seconds": quality["graph_seconds"],
            })
            print(quality["snapshot_time_utc"], name, "valid_fee", revenue, "status", status, flush=True)
        (OUTPUT / f"{path.stem}.quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    (OUTPUT / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows_out), encoding="utf-8")
    (OUTPUT / "summary.json").write_text(json.dumps({"rows": rows_out, "parser_version": PARSER_VERSION}, indent=2), encoding="utf-8")
    print("wrote", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
