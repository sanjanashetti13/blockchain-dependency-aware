"""Mechanism pass for the delay-trained AI block versus ancestor fee-rate.

Uses the existing builders only. Writes experiment_outputs/delay_vs_fee_mechanism/.
Protocol: docs/FINAL_EXPERIMENT_PROTOCOL.md. No new selector.
"""

from __future__ import annotations

import json
import statistics
import sys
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

OUTPUT = ROOT / "experiment_outputs" / "delay_vs_fee_mechanism"
FILES = [
    ROOT / "data" / "sipa_mempool" / "20251011_60s.dat.xz",
    ROOT / "data" / "sipa_mempool" / "20260215_60s.dat.xz",
]


def median_rate(frame: pd.DataFrame, ids: list[str]) -> float | None:
    if not ids:
        return None
    chosen = frame[frame["txid"].astype(str).isin(ids)]
    rates = pd.to_numeric(chosen["fee"], errors="coerce") / pd.to_numeric(chosen["vsize_vb"], errors="coerce")
    rates = rates.replace([float("inf"), float("-inf")], pd.NA).dropna()
    if rates.empty:
        return None
    return float(statistics.median(rates.tolist()))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _regressor, ranker, calibrator, features = load_active_models()
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": BLOCK_SIZE_LIMIT}
    rows = []
    for path in FILES:
        parse_started = perf_counter()
        records, quality = load_first_snapshot(path)
        parse_seconds = perf_counter() - parse_started
        frame = pd.DataFrame(records)
        graph_started = perf_counter()
        graph = build_dependency_graph(frame)
        graph_seconds = perf_counter() - graph_started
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
            "miner": (miner_ids, miner_validation, miner_seconds, "invalid_selection" if miner_validation.get("status") not in {"pass", "empty"} else "success"),
            "current_ai": (list(ai.get("txids") or []), ai.get("validation") or {}, (ai.get("runtime") or {}).get("total_seconds"), ai.get("status")),
            "ancestor_fee_rate": (list(ancestor.get("txids") or []), ancestor.get("validation") or {}, (ancestor.get("runtime") or {}).get("total_seconds"), ancestor.get("status")),
        }
        valid_ids = {}
        for name, (ids, validation, seconds, status) in arms.items():
            passed = validation.get("status") in {"pass", "empty"}
            fee = validation.get("total_fee_satoshis") if passed else None
            size = validation.get("total_size") if passed else None
            valid_ids[name] = ids if passed else []
            rows.append({
                "snapshot_time_utc": quality["snapshot_time_utc"],
                "sha256": file_sha256(path),
                "parser_version": PARSER_VERSION,
                "parsed_transactions": quality["parsed_transactions"],
                "strategy": name,
                "status": status,
                "validation_status": validation.get("status"),
                "valid_fee_satoshis": None if fee is None else int(round(float(fee))),
                "tx_count": None if not passed else len(ids),
                "total_size_vb": None if size is None else float(size),
                "capacity_utilization": None if size is None else float(size) / float(BLOCK_SIZE_LIMIT),
                "median_selected_fee_per_vb": None if not passed else median_rate(frame, ids),
                "order_violations": len(validation.get("order_violations") or []),
                "selection_seconds": seconds,
                "parse_seconds": round(parse_seconds, 6),
                "graph_seconds": round(graph_seconds, 6),
                "optimal": False,
                "consensus_validation": False,
            })
        ai_set = set(valid_ids["current_ai"])
        ancestor_set = set(valid_ids["ancestor_fee_rate"])
        only_ai = sorted(ai_set - ancestor_set)
        only_ancestor = sorted(ancestor_set - ai_set)
        both = sorted(ai_set & ancestor_set)
        rows.append({
            "snapshot_time_utc": quality["snapshot_time_utc"],
            "sha256": file_sha256(path),
            "strategy": "set_comparison",
            "both_count": len(both),
            "only_ai_count": len(only_ai),
            "only_ancestor_count": len(only_ancestor),
            "median_fee_per_vb_both": median_rate(frame, both),
            "median_fee_per_vb_only_ai": median_rate(frame, only_ai),
            "median_fee_per_vb_only_ancestor": median_rate(frame, only_ancestor),
        })
        print(quality["snapshot_time_utc"], "only_ai", len(only_ai), "only_ancestor", len(only_ancestor), flush=True)
    (OUTPUT / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (OUTPUT / "summary.json").write_text(json.dumps({"protocol": "docs/FINAL_EXPERIMENT_PROTOCOL.md", "rows": rows}, indent=2), encoding="utf-8")
    print("wrote", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
