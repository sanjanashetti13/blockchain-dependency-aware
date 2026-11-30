"""Reproducible synthetic-mempool experiments.

The script writes only under experiment_outputs/synthetic_mempool. It does not
call the API on port 8000 and does not read or write the scalability grid.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dck_pathwidth import select_pathwidth_exact
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from synthetic_mempool import best_fee_by_enumeration, simulate_mempool


OUT = ROOT / "experiment_outputs" / "synthetic_mempool"
FORBIDDEN = ROOT / "experiment_outputs" / "scalability_primary" / "rows.jsonl"


def _capacity(limit: int) -> dict:
    return {"column": "vsize_vb", "unit": "vB", "limit": int(limit)}


def _row(dataset: dict, information: str, method: str, result: dict | None, *, note: str | None = None) -> dict:
    eligibility = (result or {}).get("eligibility") or {}
    validation = (result or {}).get("validation") or {}
    runtime = (result or {}).get("runtime") or {}
    decomposition = (result or {}).get("decomposition") or {}
    fee = None if result is None else result.get("total_fee_satoshis")
    size = None if result is None else result.get("total_size")
    limit = dataset["capacity_vb"]
    status = None if result is None else result.get("status") or result.get("exactness")
    selected = eligibility.get("selected_transactions")
    if status == "not_run" or result is None:
        selected = None
    elif selected is None and status == "success":
        chosen = result.get("txids") or result.get("optimal_txids") or []
        selected = len(chosen)
    return {
        "dataset_id": dataset["dataset_id"],
        "phase": dataset["phase"],
        "structure": dataset["structure"],
        "n": dataset["n"],
        "seed": dataset["seed"],
        "dependency_visibility": dataset["dependency_visibility"],
        "information": information,
        "method": method,
        "status": status,
        "optimal": False if result is None else bool(result.get("optimal")),
        "eligible_transactions": eligibility.get("eligible_transactions", result.get("eligible_transactions") if result else None),
        "excluded_transactions": eligibility.get("excluded_transactions"),
        "exclusion_reasons": eligibility.get("exclusion_reasons"),
        "selected_transactions": selected,
        "total_fee_satoshis": fee if result is None or "optimal_fee_satoshis" not in result else result.get("optimal_fee_satoshis"),
        "total_size": size,
        "capacity_vb": limit,
        "utilization": None if size is None else float(size) / float(limit),
        "runtime_seconds": runtime.get("total_seconds"),
        "peak_memory_bytes": runtime.get("peak_memory_bytes") or runtime.get("peak_traced_bytes"),
        "validation_status": validation.get("status"),
        "dependency_order_valid": validation.get("dependency_order_valid"),
        "conflict_free": validation.get("conflict_free"),
        "exactness": None if result is None else result.get("exactness"),
        "pathwidth": decomposition.get("width"),
        "dp_state_count": runtime.get("state_count"),
        "solver_status": None if result is None else result.get("status"),
        "note": note,
        "label": "Synthetic Data — Not Live Bitcoin Mempool Data",
    }


def _fee(frame, capacity: dict) -> dict:
    graph = build_dependency_graph(frame)
    return select_dependency_fee_rate(frame, capacity, graph)


def _enumerate(frame, capacity_vb: int) -> dict:
    if len(frame) > 16:
        return {"status": "not_run", "optimal": False, "reason": "Enumeration is limited to 16 transactions."}
    found = best_fee_by_enumeration(frame, capacity_vb)
    found["status"] = "success"
    found["total_fee_satoshis"] = found["optimal_fee_satoshis"]
    found["txids"] = found["optimal_txids"]
    return found


def main() -> None:
    if not FORBIDDEN.is_file():
        raise SystemExit("Refusing to run because the preserved scalability rows file is missing.")
    before = FORBIDDEN.read_bytes()
    OUT.mkdir(parents=True, exist_ok=True)
    plans = [
        {"phase": "fixture", "n": 8, "structure": "deep_chain", "visibility": 1.0, "capacity": 20, "vsize": (2, 2), "fee": (10, 40)},
        {"phase": "fixture", "n": 12, "structure": "mixed", "visibility": 0.5, "capacity": 800, "vsize": (100, 140), "fee": (50, 400)},
    ]
    for visibility in (1.0, 0.95, 0.8, 0.5, 0.25):
        plans.append({
            "phase": "scale",
            "n": 1000,
            "structure": "mixed",
            "visibility": visibility,
            "capacity": 80_000,
            "vsize": (100, 250),
            "fee": (50, 2000),
        })
    for size in (5000, 10000):
        for structure in ("mixed", "independent"):
            for visibility in (1.0, 0.5):
                plans.append({
                    "phase": "scale",
                    "n": size,
                    "structure": structure,
                    "visibility": visibility,
                    "capacity": 80_000,
                    "vsize": (100, 250),
                    "fee": (50, 2000),
                })
    rows = []
    datasets = []
    for plan in plans:
        observed, ground, truth = simulate_mempool(
            plan["n"],
            71001,
            structure=plan["structure"],
            dependency_visibility=plan["visibility"],
            capacity_vb=plan["capacity"],
            vsize_low=plan["vsize"][0],
            vsize_high=plan["vsize"][1],
            fee_low=plan["fee"][0],
            fee_high=plan["fee"][1],
        )
        report = truth["observation_report"]
        dataset = {
            "phase": plan["phase"],
            "dataset_id": report["dataset_id"],
            "structure": plan["structure"],
            "n": plan["n"],
            "seed": 71001,
            "dependency_visibility": plan["visibility"],
            "capacity_vb": plan["capacity"],
            "ground_truth_edges": report["ground_truth_edges"],
            "kept_visible": report["kept_visible"],
            "unresolved_parents": report["unresolved_parents"],
            "unavailable_bodies": report["unavailable_bodies"],
            "lookup_failures": report["lookup_failures"],
            "confirmed_external_parents": report["confirmed_external_parents"],
            "label": report["label"],
        }
        datasets.append(dataset)
        capacity = _capacity(plan["capacity"])
        observed_fee = _fee(observed, capacity)
        full_fee = _fee(ground, capacity)
        observed_row = _row(dataset, "observed", "dependency_fee", observed_fee)
        full_row = _row(dataset, "full", "dependency_fee", full_fee, note="Full-information heuristic. Not an oracle and not available to the observed-information builder.")
        observed_fee_value = observed_fee.get("total_fee_satoshis")
        full_fee_value = full_fee.get("total_fee_satoshis")
        if observed_fee_value is not None and full_fee_value is not None:
            observed_row["information_loss_fee_satoshis"] = float(full_fee_value) - float(observed_fee_value)
            observed_row["information_loss_eligible"] = int((full_fee.get("eligibility") or {}).get("eligible_transactions") or 0) - int((observed_fee.get("eligibility") or {}).get("eligible_transactions") or 0)
        else:
            observed_row["information_loss_fee_satoshis"] = None
            observed_row["information_loss_eligible"] = None
        rows.append(observed_row)
        rows.append(full_row)
        rows.append(_row(
            dataset,
            "observed",
            "dependency_ml",
            None,
            note="Skipped. Synthetic rows do not include a validated feature matrix, so no ML score was fabricated.",
        ))
        if plan["n"] <= 16:
            exact = select_pathwidth_exact(observed, capacity, time_limit_seconds=5)
            enumeration = _enumerate(observed, plan["capacity"])
            exact_row = _row(dataset, "observed", "pathwidth_exact", exact)
            enum_row = _row(dataset, "observed", "enumeration", enumeration, note="Brute-force optimum on the observed frame only.")
            if exact.get("exactness") == "exact" and exact.get("total_fee_satoshis") is not None and observed_fee_value is not None:
                exact_row["optimization_loss_fee_satoshis"] = float(exact["total_fee_satoshis"]) - float(observed_fee_value)
            rows.append(exact_row)
            rows.append(enum_row)
        elif plan["n"] <= 1000:
            limited = select_pathwidth_exact(observed, capacity, time_limit_seconds=2)
            if limited.get("status") == "success":
                raise SystemExit("A large pathwidth call returned success; the bounded experiment expected an explicit non-exact status.")
            rows.append(_row(dataset, "observed", "pathwidth_exact", limited, note="Recorded with its real solver status. Not labeled optimal."))
        else:
            rows.append(_row(
                dataset,
                "observed",
                "pathwidth_exact",
                {"status": "not_run", "optimal": False, "exactness": "not_run", "txids": [], "total_fee_satoshis": None},
                note="Not run above 1,000 transactions. Absence of a result is not an optimal fee.",
            ))
        print(dataset["dataset_id"], "eligible", (observed_fee.get("eligibility") or {}).get("eligible_transactions"), flush=True)
    (OUT / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (OUT / "datasets.json").write_text(json.dumps(datasets, indent=2), encoding="utf-8")
    fee_rows = [row for row in rows if row["method"] == "dependency_fee" and row["information"] == "observed"]
    losses = [row["information_loss_fee_satoshis"] for row in fee_rows if row.get("information_loss_fee_satoshis") is not None]
    summary = {
        "label": "Synthetic Data — Not Live Bitcoin Mempool Data",
        "seed": 71001,
        "datasets": len(datasets),
        "rows": len(rows),
        "ml_scored_rows": 0,
        "ml_note": "No synthetic ML scores were created.",
        "information_loss_definition": "Full-information ancestor fee-rate fee minus observed-information ancestor fee-rate fee, in satoshis. This is information loss, not a claim that the full-information fee is achievable from the observed frame.",
        "optimization_loss_definition": "Exact observed-information fee minus ancestor fee-rate fee on the same observed frame. Recorded only where the exact solver completed.",
        "observed_fee_rows": len(fee_rows),
        "information_loss_fee_min": None if not losses else min(losses),
        "information_loss_fee_max": None if not losses else max(losses),
        "positive_information_loss_rows": sum(1 for value in losses if value > 0),
        "pathwidth_exact_rows": sum(1 for row in rows if row["method"] == "pathwidth_exact" and row.get("exactness") == "exact"),
        "pathwidth_non_exact_rows": sum(1 for row in rows if row["method"] == "pathwidth_exact" and row.get("exactness") != "exact"),
        "note": "These figures describe generated graphs. They are not Bitcoin mempool measurements and are not comparable to the live snapshot or the 90-cell scalability grid.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if FORBIDDEN.read_bytes() != before:
        raise SystemExit("The scalability rows file changed.")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
