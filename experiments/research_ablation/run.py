"""Fair budget ablation of the existing block builders.

This module does not retrain a model and does not change the exact solver,
the fee objective, or the ancestor baseline. Search-only budgets and
end-to-end budgets are stored as different fields.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import pandas as pd

from dck_pathwidth import SOLVER_VERSION, select_pathwidth_exact
from dependency_selector import select_dependency_fee_rate
from experiments.ml_local_search.run import ARTIFACT_DIR, load_move_ranker, training_instances
from fee_local_search import MAX_CANDIDATES_PER_ROUND, MAX_EVALUATED, select_fee_improving_local_search
from strategy_comparison import _capacity, _fingerprint, valid_revenue

ROOT = Path(__file__).resolve().parents[2]
LABELS_PATH = ROOT / "experiment_outputs" / "ml_local_search" / "labels.jsonl"
OUTPUT_DIR = ROOT / "experiment_outputs" / "research_ablation"
RANKER_PATH = ARTIFACT_DIR / "move_ranker.joblib"
BUDGETS = (0.1, 1.0)
EVALUATION_CAPS = (1, 12, 48)
REPETITIONS = 5
SIPA_REPETITIONS = 3
SEARCH_ALLOWANCE = 5.0


def audit_move_labels(path: Path = LABELS_PATH) -> dict[str, Any]:
    """Describe the saved move-ranker labels without fitting a new model."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_instance: dict[str, set[str]] = {}
    beneficial = 0
    invalid = 0
    nonbeneficial_valid = 0
    for row in rows:
        by_instance.setdefault(row["instance_id"], set()).add(row["split"])
        if row.get("valid") is not True:
            invalid += 1
        elif row.get("beneficial") is True:
            beneficial += 1
        else:
            nonbeneficial_valid += 1
    split_collisions = sorted(instance for instance, splits in by_instance.items() if len(splits) != 1)
    return {
        "path": str(path),
        "rows": len(rows),
        "instances": len(by_instance),
        "invalid_rows": invalid,
        "beneficial_rows": beneficial,
        "valid_nonbeneficial_rows": nonbeneficial_valid,
        "instances_in_multiple_splits": split_collisions,
        "selection_bias": (
            "Every saved row is a proposal the local-search generator already kept because its "
            "pre-validation accounting fee was strictly higher than the ancestor block. "
            "Proposals that fail that filter are absent, so the file does not contain non-beneficial candidates."
        ),
        "supports_a_generalization_claim": False,
        "reason": (
            "Pairwise training scores on this file only rank already-improving proposals. "
            "They do not show that the model rejects harmful moves or raises held-out block revenue."
        ),
    }


def _median(values: list[float]) -> Optional[float]:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    numbers.sort()
    return numbers[len(numbers) // 2]


def _spread(values: list[float]) -> dict[str, Optional[float]]:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return {"median": None, "min": None, "max": None, "count": 0}
    numbers.sort()
    return {"median": numbers[len(numbers) // 2], "min": numbers[0], "max": numbers[-1], "count": len(numbers)}


def _timed_ranker(ranker):
    stats = {"calls": 0, "seconds": 0.0}

    def wrapped(item: dict[str, Any]) -> float:
        started = perf_counter()
        try:
            return float(ranker(item))
        finally:
            stats["calls"] += 1
            stats["seconds"] += perf_counter() - started

    return wrapped, stats


def _pack_search(result: dict[str, Any], inference: dict[str, Any]) -> dict[str, Any]:
    validation = result.get("validation") or {}
    search = result.get("search") or {}
    runtime = result.get("runtime") or {}
    return {
        "valid_fee": valid_revenue(validation),
        "validity": validation.get("status"),
        "selected_count": len(result.get("txids") or []),
        "selected_size": validation.get("total_size"),
        "ancestor_seconds": runtime.get("baseline_seconds"),
        "search_seconds": runtime.get("search_seconds"),
        "api_wall_seconds": runtime.get("total_seconds"),
        "generated": search.get("candidates_generated"),
        "evaluated": search.get("candidates_evaluated"),
        "accepted": search.get("accepted_improvements"),
        "ml_applied": bool(search.get("ml_guidance_applied")),
        "guidance_error": search.get("guidance_error"),
        "inference_calls": inference["calls"],
        "inference_seconds": inference["seconds"],
        "stop_reason": search.get("stop_reason"),
    }


def _ancestor_observation(frame: pd.DataFrame, capacity: dict[str, Any]) -> dict[str, Any]:
    started = perf_counter()
    result = select_dependency_fee_rate(frame, capacity, trace_memory=False)
    elapsed = perf_counter() - started
    validation = result.get("validation") or {}
    return {
        "valid_fee": valid_revenue(validation),
        "validity": validation.get("status"),
        "selected_count": len(result.get("txids") or []),
        "selected_size": validation.get("total_size"),
        "ancestor_seconds": elapsed,
        "search_seconds": 0.0,
        "api_wall_seconds": elapsed,
        "generated": 0,
        "evaluated": 0,
        "accepted": 0,
        "ml_applied": False,
        "guidance_error": None,
        "inference_calls": 0,
        "inference_seconds": 0.0,
        "stop_reason": "ancestor_only",
    }


def _search_observation(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    budget: float,
    ranker,
    *,
    max_evaluated: int,
    order_full_batch: bool,
) -> dict[str, Any]:
    wrapped, stats = _timed_ranker(ranker) if ranker is not None else (None, {"calls": 0, "seconds": 0.0})
    result = select_fee_improving_local_search(
        frame,
        capacity,
        proposal="fee_rate",
        move_ranker=wrapped,
        order_full_batch=order_full_batch,
        max_evaluated=max_evaluated,
        max_candidates_per_round=MAX_CANDIDATES_PER_ROUND,
        runtime_budget_seconds=budget,
    )
    return _pack_search(result, stats)


def _aggregate(name: str, budget_definition: str, budget: float, runs: list[dict[str, Any]], **config: Any) -> dict[str, Any]:
    def column(key: str) -> list[float]:
        return [run.get(key) for run in runs]

    fees = column("valid_fee")
    inside = []
    for run in runs:
        if budget_definition == "end_to_end":
            elapsed = run.get("credited_end_to_end_seconds")
            inside.append(run.get("valid_fee") if elapsed is not None and elapsed <= budget else None)
        elif budget_definition == "search_only":
            elapsed = run.get("search_seconds")
            inside.append(run.get("valid_fee") if elapsed is not None and float(elapsed) <= budget + 1e-3 else None)
        else:
            inside.append(run.get("valid_fee"))
    return {
        "strategy": name,
        "budget_definition": budget_definition,
        "budget_seconds": budget,
        "repetitions": len(runs),
        "observed_valid_fee": _spread(fees),
        "fee_inside_budget": _spread(inside),
        "ancestor_seconds": _spread(column("ancestor_seconds")),
        "search_seconds": _spread(column("search_seconds")),
        "credited_end_to_end_seconds": _spread(column("credited_end_to_end_seconds")),
        "time_to_first_valid_seconds": _spread(column("ancestor_seconds")),
        "selected_count": _spread(column("selected_count")),
        "selected_size": _spread(column("selected_size")),
        "candidates_generated": _spread(column("generated")),
        "candidates_evaluated": _spread(column("evaluated")),
        "accepted_improvements": _spread(column("accepted")),
        "ml_inference_seconds": _spread(column("inference_seconds")),
        "ml_applied_runs": sum(1 for run in runs if run.get("ml_applied")),
        "guidance_errors": sorted({str(run.get("guidance_error")) for run in runs if run.get("guidance_error")}),
        "validity": sorted({str(run.get("validity")) for run in runs}),
        "config": config,
    }


def ablate_budgets(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    ranker,
    budgets: tuple[float, ...] = BUDGETS,
    *,
    repetitions: int = REPETITIONS,
) -> list[dict[str, Any]]:
    """Compare ancestor, disabled search, fee-rate search, and ML search.

    Search-only rows pass the budget to local search after the ancestor block
    is built inside that call. End-to-end rows spend the budget on ancestor
    construction first and give local search only the remainder.
    """
    rows = []
    ancestor_runs = [_ancestor_observation(frame, capacity) for _ in range(repetitions)]
    for run in ancestor_runs:
        run["credited_end_to_end_seconds"] = run["ancestor_seconds"]
    rows.append(_aggregate("ancestor_fee_rate", "ancestor_construction", 0.0, ancestor_runs, search_enabled=False))
    disabled = [_search_observation(frame, capacity, 0.0, None, max_evaluated=MAX_EVALUATED, order_full_batch=False) for _ in range(repetitions)]
    for run in disabled:
        run["credited_end_to_end_seconds"] = run["ancestor_seconds"]
    rows.append(_aggregate("local_search_disabled", "search_disabled", 0.0, disabled, max_evaluated=0, order_full_batch=False))
    for budget in budgets:
        for strategy, ranker_arg in (("fee_rate_local_search", None), ("ml_local_search_experimental", ranker)):
            search_runs = [
                _search_observation(frame, capacity, budget, ranker_arg, max_evaluated=MAX_EVALUATED, order_full_batch=False)
                for _ in range(repetitions)
            ]
            for run in search_runs:
                run["credited_end_to_end_seconds"] = None
            rows.append(_aggregate(
                strategy, "search_only", budget, search_runs,
                max_evaluated=MAX_EVALUATED, max_candidates_per_round=MAX_CANDIDATES_PER_ROUND, order_full_batch=False,
            ))
            end_runs = []
            for _ in range(repetitions):
                phase = _ancestor_observation(frame, capacity)
                remaining = budget - float(phase["ancestor_seconds"])
                if remaining <= 0:
                    phase["credited_end_to_end_seconds"] = phase["ancestor_seconds"]
                    phase["search_started"] = False
                    end_runs.append(phase)
                    continue
                search = _search_observation(
                    frame, capacity, remaining, ranker_arg, max_evaluated=MAX_EVALUATED, order_full_batch=False,
                )
                repeated_ancestor = search["ancestor_seconds"]
                search["repeated_ancestor_api_seconds"] = repeated_ancestor
                search["ancestor_seconds"] = phase["ancestor_seconds"]
                search["credited_end_to_end_seconds"] = float(phase["ancestor_seconds"]) + float(search["search_seconds"])
                search["search_started"] = True
                end_runs.append(search)
            rows.append(_aggregate(
                strategy, "end_to_end", budget, end_runs,
                max_evaluated=MAX_EVALUATED, order_full_batch=False,
                note="The public search call rebuilds the ancestor block. Credited end-to-end time is the first ancestor build plus the following search phase.",
            ))
    return rows


def ablate_caps(frame: pd.DataFrame, capacity: dict[str, Any], ranker, *, repetitions: int = 3) -> list[dict[str, Any]]:
    """Predefined evaluation caps. The cap is not chosen from these results."""
    rows = []
    for cap in EVALUATION_CAPS:
        for full_batch in (False, True):
            for strategy, ranker_arg in (("fee_rate_local_search", None), ("ml_local_search_experimental", ranker)):
                runs = [
                    _search_observation(
                        frame, capacity, SEARCH_ALLOWANCE, ranker_arg, max_evaluated=cap, order_full_batch=full_batch,
                    )
                    for _ in range(repetitions)
                ]
                for run in runs:
                    run["credited_end_to_end_seconds"] = None
                rows.append(_aggregate(
                    strategy, "search_only_evaluation_cap", SEARCH_ALLOWANCE, runs,
                    max_evaluated=cap, order_full_batch=full_batch,
                ))
    return rows


def exact_reference(frame: pd.DataFrame, capacity: dict[str, Any]) -> dict[str, Any]:
    if len(frame) > 8:
        return {"exactness": "unsupported", "valid_fee": None, "reason": "More than 8 transactions; no optimality gap is reported.", "solver_version": SOLVER_VERSION}
    result = select_pathwidth_exact(frame, capacity)
    exactness = result.get("exactness")
    fee = valid_revenue(result.get("validation"), optimal=result.get("optimal"), exactness=exactness)
    return {
        "exactness": exactness,
        "optimal": result.get("optimal"),
        "valid_fee": fee,
        "status": result.get("status"),
        "solver_version": SOLVER_VERSION,
        "reason": None if fee is not None else "No validated exact fee, so no optimality gap is reported.",
    }


def attach_exact_gap(rows: list[dict[str, Any]], exact: dict[str, Any]) -> None:
    exact_fee = exact.get("valid_fee")
    for row in rows:
        row["exact"] = exact
        observed = row["observed_valid_fee"]["median"]
        if exact_fee is None or observed is None:
            row["optimality_gap"] = None
        else:
            row["optimality_gap"] = float(exact_fee) - float(observed)


def audit_against_instances(instances: list[dict[str, Any]], labels: dict[str, Any]) -> dict[str, Any]:
    fingerprints = {item["instance_id"]: item["fingerprint"] for item in instances}
    saved = {}
    if LABELS_PATH.exists():
        for line in LABELS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                saved.setdefault(row["instance_id"], row["fingerprint"])
    mismatches = sorted(instance for instance, digest in saved.items() if fingerprints.get(instance) not in {None, digest})
    return {
        "label_audit": labels,
        "fingerprint_mismatches": mismatches,
        "held_out_instance_ids": [item["instance_id"] for item in instances if item["split"] == "test"],
    }


def decide(test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use held-out medians only. Search-only and end-to-end stay separate."""
    def pick(strategy: str, definition: str, budget: float) -> list[dict[str, Any]]:
        return [
            row for row in test_rows
            if row["strategy"] == strategy and row["budget_definition"] == definition and row["budget_seconds"] == budget
            and row.get("config", {}).get("max_evaluated", MAX_EVALUATED) == MAX_EVALUATED
            and row.get("config", {}).get("order_full_batch", False) is False
        ]

    def fee_of(row: dict[str, Any], field: str) -> Optional[float]:
        return row[field]["median"]

    findings = []
    retain_fee_rate = True
    retain_ml = False
    ml_improved = False
    for budget in BUDGETS:
        ancestor = {row["instance_id"]: fee_of(row, "observed_valid_fee") for row in pick("ancestor_fee_rate", "ancestor_construction", 0.0)}
        # ancestor budget is 0; match by instance from the single ancestor rows
        ancestor = {row["instance_id"]: fee_of(row, "observed_valid_fee") for row in test_rows if row["strategy"] == "ancestor_fee_rate"}
        for definition, field in (("search_only", "observed_valid_fee"), ("end_to_end", "fee_inside_budget")):
            fee_rate = pick("fee_rate_local_search", definition, budget)
            guided = pick("ml_local_search_experimental", definition, budget)
            guided_by_id = {row["instance_id"]: row for row in guided}
            for row in fee_rate:
                base = ancestor.get(row["instance_id"])
                current = fee_of(row, field)
                if base is None or current is None:
                    retain_fee_rate = retain_fee_rate and definition != "end_to_end"
                    findings.append({
                        "instance_id": row["instance_id"], "budget_definition": definition, "budget_seconds": budget,
                        "result": "no_fee_inside_budget" if current is None else "missing_ancestor",
                    })
                    continue
                if current + 1e-9 < base:
                    retain_fee_rate = False
                other = guided_by_id.get(row["instance_id"])
                guided_fee = None if other is None else fee_of(other, field)
                if guided_fee is not None and guided_fee > current + 1e-9:
                    ml_improved = True
                if guided_fee is not None and guided_fee + 1e-9 < current:
                    retain_ml = False
                    ml_improved = False
                findings.append({
                    "instance_id": row["instance_id"],
                    "budget_definition": definition,
                    "budget_seconds": budget,
                    "ancestor": base,
                    "fee_rate": current,
                    "ml": guided_fee,
                    "fee_rate_minus_ancestor": None if current is None else current - base,
                    "ml_minus_fee_rate": None if guided_fee is None or current is None else guided_fee - current,
                })
    fee_rate_gains = [item["fee_rate_minus_ancestor"] for item in findings if item.get("fee_rate_minus_ancestor") is not None]
    any_gain = any(value > 1e-9 for value in fee_rate_gains)
    any_loss = any(value < -1e-9 for value in fee_rate_gains)
    end_to_end_gains = [
        item["fee_rate_minus_ancestor"] for item in findings
        if item.get("budget_definition") == "end_to_end" and item.get("fee_rate_minus_ancestor") is not None and item["fee_rate_minus_ancestor"] > 1e-9
    ]
    if any_loss:
        fee_rate_decision = "Do not retain fee-rate local search: a held-out median fee was below the ancestor fee."
    elif any_gain:
        fee_rate_decision = (
            "Retain fee-rate local search as a bounded post-pass where the stated budget still has time after the ancestor block. "
            "It raised at least one held-out validated fee and did not lower the others in this matrix."
        )
    else:
        fee_rate_decision = "Fee-rate local search matched the ancestor fee on the held-out rows. It does not improve revenue in this matrix."
    if not end_to_end_gains:
        fee_rate_decision += " No held-out end-to-end budget in this matrix showed a higher fee inside the budget."
    ml_losses = [item for item in findings if item.get("ml_minus_fee_rate") is not None and item["ml_minus_fee_rate"] < -1e-9]
    ml_gains = [item for item in findings if item.get("ml_minus_fee_rate") is not None and item["ml_minus_fee_rate"] > 1e-9]
    if ml_gains and not ml_losses:
        ml_decision = "ML ordering raised a held-out fee inside the same budget definition. Review that row before any adoption."
        retain_ml = True
    else:
        ml_decision = "Keep ML proposal ordering experimental. It did not raise held-out validated fee over fee-rate ordering after its scoring cost."
        retain_ml = False
    return {
        "retain_fee_rate_local_search": bool(any_gain and not any_loss),
        "retain_ml_guidance": retain_ml,
        "introduce_parallelism": False,
        "fee_rate_decision": fee_rate_decision,
        "ml_decision": ml_decision,
        "parallelism_decision": "Do not add parallelism. This ablation did not identify a new parallelizable bottleneck with a fair speedup measurement.",
        "comparisons": findings,
        "ml_improved_flag_unused": ml_improved,
    }


def _instance_record(item: dict[str, Any], rows: list[dict[str, Any]], exact: Optional[dict[str, Any]]) -> dict[str, Any]:
    if exact is not None:
        attach_exact_gap(rows, exact)
    for row in rows:
        row["instance_id"] = item["instance_id"]
        row["split"] = item["split"]
        row["fingerprint"] = item["fingerprint"]
        row["capacity_vb"] = item["capacity"]
    return {"instance_id": item["instance_id"], "split": item["split"], "fingerprint": item["fingerprint"], "capacity_vb": item["capacity"], "rows": rows}


def run_frozen_matrix(ranker, *, repetitions: int = REPETITIONS) -> list[dict[str, Any]]:
    records = []
    for item in training_instances():
        if item["split"] != "test":
            continue
        capacity = _capacity(item["capacity"])
        rows = ablate_budgets(item["frame"], capacity, ranker, repetitions=repetitions)
        rows.extend(ablate_caps(item["frame"], capacity, ranker, repetitions=min(3, repetitions)))
        exact = exact_reference(item["frame"], capacity)
        records.append(_instance_record(item, rows, exact))
    return records


def run_sipa(ranker, *, repetitions: int = SIPA_REPETITIONS) -> list[dict[str, Any]]:
    from sipa_mempool import load_first_snapshot

    records = []
    for path in sorted(ROOT.glob("data/sipa_mempool/*.dat.xz")):
        snapshot_rows, report = load_first_snapshot(path)
        frame = pd.DataFrame(snapshot_rows)
        item = {
            "instance_id": path.name,
            "split": "historical_snapshot",
            "fingerprint": _fingerprint(frame),
            "capacity": 1_000_000,
            "frame": frame,
        }
        capacity = _capacity(1_000_000)
        rows = ablate_budgets(frame, capacity, ranker, repetitions=repetitions)
        exact = {
            "exactness": "unsupported",
            "valid_fee": None,
            "solver_version": SOLVER_VERSION,
            "reason": "These snapshots have far more than 8 transactions. No optimality gap is reported.",
        }
        record = _instance_record(item, rows, exact)
        record["transactions"] = len(snapshot_rows)
        record["snapshot_time_utc"] = report.get("snapshot_time_utc")
        record["source_sha256"] = report.get("sha256")
        record["limitations"] = [
            "Historical DepGraph snapshot, not a claim that the transactions formed one live mining mempool.",
            report.get("conflict_note"),
            "Prototype validation is not Bitcoin consensus or script validation.",
            "Capacity is the project's 1,000,000 vB experimental cap, not the 4,000,000 weight consensus limit.",
        ]
        records.append(record)
    return records


def _versions() -> dict[str, str]:
    import joblib
    import numpy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "solver_version": SOLVER_VERSION,
    }


def render_report(summary: dict[str, Any]) -> str:
    decision = summary["decision"]
    lines = [
        "# Research-direction ablation",
        "",
        "Observed results, limitations, and the decision are separate.",
        "",
        "## Question",
        "",
        "Can a dependency-aware builder raise validated fee revenue over ancestor fee-rate under a stated computation budget?",
        "",
        "## Budget definitions",
        "",
        "Search-only time starts after the ancestor block inside `select_fee_improving_local_search`.",
        "End-to-end time starts at ancestor construction. If that construction uses the whole budget, local search is not treated as having met the budget.",
        "A search-only fee is not compared with an end-to-end budget.",
        "",
        "## Label audit",
        "",
        summary["label_audit"]["selection_bias"],
        summary["label_audit"]["reason"],
        f"Rows {summary['label_audit']['rows']}; beneficial {summary['label_audit']['beneficial_rows']}; valid but not beneficial {summary['label_audit']['valid_nonbeneficial_rows']}; invalid {summary['label_audit']['invalid_rows']}.",
        "",
        "## Decision",
        "",
        decision["fee_rate_decision"],
        decision["ml_decision"],
        decision["parallelism_decision"],
        "",
        "The default comparison uses evaluation cap 48 and does not rank the batch before truncation. "
        "The separate cap of one validation is reported below and is not the production setting.",
        "",
        "## Held-out fees",
        "",
        "| Instance | Budget | Definition | Ancestor | Fee-rate | ML |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for item in decision["comparisons"]:
        if "ancestor" not in item:
            lines.append(f"| {item['instance_id']} | {item['budget_seconds']} | {item['budget_definition']} |  |  | {item['result']} |")
            continue
        lines.append(
            f"| {item['instance_id']} | {item['budget_seconds']} | {item['budget_definition']} | {item['ancestor']} | {item['fee_rate']} | {item['ml']} |"
        )
    lines.extend(["", "## Evaluation caps", "", "Caps were fixed at 1, 12, and 48 before the run. A 5 s search allowance was used so the cap, not the clock, was the intended limit.", ""])
    for record in summary.get("frozen_test") or []:
        for row in record["rows"]:
            if row["budget_definition"] != "search_only_evaluation_cap" or row["config"].get("max_evaluated") != 1:
                continue
            lines.append(
                f"- {record['instance_id']} cap 1, full batch {row['config']['order_full_batch']}, {row['strategy']}: "
                f"median fee {row['observed_valid_fee']['median']}, exact gap {row.get('optimality_gap')}, "
                f"inference median {row['ml_inference_seconds']['median']} s."
            )
    lines.extend(["", "## Sipa snapshots", ""])
    for record in summary.get("sipa") or []:
        ancestor = next(row for row in record["rows"] if row["strategy"] == "ancestor_fee_rate")
        clock = ancestor["ancestor_seconds"]
        lines.append(
            f"- {record['instance_id']}: {record['transactions']} transactions, fingerprint `{record['fingerprint']}`, "
            f"ancestor median {clock['median']:.3f} s (min {clock['min']:.3f}, max {clock['max']:.3f}), "
            f"validated fee {ancestor['observed_valid_fee']['median']}, selected {ancestor['selected_count']['median']} txs / {ancestor['selected_size']['median']} vB."
        )
        for budget in BUDGETS:
            if clock["median"] > budget:
                lines.append(f"  The {budget:.1f} s end-to-end budget ends before this ancestor block exists.")
        for row in record["rows"]:
            if row["budget_definition"] != "search_only":
                continue
            lines.append(
                f"  Search-only {row['budget_seconds']} s {row['strategy']}: observed fee {row['observed_valid_fee']['median']}, "
                f"search median {row['search_seconds']['median']:.3f} s, generated {row['candidates_generated']['median']}, "
                f"evaluated {row['candidates_evaluated']['median']}, ML applied {row['ml_applied_runs']}/{row['repetitions']}."
            )
    lines.extend([
        "",
        "## Limitations",
        "",
        "The move-ranker file contains only proposals that already looked fee-improving before validation. The model was not retrained.",
        "Sipa dumps use synthetic output indexes. A passing conflict check does not describe mempool conflicts, and the runs are not consensus blocks.",
        "Exact gaps appear only when the pathwidth solver finished and validation passed.",
        "",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    labels = audit_move_labels()
    instances = training_instances()
    cold_started = perf_counter()
    try:
        ranker = load_move_ranker(RANKER_PATH)
        load_error = None
    except (OSError, FileNotFoundError, ValueError) as exc:
        ranker = None
        load_error = f"{type(exc).__name__}: {exc}"
    cold_load_seconds = None if ranker is None else perf_counter() - cold_started
    frozen = run_frozen_matrix(ranker)
    sipa = run_sipa(ranker)
    test_rows = [row for record in frozen for row in record["rows"]]
    decision = decide(test_rows)
    summary = {
        "question": "Does a dependency-aware builder raise validated fee over ancestor fee-rate under a stated budget?",
        "configurations": {
            "budgets_seconds": list(BUDGETS),
            "evaluation_caps": list(EVALUATION_CAPS),
            "default_max_evaluated": MAX_EVALUATED,
            "default_max_candidates_per_round": MAX_CANDIDATES_PER_ROUND,
            "repetitions_frozen": REPETITIONS,
            "repetitions_sipa": SIPA_REPETITIONS,
            "ranker_path": str(RANKER_PATH),
            "ranker_load_error": load_error,
            "cold_model_load_seconds": cold_load_seconds,
            "model_retrained": False,
        },
        "versions": _versions(),
        "provenance": audit_against_instances(instances, labels),
        "label_audit": labels,
        "frozen_test": frozen,
        "sipa": sipa,
        "decision": decision,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "REPORT.md").write_text(render_report(summary), encoding="utf-8")
    print(json.dumps({
        "retain_fee_rate_local_search": decision["retain_fee_rate_local_search"],
        "retain_ml_guidance": decision["retain_ml_guidance"],
        "label_rows": labels["rows"],
        "beneficial_rows": labels["beneficial_rows"],
        "valid_nonbeneficial_rows": labels["valid_nonbeneficial_rows"],
        "fee_rate_decision": decision["fee_rate_decision"],
        "ml_decision": decision["ml_decision"],
    }, indent=2))


if __name__ == "__main__":
    main()
