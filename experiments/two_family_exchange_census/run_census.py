"""Score the frozen small grids and, under an explicit bound, seed 13001.

Development and held-out rows are written separately. The exchange rule is
not edited from held-out fees.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dck_pathwidth import select_pathwidth_exact
from experiments.two_family_exchange_census.census import (
    EVALUATION_BUDGET,
    TIME_BUDGET_SECONDS,
    enumerate_two_family_exchanges,
)
from fee_local_search import select_fee_improving_local_search
from strategy_comparison import valid_revenue
from synthetic_mempool import best_fee_by_enumeration, generate_synthetic_mempool

OUT = ROOT / "experiment_outputs" / "two_family_exchange_census"
DEV_SEEDS = tuple(range(51011, 51019))
HOLD_SEEDS = tuple(range(61011, 61019))
SPECS = (
    ("independent", dict(n=8, max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)),
    ("chain", dict(n=8, max_depth=20, fanout=1, independent_fraction=0.0, conflict_rate=0.0)),
    ("branch", dict(n=8, max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.0)),
    ("conflicts", dict(n=8, max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.5)),
)
CAPACITIES = (12, 20)
MIN_MEDIAN_PERCENT = 0.1
PILOT_SEED = 13001
PILOT_N = 20_000
PILOT_CAPACITY = 1_000_000
PLANS = (
    {"name": "independent", "max_depth": 0, "fanout": 1, "independent_fraction": 1.0, "conflict_rate": 0.0},
    {"name": "deep", "max_depth": 6, "fanout": 2, "independent_fraction": 0.2, "conflict_rate": 0.0},
    {"name": "conflicts", "max_depth": 3, "fanout": 3, "independent_fraction": 0.5, "conflict_rate": 0.12},
    {"name": "mixed", "max_depth": 4, "fanout": 3, "independent_fraction": 0.4, "conflict_rate": 0.06},
)
RANKER = ROOT / "experiments" / "ml_local_search" / "artifacts" / "move_ranker.joblib"
NAMED = "branch-cap12-seed51013"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _capacity(limit: int) -> dict:
    return {"column": "vsize_vb", "unit": "vB", "limit": int(limit)}


def _percent(new, base):
    if new is None or base in (None, 0):
        return None
    return 100.0 * (float(new) - float(base)) / float(base)


def _row(name, split, seed, n, capacity, generator, *, bounded: bool):
    frame, truth = generate_synthetic_mempool(
        n, seed, capacity_vb=capacity, fee_low=3, fee_high=40, vsize_low=2, vsize_high=6, **generator,
    )
    cap = _capacity(capacity)
    current = select_fee_improving_local_search(frame, cap, proposal="fee_rate")
    census = enumerate_two_family_exchanges(
        frame,
        cap,
        max_validations=EVALUATION_BUDGET if bounded else None,
        time_limit_seconds=TIME_BUDGET_SECONDS if bounded else None,
    )
    exact = select_pathwidth_exact(frame, cap, time_limit_seconds=3.0)
    exact_ok = exact.get("optimal") is True and exact.get("exactness") == "exact" and exact.get("status") == "success"
    exact_fee = valid_revenue(exact.get("validation"), optimal=True, exactness="exact") if exact_ok else None
    oracle = best_fee_by_enumeration(frame, capacity) if exact_ok and len(frame) <= 16 else None
    current_fee = valid_revenue(current.get("validation"))
    best = census.get("best_fee_satoshis")
    return {
        "name": name,
        "split": split,
        "seed": int(seed),
        "structure": name.split("-")[0],
        "transactions": int(len(frame)),
        "capacity_vb": int(capacity),
        "edges": len(truth["edges"]),
        "conflict_groups": len(truth["conflicts"]),
        "ancestor_fee_satoshis": census.get("baseline_fee_satoshis"),
        "local_search_fee_satoshis": current_fee,
        "local_search_pair_removal": (current.get("search") or {}).get("pair_removal"),
        "exchange_fee_satoshis": best,
        "exchange_delta_satoshis": census.get("best_delta_satoshis"),
        "exchange_percent_vs_ancestor": _percent(best, census.get("baseline_fee_satoshis")),
        "exchange_minus_local_search": None if best is None or current_fee is None else float(best) - float(current_fee),
        "exact_fee_satoshis": exact_fee,
        "exact_status": exact.get("status"),
        "exactness": exact.get("exactness"),
        "exact_gap_after_exchange": None if exact_fee is None or best is None else float(exact_fee) - float(best),
        "closes_exact_gap": bool(exact_fee is not None and best is not None and abs(float(exact_fee) - float(best)) <= 1e-9),
        "enumeration_matches_exact": None if oracle is None or exact_fee is None else float(oracle["optimal_fee_satoshis"]) == float(exact_fee),
        "census": {key: census[key] for key in (
            "status", "stop_reason", "complete", "generated", "structural_rejects", "invalid",
            "valid_non_positive", "improving", "distinct_blocks", "distinct_improving_blocks",
            "validations", "within_evaluation_budget", "within_time_budget",
            "improving_within_search_budget", "generation_seconds", "validation_seconds",
            "total_seconds", "best_removed", "best_added", "best_validation_status", "best_size",
            "baseline_size",
        )},
        "above_local_search": bool(best is not None and current_fee is not None and float(best) > float(current_fee) + 1e-9),
        "below_local_search": bool(best is not None and current_fee is not None and float(best) + 1e-9 < float(current_fee)),
    }


def _summarize(rows):
    improving = [row for row in rows if (row["exchange_delta_satoshis"] or 0) > 1e-9]
    return {
        "instances": len(rows),
        "complete": sum(1 for row in rows if row["census"]["complete"]),
        "incomplete": [row["name"] for row in rows if not row["census"]["complete"]],
        "instances_with_improving_exchange": len(improving),
        "above_local_search": [row["name"] for row in rows if row["above_local_search"]],
        "below_local_search": [row["name"] for row in rows if row["below_local_search"]],
        "closes_exact_gap": sum(1 for row in rows if row["closes_exact_gap"]),
        "exact_compared": sum(1 for row in rows if row["exact_fee_satoshis"] is not None),
        "exact_gap_remains": [
            {"name": row["name"], "gap_satoshis": row["exact_gap_after_exchange"]}
            for row in rows
            if row["exact_gap_after_exchange"] is not None and row["exact_gap_after_exchange"] > 1e-9
        ],
        "enumeration_mismatches": [row["name"] for row in rows if row["enumeration_matches_exact"] is False],
        "invalid_best_blocks": [row["name"] for row in rows if row["census"]["best_validation_status"] not in {"pass", "empty", None}],
        "generated": sum(row["census"]["generated"] for row in rows),
        "invalid_exchanges": sum(row["census"]["invalid"] for row in rows),
        "valid_non_positive": sum(row["census"]["valid_non_positive"] for row in rows),
        "improving_exchanges": sum(row["census"]["improving"] for row in rows),
        "improving_within_search_budget": sum(row["census"]["improving_within_search_budget"] for row in rows),
        "pair_removal_enabled": any(row["local_search_pair_removal"] for row in rows),
    }


def _pilot():
    rows = []
    for plan in PLANS:
        frame, _truth = generate_synthetic_mempool(
            PILOT_N, PILOT_SEED, capacity_vb=PILOT_CAPACITY,
            max_depth=plan["max_depth"], fanout=plan["fanout"],
            independent_fraction=plan["independent_fraction"], conflict_rate=plan["conflict_rate"],
        )
        cap = _capacity(PILOT_CAPACITY)
        current = select_fee_improving_local_search(frame, cap, proposal="fee_rate")
        census = enumerate_two_family_exchanges(
            frame, cap, max_validations=EVALUATION_BUDGET, time_limit_seconds=TIME_BUDGET_SECONDS,
        )
        exact = select_pathwidth_exact(frame, cap, time_limit_seconds=1.0)
        current_fee = valid_revenue(current.get("validation"))
        best = census.get("best_fee_satoshis")
        ancestor = census.get("baseline_fee_satoshis")
        row = {
            "plan": plan["name"],
            "n": PILOT_N,
            "seed": PILOT_SEED,
            "capacity_vb": PILOT_CAPACITY,
            "ancestor_fee_satoshis": ancestor,
            "local_search_fee_satoshis": current_fee,
            "exchange_fee_satoshis": best,
            "exchange_percent_vs_ancestor": _percent(best, ancestor),
            "exchange_minus_local_search": None if best is None or current_fee is None else float(best) - float(current_fee),
            "exact_status": exact.get("status"),
            "exactness": exact.get("exactness"),
            "exact_fee_satoshis": None,
            "census": {key: census[key] for key in (
                "status", "stop_reason", "complete", "generated", "structural_rejects", "invalid",
                "valid_non_positive", "improving", "distinct_blocks", "distinct_improving_blocks",
                "validations", "improving_within_search_budget", "generation_seconds",
                "validation_seconds", "total_seconds", "best_validation_status",
            )},
        }
        rows.append(row)
        print(json.dumps({"pilot": plan["name"], "complete": census["complete"], "stop": census["stop_reason"], "improving": census["improving"], "best": best, "ancestor": ancestor, "local": current_fee}), flush=True)
    gains = [row["exchange_percent_vs_ancestor"] for row in rows if row["exchange_percent_vs_ancestor"] is not None and row["census"]["complete"]]
    return {
        "seed": PILOT_SEED,
        "bounded": True,
        "evaluation_budget": EVALUATION_BUDGET,
        "time_budget_seconds": TIME_BUDGET_SECONDS,
        "note": (
            "Each plan stops at 48 validations or 8 seconds. An incomplete plan with "
            "no improving exchange is an unfinished prefix, not a measured zero."
        ),
        "rows": rows,
        "complete_plans": sum(1 for row in rows if row["census"]["complete"]),
        "median_percent_on_complete_plans": None if not gains else float(statistics.median(gains)),
        "bar_applicable": all(row["census"]["complete"] for row in rows),
    }


def main() -> None:
    before = _sha256(RANKER)
    rows = []
    for structure, spec in SPECS:
        generator = {key: value for key, value in spec.items() if key != "n"}
        count = int(spec["n"])
        for capacity in CAPACITIES:
            for split, seeds in (("development", DEV_SEEDS), ("held_out", HOLD_SEEDS)):
                for seed in seeds:
                    name = f"{structure}-cap{capacity}-seed{seed}"
                    rows.append(_row(name, split, seed, count, capacity, generator, bounded=False))
    pilot = _pilot()
    after = _sha256(RANKER)
    development = _summarize([row for row in rows if row["split"] == "development"])
    held_out = _summarize([row for row in rows if row["split"] == "held_out"])
    named = next(row for row in rows if row["name"] == NAMED)
    practical_go = bool(
        pilot["bar_applicable"]
        and pilot["median_percent_on_complete_plans"] is not None
        and pilot["median_percent_on_complete_plans"] >= MIN_MEDIAN_PERCENT
        and development["below_local_search"] == []
        and held_out["below_local_search"] == []
    )
    summary = {
        "decision": "GO" if practical_go else "NO-GO",
        "reason": (
            "practical_bar_met"
            if practical_go
            else "The 0.1 percent bar applies only to a finished practical run, and this census does not clear a promotion case from the toy grids."
        ),
        "ranker_sha256_before": before,
        "ranker_sha256_after": after,
        "ranker_unchanged": before == after == "e013e865fc1772d8c886cbb31e3d24f53fa00553a3c8d48a38f7df3887930bd0",
        "pair_removal_default_observed": not (development["pair_removal_enabled"] or held_out["pair_removal_enabled"]),
        "named_case": {
            "name": NAMED,
            "ancestor": named["ancestor_fee_satoshis"],
            "local_search": named["local_search_fee_satoshis"],
            "exchange": named["exchange_fee_satoshis"],
            "exact": named["exact_fee_satoshis"],
            "closes_exact_gap": named["closes_exact_gap"],
            "improving": named["census"]["improving"],
            "generated": named["census"]["generated"],
        },
        "development": development,
        "held_out": held_out,
        "pilot": pilot,
        "held_out_limitation": (
            "Seeds 61011-61018 were already used to score pair removal. They were not used "
            "to choose this exchange rule. The sample is too small for a significance claim, "
            "and a promotion decision would need new seeds after this census."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({
        "decision": summary["decision"],
        "named": summary["named_case"],
        "development_improving_instances": development["instances_with_improving_exchange"],
        "development_above_local": development["above_local_search"],
        "development_below_local": development["below_local_search"],
        "held_out_improving_instances": held_out["instances_with_improving_exchange"],
        "held_out_above_local": held_out["above_local_search"],
        "held_out_below_local": held_out["below_local_search"],
        "pilot_complete": pilot["complete_plans"],
        "ranker_unchanged": summary["ranker_unchanged"],
    }, indent=2))


if __name__ == "__main__":
    main()
