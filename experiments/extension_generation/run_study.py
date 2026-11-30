"""Extension-action study. The test seeds are not used to choose the model.

Adoption requires a median relative valid-fee gain of at least 0.1 percent
versus both the existing local search and the non-ML ordering of the same
actions, with no degraded test instance and at least 8 compared instances.
Seed 16014 is not in any split.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dck_pathwidth import select_pathwidth_exact
from experiments.ml_local_search.xgb_rank import load_ranker as load_move_ranker
from extension_generation import EXTENSION_FEATURES, enumerate_extension_actions, select_extension_search
from fee_local_search import select_fee_improving_local_search
from synthetic_mempool import generate_synthetic_mempool

OUT = ROOT / "experiment_outputs" / "extension_generation"
ARTIFACT = ROOT / "experiments" / "ml_local_search" / "artifacts" / "xgb_extension_actions.joblib"
MOVE_ARTIFACT = ROOT / "experiments" / "ml_local_search" / "artifacts" / "xgb_fee_delta.joblib"
SEED = 11
RELATIVE_BAR = 0.001
BUDGET = 8
SPECS = (
    ("conflicts", dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.5)),
    ("mixed", dict(max_depth=3, fanout=2, independent_fraction=0.4, conflict_rate=0.3)),
    ("chain", dict(max_depth=20, fanout=1, independent_fraction=0.0, conflict_rate=0.0)),
    ("branch", dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.0)),
    ("independent", dict(max_depth=0, fanout=1, independent_fraction=1.0, conflict_rate=0.0)),
)


def _instance(seed: int, split: str) -> dict:
    structure, spec = SPECS[seed % len(SPECS)]
    capacity = 12 if seed % 2 else 18
    frame, _truth = generate_synthetic_mempool(
        9, seed, capacity_vb=capacity, fee_low=3, fee_high=40, vsize_low=2, vsize_high=6, **spec,
    )
    return {"seed": seed, "split": split, "structure": structure, "capacity": capacity, "frame": frame}


def _qualifying(start: int, count: int, split: str) -> list[dict]:
    found = []
    seed = start
    while len(found) < count:
        if seed > start + 80:
            raise RuntimeError(f"Not enough instances from {start}")
        item = _instance(seed, split)
        listed = enumerate_extension_actions(item["frame"], {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]})
        if len(listed.get("actions") or []) >= 2:
            found.append(item)
        seed += 1
    return found


def _label(item: dict) -> list[dict]:
    cap = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
    listed = enumerate_extension_actions(item["frame"], cap)
    rows = []
    from candidate_validation import validate_candidate
    from dependency_graph import build_dependency_graph
    from dependency_selector import _topological

    graph = build_dependency_graph(item["frame"])
    incumbent = listed.get("baseline_fee")
    for index, action in enumerate(listed.get("actions") or []):
        ordered, error = _topological(action["txids"], graph)
        checked = None if error else validate_candidate(item["frame"], ordered, cap, graph)
        reliable = bool(checked) and checked.get("status") in {"pass", "empty"} and checked.get("total_fee_reliable")
        delta = None
        if reliable and incumbent is not None and checked.get("total_fee_satoshis") is not None:
            delta = float(checked["total_fee_satoshis"]) - float(incumbent)
        rows.append({
            "seed": item["seed"],
            "split": item["split"],
            "structure": item["structure"],
            "index": index,
            "valid": delta is not None,
            "beneficial": bool(delta is not None and delta > 1e-9),
            "validated_fee_delta": delta,
            "target": 0.0 if delta is None else float(delta),
            **action["features"],
        })
    return rows


def _matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(EXTENSION_FEATURES)].astype("float64")


def _pairwise(frame: pd.DataFrame, scores: np.ndarray) -> float | None:
    correct = total = 0
    aligned = frame.reset_index(drop=True)
    for _seed, group in aligned.groupby("seed"):
        deltas = group["target"].to_numpy(dtype=float)
        local = scores[group.index.to_numpy()]
        for left in range(len(group)):
            for right in range(left + 1, len(group)):
                if deltas[left] == deltas[right]:
                    continue
                total += 1
                higher = left if deltas[left] > deltas[right] else right
                lower = right if higher == left else left
                if local[higher] > local[lower]:
                    correct += 1
    return None if total == 0 else correct / total


def _summary(rows: list[dict], guided: str, baseline: str) -> dict:
    relatives = []
    improved = tied = degraded = skipped = 0
    for row in rows:
        left, right = row.get(baseline), row.get(guided)
        if left is None or right is None or float(left) <= 0:
            skipped += 1
            continue
        relative = (float(right) - float(left)) / float(left)
        relatives.append(relative)
        if relative > 1e-12:
            improved += 1
        elif relative < -1e-12:
            degraded += 1
        else:
            tied += 1
    median = None if not relatives else float(statistics.median(relatives))
    return {
        "compared": len(relatives),
        "skipped": skipped,
        "improved": improved,
        "tied": tied,
        "degraded": degraded,
        "median_relative_fee_change": median,
        "fee_advantage": bool(median is not None and median >= RELATIVE_BAR and degraded == 0 and len(relatives) >= 8),
    }


def main() -> None:
    instances = _qualifying(72011, 8, "train") + _qualifying(72111, 4, "validation") + _qualifying(72211, 8, "test")
    rows = [row for item in instances if item["split"] != "test" for row in _label(item)]
    frame = pd.DataFrame(rows)
    train, validation = frame[frame["split"] == "train"], frame[frame["split"] == "validation"]
    chosen = None
    chosen_score = None
    grid = []
    from xgboost import XGBRegressor

    for depth, trees in ((2, 40), (3, 60)):
        model = XGBRegressor(objective="reg:squarederror", max_depth=depth, n_estimators=trees, learning_rate=0.1, random_state=SEED, n_jobs=1)
        model.fit(_matrix(train), train["target"].to_numpy(dtype=float))
        score = _pairwise(validation, np.asarray(model.predict(_matrix(validation)), dtype=float))
        grid.append({"max_depth": depth, "n_estimators": trees, "validation_pairwise": score})
        if score is not None and (chosen_score is None or score > chosen_score):
            chosen, chosen_score = model, score
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model_name": "xgboost", "model": chosen, "feature_columns": list(EXTENSION_FEATURES), "target": "validated_fee_delta_satoshis_or_zero", "seed": SEED}, ARTIFACT)

    def rank(action):
        row = pd.DataFrame([{column: float(action["features"][column]) for column in EXTENSION_FEATURES}])
        return float(chosen.predict(row)[0])

    move_ranker = load_move_ranker(MOVE_ARTIFACT) if MOVE_ARTIFACT.is_file() else None
    compared = []
    for item in instances:
        if item["split"] != "test":
            continue
        cap = {"column": "vsize_vb", "unit": "vB", "limit": item["capacity"]}
        local = select_fee_improving_local_search(item["frame"], cap, max_evaluated=BUDGET, order_full_batch=True)
        ranked = select_fee_improving_local_search(item["frame"], cap, move_ranker=move_ranker, max_evaluated=BUDGET, order_full_batch=True)
        plain = select_extension_search(item["frame"], cap, max_evaluated=BUDGET)
        guided = select_extension_search(item["frame"], cap, ranker=rank, max_evaluated=BUDGET)
        exact = select_pathwidth_exact(item["frame"], cap)
        exact_fee = exact.get("total_fee_satoshis") if exact.get("optimal") is True and exact.get("exactness") == "exact" and (exact.get("validation") or {}).get("status") == "pass" else None
        compared.append({
            "seed": item["seed"],
            "structure": item["structure"],
            "capacity": item["capacity"],
            "local_fee": local.get("total_fee_satoshis"),
            "move_rank_fee": ranked.get("total_fee_satoshis"),
            "extension_fee": plain.get("total_fee_satoshis"),
            "guided_fee": guided.get("total_fee_satoshis"),
            "exact_fee": exact_fee,
            "exactness": exact.get("exactness"),
            "guided_generated": guided["search"]["candidates_generated"],
            "guided_evaluated": guided["search"]["candidates_evaluated"],
            "guided_inference_seconds": guided["search"].get("guidance_seconds"),
            "guided_seconds": guided["runtime"]["total_seconds"],
            "local_seconds": local["runtime"]["total_seconds"],
            "extension_seconds": plain["runtime"]["total_seconds"],
            "guided_gap": None if exact_fee is None or guided.get("total_fee_satoshis") is None else float(exact_fee) - float(guided["total_fee_satoshis"]),
        })
    versus_local = _summary(compared, "guided_fee", "local_fee")
    versus_extension = _summary(compared, "guided_fee", "extension_fee")
    digest = hashlib.sha256(ARTIFACT.read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "synthetic": True,
        "budget": BUDGET,
        "relative_bar": RELATIVE_BAR,
        "excluded_development_seed": 16014,
        "splits": {split: [item["seed"] for item in instances if item["split"] == split] for split in ("train", "validation", "test")},
        "label_rows": int(len(frame)),
        "beneficial_rows": int(frame["beneficial"].sum()) if len(frame) else 0,
        "validation_grid": grid,
        "chosen_validation_pairwise": chosen_score,
        "artifact_sha256": digest,
        "test": compared,
        "guided_versus_local_search": versus_local,
        "guided_versus_accounting_order": versus_extension,
        "adopt": bool(versus_local["fee_advantage"] and versus_extension["fee_advantage"]),
        "enable_by_default": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"adopt": summary["adopt"], "versus_local": versus_local, "versus_accounting": versus_extension, "sha": digest, "rows": len(frame)}, indent=2))


if __name__ == "__main__":
    main()
