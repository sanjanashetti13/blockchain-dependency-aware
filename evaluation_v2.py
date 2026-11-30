"""Validation-only ablations and a synthetic construction timing check.

The untouched v2 test metrics stay in saved_models/v2/model_metadata.json.
Ablations are fit on the training period and scored on the validation period.
They are not used to choose a model, and they are not written over v2.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from block_builder import build_miner_block, greedy_block_fill
from config import DATASETS_DIR, GROUP_TIME_WINDOW_SECONDS, RANDOM_STATE
from feature_schema import V2_FEATURE_SCHEMA
from leakage_safe import SAFE_MODEL_FEATURES, arrival_features, chronological_split
from metrics import calculate_total_fee_satoshis
from models import train_ranker, train_regressor
from training_v2 import _contiguous_groups, _grouped_ranking, _seconds_report, assert_rank_groups

OWN_FIELDS = ["fee_rate", "size", "weight", "fee_per_weight"]
POOL_FIELDS = ["pending_count", "fee_rank", "higher_fee_competitor_count", "fee_gap_to_pool_max"]


def validation_ablation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    n_estimators: int = 60,
    max_depth: int = 4,
) -> list[dict]:
    """Fit each feature group on train and score only validation."""
    baseline_log = float(train["target"].median())
    reports = []
    groups = {
        "own_fields_only": OWN_FIELDS,
        "pool_fields_only": POOL_FIELDS,
        "all_v2_fields": list(SAFE_MODEL_FEATURES),
    }
    for name, columns in groups.items():
        rank_groups = _contiguous_groups(train["found_at"], GROUP_TIME_WINDOW_SECONDS)
        assert_rank_groups(rank_groups, len(train))
        regressor = train_regressor(
            train[columns],
            train["target"],
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        )
        ranker = train_ranker(
            train[columns],
            -train["target"].to_numpy(),
            group=rank_groups,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
        )
        predicted = regressor.predict(validation[columns])
        regression = _seconds_report(validation["target"].to_numpy(dtype=float), predicted, baseline_log)
        ranking = _grouped_ranking(validation, ranker.predict(validation[columns]))
        reports.append(
            {
                "feature_group": name,
                "features": columns,
                "partition": "validation",
                "regression": regression,
                "ranking": ranking,
            }
        )
    return reports


def construction_workload(sizes: tuple[int, ...] = (200, 1000, 5000)) -> list[dict]:
    """Time the existing fee-rate builder on synthetic rows. Not a model claim."""
    rows = []
    for count in sizes:
        rng = np.random.default_rng(count)
        frame = pd.DataFrame(
            {
                "txid": [f"w{count}-{i}" for i in range(count)],
                "fee": rng.integers(50, 4000, size=count).astype(float),
                "fee_rate": rng.random(count) * 40,
                "size": rng.integers(120, 1200, size=count).astype(float),
                "weight": rng.integers(400, 4000, size=count).astype(float),
                "found_at": datetime.now(timezone.utc),
            }
        )
        started = time.perf_counter()
        miner = build_miner_block(frame, block_size_limit=100_000, size_col="size")
        elapsed = time.perf_counter() - started
        total_size = float(miner["size"].sum()) if len(miner) else 0.0
        rows.append(
            {
                "rows": count,
                "builder": "miner_fee_rate",
                "selected": int(len(miner)),
                "total_size": total_size,
                "capacity_limit": 100_000,
                "capacity_unit": "synthetic size column",
                "utilization": total_size / 100_000,
                "total_fee_satoshis": calculate_total_fee_satoshis(miner),
                "seconds": elapsed,
            }
        )
        started = time.perf_counter()
        greedy_block_fill(frame.sort_values("fee_rate", ascending=False), 100_000, "size")
        rows[-1]["greedy_seconds"] = time.perf_counter() - started
    return rows


def capacity_sweep(rows: int = 2000, limits: tuple[int, ...] = (25_000, 100_000, 400_000)) -> list[dict]:
    """One synthetic pool, three budgets. This varies leftover capacity, not Bitcoin congestion."""
    rng = np.random.default_rng(rows)
    frame = pd.DataFrame(
        {
            "txid": [f"c{i}" for i in range(rows)],
            "fee": rng.integers(50, 4000, size=rows).astype(float),
            "fee_rate": rng.random(rows) * 40,
            "size": rng.integers(120, 1200, size=rows).astype(float),
            "weight": rng.integers(400, 4000, size=rows).astype(float),
            "found_at": datetime.now(timezone.utc),
        }
    )
    reports = []
    for limit in limits:
        started = time.perf_counter()
        miner = build_miner_block(frame, block_size_limit=limit, size_col="size")
        elapsed = time.perf_counter() - started
        total_size = float(miner["size"].sum()) if len(miner) else 0.0
        reports.append(
            {
                "rows": rows,
                "builder": "miner_fee_rate",
                "capacity_limit": limit,
                "capacity_unit": "synthetic size column",
                "selected": int(len(miner)),
                "total_size": total_size,
                "utilization": total_size / limit if limit else None,
                "total_fee_satoshis": calculate_total_fee_satoshis(miner),
                "seconds": elapsed,
            }
        )
    return reports


def load_seed_partitions(dataset: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source = Path(dataset) if dataset is not None else DATASETS_DIR / "seed_mempool_1m.parquet"
    raw = pd.read_parquet(source, columns=["txid", "found_at", "mined_at", "fee_rate", "size", "weight"])
    featured = arrival_features(raw).dropna(subset=SAFE_MODEL_FEATURES + ["target"]).reset_index(drop=True)
    train, validation, _test, _bounds = chronological_split(featured)
    train = train.sort_values("found_at", kind="mergesort").reset_index(drop=True)
    validation = validation.sort_values("found_at", kind="mergesort").reset_index(drop=True)
    return train, validation, _test


if __name__ == "__main__":
    train, validation, _test = load_seed_partitions()
    ablation = validation_ablation(train, validation)
    workload = construction_workload()
    budgets = capacity_sweep()
    payload = {
        "schema_version": V2_FEATURE_SCHEMA.version,
        "schema_live_ready": V2_FEATURE_SCHEMA.validated_for_live_inference,
        "note": "Ablation metrics are validation-only. The v2 test metrics were not used to choose a group.",
        "ablation_validation": ablation,
        "synthetic_construction": workload,
        "synthetic_capacity_sweep": budgets,
    }
    output = Path("experiment_outputs") / "v2_validation_ablation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(output), "groups": [row["feature_group"] for row in ablation]}, indent=2))