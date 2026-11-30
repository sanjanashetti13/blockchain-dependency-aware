"""Formal training pipeline for regressor, ranker, and hybrid calibrator."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    DEFAULT_MEMPOOL_DATASET,
    FEATURE_IMPORTANCE_TOP_N,
    GROUP_FIXED_CHUNK_SIZE,
    GROUP_TIME_WINDOW_SECONDS,
    GROUPING_STRATEGY,
    MODELS_DIR,
    MODEL_FEATURES,
    RANDOM_STATE,
    RANKER_FEE_DOMINANCE_WARNING_PCT,
    TRAIN_TEST_SPLIT_RATIO,
)
from feature_engineering import generate_all_features
from models import (
    evaluate_ranker,
    evaluate_regressor,
    extract_ranker_feature_importance,
    save_ranker,
    save_regressor,
    summarize_feature_importance,
    train_ranker,
    train_regressor,
)
from preprocessing import load_and_preprocess_transactions
from scoring import HybridScoreCalibrator


def _build_rank_groups(df: pd.DataFrame, strategy: str) -> tuple[List[int], Dict[str, float]]:
    if df.empty:
        return [0], {"num_groups": 0, "avg_group_size": 0, "min_group_size": 0, "max_group_size": 0}

    if strategy == "full_dataset":
        groups = [len(df)]
    elif strategy == "fixed_chunk":
        groups = []
        remaining = len(df)
        chunk = max(1, int(GROUP_FIXED_CHUNK_SIZE))
        while remaining > 0:
            take = min(chunk, remaining)
            groups.append(take)
            remaining -= take
    else:  # time_window
        if "found_at" not in df.columns:
            groups = [len(df)]
        else:
            work = df.copy()
            from leakage_safe import epoch_window_ids

            bucket = pd.Series(epoch_window_ids(work["found_at"], GROUP_TIME_WINDOW_SECONDS), index=work.index).fillna(-1)
            work["_bucket"] = bucket
            groups = work.groupby("_bucket").size().astype(int).tolist()
            groups = [g for g in groups if g > 0] or [len(df)]

    arr = np.array(groups, dtype=float)
    diag = {
        "num_groups": int(len(groups)),
        "avg_group_size": float(arr.mean()) if len(arr) else 0.0,
        "min_group_size": int(arr.min()) if len(arr) else 0,
        "max_group_size": int(arr.max()) if len(arr) else 0,
    }
    return groups, diag


def _synthetic_training_data(n: int = 50_000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a reproducible mempool-like dataset when no parquet is available."""
    rng = np.random.default_rng(random_state)
    now = datetime.now(timezone.utc)
    n = max(n, 5_000)

    wait_secs = rng.exponential(scale=1800.0, size=n)
    found_at = [now - timedelta(seconds=float(s)) for s in wait_secs]
    mined_at = [fa + timedelta(seconds=float(w)) for fa, w in zip(found_at, rng.exponential(900.0, n))]

    fee_rate = rng.lognormal(mean=2.0, sigma=1.1, size=n)
    size = rng.integers(180, 2500, size=n)
    weight = size * 4

    return pd.DataFrame(
        {
            "found_at": found_at,
            "mined_at": mined_at,
            "fee_rate": fee_rate,
            "size": size,
            "weight": weight,
        }
    )


def _load_training_frame(dataset_path: Path) -> tuple[pd.DataFrame, str]:
    if dataset_path.exists():
        pre = load_and_preprocess_transactions(dataset_path)
        return pre, f"dataset:{dataset_path}"

    synth = _synthetic_training_data()
    return synth, "synthetic_fallback"


def run_training_pipeline(
    dataset_path: Path | str = DEFAULT_MEMPOOL_DATASET,
    output_dir: Path | str = MODELS_DIR,
) -> dict:
    """
    Deterministic training flow:
    load -> preprocess -> features -> split -> train -> evaluate -> calibrate -> save.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    pre, data_source = _load_training_frame(Path(dataset_path))
    feat = generate_all_features(pre)
    feat = feat.dropna(subset=MODEL_FEATURES + ["target"]).reset_index(drop=True)

    X = feat[MODEL_FEATURES]
    y = feat["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TRAIN_TEST_SPLIT_RATIO,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    regressor = train_regressor(X_train, y_train, random_state=RANDOM_STATE)
    reg_metrics = evaluate_regressor(regressor, X_test, y_test)

    rank_train_df = feat.loc[X_train.index].copy().sort_values("found_at").reset_index(drop=True)
    X_rank = rank_train_df[MODEL_FEATURES]
    y_rank = -rank_train_df["target"].to_numpy()
    groups, group_diag = _build_rank_groups(rank_train_df, GROUPING_STRATEGY)
    ranker = train_ranker(X_rank, y_rank, group=groups)
    rank_metrics = evaluate_ranker(ranker, X_test, -y_test.to_numpy())

    calibrator = HybridScoreCalibrator.fit(
        rank_train_df,
        ranker=ranker,
        regressor=regressor,
        features=MODEL_FEATURES,
    )

    reg_path = save_regressor(regressor)
    rank_path = save_ranker(ranker)
    cal_path = calibrator.save(output / "hybrid_calibrator.pkl")

    importance_df = extract_ranker_feature_importance(ranker, MODEL_FEATURES)
    importance_summary = summarize_feature_importance(
        importance_df,
        top_n=FEATURE_IMPORTANCE_TOP_N,
    )

    ref_stats = {}
    for col in MODEL_FEATURES:
        values = pd.to_numeric(feat[col], errors="coerce").dropna()
        if values.empty:
            continue
        ref_stats[col] = {"mean": float(values.mean()), "std": float(values.std()) if len(values) > 1 else 0.0}

    metadata = {
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "data_source": data_source,
        "dataset_rows_after_features": int(len(feat)),
        "feature_list": MODEL_FEATURES,
        "split_ratio_test": float(TRAIN_TEST_SPLIT_RATIO),
        "random_state": int(RANDOM_STATE),
        "grouping_strategy": GROUPING_STRATEGY,
        "group_diagnostics": group_diag,
        "regressor_metrics": reg_metrics,
        "ranker_metrics": rank_metrics,
        "feature_importance": {
            "top_features": importance_summary["top_features"],
            "fee_derived_importance_pct": importance_summary["fee_derived_importance_pct"],
            "non_fee_importance_pct": importance_summary["non_fee_importance_pct"],
            "ranker_primarily_fee_driven": importance_summary["ranker_primarily_fee_driven"],
            "fee_dominance_warning_threshold_pct": RANKER_FEE_DOMINANCE_WARNING_PCT,
            "full_table": importance_df.to_dict(orient="records"),
        },
        "artifacts": {
            "regressor": str(reg_path),
            "ranker": str(rank_path),
            "calibrator": str(cal_path),
        },
        "feature_reference_stats": ref_stats,
    }

    meta_path = output / "model_metadata.json"
    report_path = output / "training_report.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = run_training_pipeline()
    print(json.dumps(result, indent=2))
