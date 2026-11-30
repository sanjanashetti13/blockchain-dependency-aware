"""Train a small XGBoost model on a sample of each public mempool table and pack a block.

MempoolScape has no transaction id and no parent list. The lifecycle table has
transaction ids and fees where they were recorded, and no parent list. The pack
is fee and size only. It is not a dependency-closed block.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parent
MEMPOOLSCAPE = ROOT / "datasets" / "dataset2_mempoolscape" / "processed_final_2.csv"
LIFECYCLE_DIR = ROOT / "datasets" / "hf_lifecycle_raw" / "bitcoin_transaction_lifecycle"
SAMPLE = 5000
HOLDOUT = 0.2
PACK_CAP = 100_000
SHOW = 8
_CACHE: dict[str, dict[str, Any]] = {}


def _pack(frame: pd.DataFrame, score: str, size: str, fee: str, capacity: float, descending: bool) -> dict[str, Any]:
    ordered = frame.sort_values(score, ascending=not descending, kind="mergesort")
    chosen = []
    used = 0.0
    total_fee = 0.0
    for row in ordered.itertuples(index=False):
        row_size = float(getattr(row, size))
        row_fee = float(getattr(row, fee))
        if row_size <= 0 or used + row_size > capacity:
            continue
        used += row_size
        total_fee += row_fee
        if len(chosen) < SHOW:
            chosen.append(row._asdict())
    return {
        "selected_shown": [_plain(item) for item in chosen],
        "selected_count_shown": len(chosen),
        "total_fee": round(total_fee, 4),
        "total_size": round(used, 4),
        "capacity": capacity,
    }


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in row.items():
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float):
            value = round(value, 6)
        out[str(key)] = value
    return out


def _fit_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = frame.sample(frac=1, random_state=11)
    cut = max(1, int(len(shuffled) * (1 - HOLDOUT)))
    return shuffled.iloc[:cut], shuffled.iloc[cut:]


def run_mempoolscape() -> dict[str, Any]:
    frame = pd.read_csv(MEMPOOLSCAPE, nrows=SAMPLE)
    features = ["TxSize", "TxFee", "TxFeePkb", "DescendantCount", "DescendantFee", "DescendantSize", "TxIn", "TxOut"]
    work = frame.dropna(subset=features + ["BlocksToConfirm"]).copy()
    train, test = _fit_split(work)
    model = XGBRegressor(max_depth=3, n_estimators=40, learning_rate=0.1, random_state=11, n_jobs=1)
    model.fit(train[features], train["BlocksToConfirm"])
    predicted = model.predict(test[features])
    error = float(abs(predicted - test["BlocksToConfirm"].to_numpy()).mean())
    scored = test.copy()
    scored["predicted_blocks"] = predicted
    ml_pack = _pack(scored, "predicted_blocks", "TxSize", "TxFee", PACK_CAP, descending=False)
    fee_pack = _pack(scored, "TxFeePkb", "TxSize", "TxFee", PACK_CAP, descending=True)
    preview = scored.head(SHOW)[
        ["TxFee", "TxSize", "TxFeePkb", "BlocksToConfirm", "DescendantCount", "predicted_blocks"]
    ]
    return {
        "dataset": "mempoolscape",
        "name": "MempoolScape",
        "model": "XGBoost regressor",
        "target": "BlocksToConfirm",
        "rows_read": int(len(frame)),
        "rows_trained": int(len(train)),
        "rows_scored": int(len(test)),
        "metric_name": "Mean absolute error on blocks to confirm",
        "metric_value": round(error, 4),
        "columns": list(preview.columns),
        "preview": [_plain(row) for row in preview.to_dict("records")],
        "ml_pack": ml_pack,
        "fee_rate_pack": fee_pack,
        "note": "Lower predicted blocks are packed first. This file has no parent links, so the pack is not dependency-closed.",
    }


def _lifecycle_sample() -> pd.DataFrame:
    files = sorted(LIFECYCLE_DIR.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError("The lifecycle parquet sample is not on disk.")
    columns = ["txid", "fee_sat", "vsize", "fee_rate_sat_vb", "ancestor_count", "descendant_count", "rbf_signalled", "fate"]
    frame = pd.read_parquet(files[-1], columns=columns)
    ready = frame.dropna(subset=["fee_sat", "vsize", "fate"]).copy()
    ready["mined"] = (ready["fate"] == "mined").astype(int)
    for column in ("fee_rate_sat_vb", "ancestor_count", "descendant_count"):
        ready[column] = ready[column].fillna(0)
    ready["rbf_signalled"] = ready["rbf_signalled"].map(lambda value: int(value is True))
    return ready.head(SAMPLE)


def run_lifecycle() -> dict[str, Any]:
    work = _lifecycle_sample()
    features = ["fee_sat", "vsize", "fee_rate_sat_vb", "ancestor_count", "descendant_count", "rbf_signalled"]
    train, test = _fit_split(work)
    model = XGBClassifier(
        max_depth=3, n_estimators=40, learning_rate=0.1, random_state=11, n_jobs=1,
        eval_metric="logloss",
    )
    model.fit(train[features], train["mined"])
    probability = model.predict_proba(test[features])[:, 1]
    predicted = (probability >= 0.5).astype(int)
    accuracy = float((predicted == test["mined"].to_numpy()).mean())
    scored = test.copy()
    scored["mined_probability"] = probability
    ml_pack = _pack(scored, "mined_probability", "vsize", "fee_sat", PACK_CAP, descending=True)
    fee_pack = _pack(scored, "fee_rate_sat_vb", "vsize", "fee_sat", PACK_CAP, descending=True)
    preview = scored.head(SHOW)[
        ["txid", "fee_sat", "vsize", "fee_rate_sat_vb", "fate", "mined_probability"]
    ]
    return {
        "dataset": "lifecycle",
        "name": "Bitcoin Mempool Lifecycle",
        "model": "XGBoost classifier",
        "target": "mined",
        "rows_read": int(len(work)),
        "rows_trained": int(len(train)),
        "rows_scored": int(len(test)),
        "metric_name": "Holdout accuracy for mined versus not mined",
        "metric_value": round(accuracy, 4),
        "columns": list(preview.columns),
        "preview": [_plain(row) for row in preview.to_dict("records")],
        "ml_pack": ml_pack,
        "fee_rate_pack": fee_pack,
        "note": "Higher mined probability is packed first. This file has no parent list, so the pack is not dependency-closed.",
    }


def run_dataset_demo(dataset: str) -> dict[str, Any]:
    cached = _CACHE.get(dataset)
    if cached is not None:
        return cached
    if dataset == "mempoolscape":
        result = run_mempoolscape()
    elif dataset == "lifecycle":
        result = run_lifecycle()
    else:
        raise ValueError("dataset must be mempoolscape or lifecycle")
    _CACHE[dataset] = result
    return result
