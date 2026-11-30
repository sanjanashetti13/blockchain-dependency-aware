"""Leakage-safe feature contract for historical training and live snapshots.

The prediction timestamp for a historical row is that transaction's found_at.
The label is the later confirmation delay. Features use only the transaction's
own size and fee fields and the set of transactions still pending at found_at.
"""

from __future__ import annotations

import heapq
from typing import Optional, Union

import numpy as np
import pandas as pd

from config import MODEL_FEATURES

PREDICTION_TIMESTAMP = "found_at"
_TIME_UNITS_PER_SECOND = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
TARGET_DEFINITION = (
    "log1p(mined_at - found_at), in seconds, for transactions that are observed "
    "to confirm. This is future delay after first observation. It is not the "
    "time the transaction has already waited."
)

SAFE_MODEL_FEATURES = [
    "fee_rate",
    "size",
    "weight",
    "fee_per_weight",
    "pending_count",
    "fee_rank",
    "higher_fee_competitor_count",
    "fee_gap_to_pool_max",
]

FEATURE_AUDIT = [
    {
        "feature": "fee_rate",
        "definition": "Stored fee rate on the row.",
        "source_fields": "fee_rate",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "retain",
    },
    {
        "feature": "size",
        "definition": "Stored size column. Not relabeled as virtual size.",
        "source_fields": "size",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "retain",
    },
    {
        "feature": "weight",
        "definition": "Stored weight column.",
        "source_fields": "weight",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "retain",
    },
    {
        "feature": "fee_per_weight",
        "definition": "fee_rate / weight when weight is positive.",
        "source_fields": "fee_rate, weight",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "retain",
    },
    {
        "feature": "arrival_rank",
        "definition": "Percentile of found_at across the frame passed to compute_arrival_rank.",
        "source_fields": "found_at",
        "uses_confirmation": False,
        "uses_future": True,
        "available_live": False,
        "safe_for_confirmation_delay": False,
        "action": "exclude",
    },
    {
        "feature": "mempool_density",
        "definition": "Count of rows sharing an identical arrival timestamp in the whole frame.",
        "source_fields": "found_at, fee_rate",
        "uses_confirmation": False,
        "uses_future": True,
        "available_live": False,
        "safe_for_confirmation_delay": False,
        "action": "redefine",
    },
    {
        "feature": "pending_count",
        "definition": "Number of transactions pending at the prediction timestamp, including this one.",
        "source_fields": "found_at, mined_at, and the other rows' found_at and mined_at",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "retain",
    },
    {
        "feature": "fee_rank",
        "definition": "Average percentile rank of fee_rate inside the pending pool.",
        "source_fields": "fee_rate and the pending pool",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "redefine",
    },
    {
        "feature": "fee_per_byte",
        "definition": "fee_rate / size. Present in the old pipeline but not in MODEL_FEATURES.",
        "source_fields": "fee_rate, size",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "exclude",
    },
    {
        "feature": "tx_age_seconds",
        "definition": "Offline, mined_at - found_at. That is the confirmation delay.",
        "source_fields": "found_at, mined_at",
        "uses_confirmation": True,
        "uses_future": True,
        "available_live": False,
        "safe_for_confirmation_delay": False,
        "action": "exclude",
    },
    {
        "feature": "urgency_score",
        "definition": "tx_age_seconds / fee_rate. Inherits the confirmation delay.",
        "source_fields": "tx_age_seconds, fee_rate",
        "uses_confirmation": True,
        "uses_future": True,
        "available_live": False,
        "safe_for_confirmation_delay": False,
        "action": "exclude",
    },
    {
        "feature": "relative_age_percentile",
        "definition": "Percentile of tx_age_seconds in the frame.",
        "source_fields": "tx_age_seconds",
        "uses_confirmation": True,
        "uses_future": True,
        "available_live": False,
        "safe_for_confirmation_delay": False,
        "action": "exclude",
    },
    {
        "feature": "higher_fee_competitor_count",
        "definition": "How many pending transactions have a strictly higher fee rate.",
        "source_fields": "fee_rate and the pending pool",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "redefine",
    },
    {
        "feature": "fee_gap_to_pool_max",
        "definition": "Pending-pool maximum fee rate minus this fee rate.",
        "source_fields": "fee_rate and the pending pool",
        "uses_confirmation": False,
        "uses_future": False,
        "available_live": True,
        "safe_for_confirmation_delay": True,
        "action": "redefine",
    },
    {
        "feature": "target",
        "definition": TARGET_DEFINITION,
        "source_fields": "found_at, mined_at",
        "uses_confirmation": True,
        "uses_future": True,
        "available_live": False,
        "safe_for_confirmation_delay": False,
        "action": "exclude",
    },
]


class _CountTree:
    def __init__(self, size: int) -> None:
        self.size = size
        self.tree = [0] * (size + 1)

    def add(self, index: int, delta: int) -> None:
        while index <= self.size:
            self.tree[index] += delta
            index += index & -index

    def prefix(self, index: int) -> int:
        total = 0
        while index > 0:
            total += self.tree[index]
            index -= index & -index
        return total


def _prepare_history(df: pd.DataFrame) -> pd.DataFrame:
    required = ["found_at", "mined_at", "fee_rate", "size", "weight"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    work = df.copy()
    work["found_at"] = pd.to_datetime(work["found_at"], utc=True, errors="coerce")
    work["mined_at"] = pd.to_datetime(work["mined_at"], utc=True, errors="coerce")
    for column in ("fee_rate", "size", "weight"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(subset=required)
    work = work[(work["mined_at"] > work["found_at"]) & (work["size"] > 0) & (work["fee_rate"] >= 0)]
    if "txid" in work.columns:
        work = work.sort_values(["found_at", "txid"], kind="mergesort")
        work = work.drop_duplicates("txid", keep="first")
    return work.sort_values(["found_at"], kind="mergesort").reset_index(drop=True)


def _pool_arrays(fees: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match pandas rank(pct=True) and rank(ascending=False, method='min') - 1."""
    series = pd.Series(fees)
    total = float(len(series))
    fee_rank = series.rank(pct=True).to_numpy(dtype=float)
    higher = (series.rank(ascending=False, method="min") - 1).to_numpy(dtype=float)
    pool_max = float(np.max(fees)) if len(fees) else 0.0
    gap = pool_max - fees
    pending = np.full(len(fees), total, dtype=float)
    return fee_rank, higher, gap, pending


def snapshot_features(
    df: pd.DataFrame,
    reference_time: Optional[Union[pd.Timestamp, object]] = None,
) -> pd.DataFrame:
    """Features for one pending pool at one decision time.

    Rows with found_at after reference_time are not yet visible.
    Rows with mined_at at or before reference_time are no longer pending.
    Age is not included: at historical arrival it is zero, and using mined_at
    would copy the label.
    """
    required = ["fee_rate", "size", "weight", "found_at"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    work = df.copy()
    work["found_at"] = pd.to_datetime(work["found_at"], utc=True, errors="coerce")
    for column in ("fee_rate", "size", "weight"):
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work.dropna(subset=required)
    work = work[(work["size"] > 0) & (work["fee_rate"] >= 0)]
    if reference_time is not None:
        ref = pd.to_datetime(reference_time, utc=True)
        work = work[work["found_at"] <= ref]
        if "mined_at" in work.columns:
            mined = pd.to_datetime(work["mined_at"], utc=True, errors="coerce")
            work = work[mined.isna() | (mined > ref)]
    if work.empty:
        empty = work.copy()
        for column in SAFE_MODEL_FEATURES:
            empty[column] = pd.Series(dtype=float)
        return empty

    fees = work["fee_rate"].to_numpy(dtype=float)
    fee_rank, higher, gap, pending = _pool_arrays(fees)
    weight = work["weight"].to_numpy(dtype=float)
    out = work.copy()
    out["fee_per_weight"] = np.where(weight > 0, fees / weight, np.nan)
    out["pending_count"] = pending
    out["fee_rank"] = fee_rank
    out["higher_fee_competitor_count"] = higher
    out["fee_gap_to_pool_max"] = gap
    return out.reset_index(drop=True)


def epoch_window_ids(found_at: pd.Series, window_seconds: int) -> np.ndarray:
    """Absolute time-window ids. The integer unit follows the datetime resolution.

    Pandas 2 stores UTC timestamps as nanoseconds. Pandas 3 stores them as
    microseconds. Dividing either value by a fixed nanosecond scale puts
    timestamps minutes apart into the same window.
    """
    stamps = pd.to_datetime(found_at, utc=True, errors="coerce")
    unit = str(getattr(stamps.dtype, "unit", "ns"))
    if unit not in _TIME_UNITS_PER_SECOND:
        raise ValueError(f"Unsupported datetime unit {unit}.")
    values = stamps.astype("int64").to_numpy(dtype=np.int64, na_value=0)
    buckets = values // int(window_seconds * _TIME_UNITS_PER_SECOND[unit])
    out = buckets.astype(np.float64)
    missing = stamps.isna().to_numpy()
    if missing.any():
        out[missing] = np.nan
    return out


def arrival_features(df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time features at each transaction's found_at, plus the label."""
    work = _prepare_history(df)
    if work.empty:
        work["target"] = pd.Series(dtype=float)
        work["confirmation_delay_seconds"] = pd.Series(dtype=float)
        for column in SAFE_MODEL_FEATURES:
            work[column] = pd.Series(dtype=float)
        return work

    delay = (work["mined_at"] - work["found_at"]).dt.total_seconds().to_numpy(dtype=float)
    fees = work["fee_rate"].to_numpy(dtype=float)
    weights = work["weight"].to_numpy(dtype=float)
    found = work["found_at"].astype("int64").to_numpy()
    mined = work["mined_at"].astype("int64").to_numpy()
    count = len(work)
    uniq = np.unique(fees)
    fee_index = np.searchsorted(uniq, fees) + 1
    tree = _CountTree(len(uniq))
    heap: list[tuple[float, int]] = []
    active: dict[int, float] = {}
    tokens = np.zeros(count, dtype=np.int64)
    next_token = 1

    fee_rank = np.zeros(count, dtype=float)
    higher = np.zeros(count, dtype=float)
    gap = np.zeros(count, dtype=float)
    pending = np.zeros(count, dtype=float)
    per_weight = np.where(weights > 0, fees / weights, np.nan)

    times = np.concatenate([found, mined])
    kinds = np.concatenate([np.ones(count, dtype=np.int8), np.zeros(count, dtype=np.int8)])
    owners = np.concatenate([np.arange(count), np.arange(count)])
    order = np.lexsort((kinds, times))

    def pool_max() -> float:
        while heap and heap[0][1] not in active:
            heapq.heappop(heap)
        if not heap:
            return 0.0
        return -heap[0][0]

    cursor = 0
    total_events = len(order)
    while cursor < total_events:
        event = order[cursor]
        if kinds[event] == 0:
            token = int(tokens[owners[event]])
            active.pop(token, None)
            tree.add(int(fee_index[owners[event]]), -1)
            cursor += 1
            continue
        stamp = times[event]
        batch: list[int] = []
        while cursor < total_events and times[order[cursor]] == stamp and kinds[order[cursor]] == 1:
            row_index = int(owners[order[cursor]])
            token = next_token
            next_token += 1
            tokens[row_index] = token
            active[token] = float(fees[row_index])
            heapq.heappush(heap, (-float(fees[row_index]), token))
            tree.add(int(fee_index[row_index]), 1)
            batch.append(row_index)
            cursor += 1
        total = tree.prefix(len(uniq))
        maximum = pool_max()
        for row_index in batch:
            index = int(fee_index[row_index])
            less = tree.prefix(index - 1)
            at_most = tree.prefix(index)
            equal = at_most - less
            fee_rank[row_index] = (less + (equal + 1) / 2.0) / total
            higher[row_index] = total - at_most
            gap[row_index] = maximum - fees[row_index]
            pending[row_index] = float(total)

    out = work.copy()
    out["confirmation_delay_seconds"] = delay
    out["target"] = np.log1p(delay)
    out["fee_per_weight"] = per_weight
    out["pending_count"] = pending
    out["fee_rank"] = fee_rank
    out["higher_fee_competitor_count"] = higher
    out["fee_gap_to_pool_max"] = gap
    return out


def chronological_split(
    df: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Split on distinct found_at values so one timestamp is not in two partitions."""
    if "found_at" not in df.columns:
        raise ValueError("found_at is required for a chronological split.")
    work = df.sort_values("found_at", kind="mergesort").reset_index(drop=True)
    times = work["found_at"].drop_duplicates().sort_values().reset_index(drop=True)
    if len(times) < 3:
        raise ValueError("A chronological split needs at least three distinct found_at values.")
    train_cut = max(1, min(int(len(times) * train_fraction), len(times) - 2))
    validation_cut = max(train_cut + 1, min(int(len(times) * (train_fraction + validation_fraction)), len(times) - 1))
    train_end = times.iloc[train_cut]
    test_start = times.iloc[validation_cut]
    train = work[work["found_at"] < train_end].copy()
    validation = work[(work["found_at"] >= train_end) & (work["found_at"] < test_start)].copy()
    test = work[work["found_at"] >= test_start].copy()
    boundaries = {
        "train_found_at_exclusive_end": str(train_end),
        "validation_found_at_exclusive_end": str(test_start),
        "test_found_at_inclusive_start": str(test_start),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "distinct_timestamps": int(len(times)),
    }
    return train, validation, test, boundaries


def live_prediction_contract() -> dict:
    """What a v2 output is, and what a live snapshot would need instead.

    The seed file has one row per transaction. The saved mempool snapshots have
    no confirmation time and do not overlap those transactions. Remaining time
    at a later snapshot is therefore not a trained or evaluated target.
    """
    return {
        "prediction_timestamp": PREDICTION_TIMESTAMP,
        "trained_quantity": "confirmation_delay_from_first_observation",
        "elapsed_wait_at_snapshot": "snapshot_time - found_at. This is not the model target.",
        "remaining_time_until_confirmation": "mined_at - snapshot_time. This is not the model target.",
        "identity_when_confirmation_is_known": (
            "confirmation_delay_from_first_observation = elapsed_wait_at_snapshot + remaining_time_until_confirmation"
        ),
        "seed_has_repeated_observations": False,
        "observed_snapshots_have_confirmation_labels": False,
        "live_inference_ready": False,
        "reason": (
            "v2 predicts delay from found_at using the pool at found_at. "
            "A live call happens later, with a different pool, and the available files do not "
            "contain repeated observations or snapshot-to-confirmation labels."
        ),
    }


def legacy_features_are_not_safe() -> list[str]:
    safe = set(SAFE_MODEL_FEATURES)
    return [feature for feature in MODEL_FEATURES if feature not in safe]
