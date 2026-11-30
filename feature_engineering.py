"""Reusable feature engineering functions for mempool transactions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd

from config import FEE_EPSILON


def _validate_required_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def generate_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create `waittime` and `target` exactly as notebook logic.

    target = log1p(waittime), where waittime is mined_at - found_at in seconds.
    Rows with non-positive waittime are removed (same behavior as notebook).
    """
    _validate_required_columns(df, ["found_at", "mined_at"])
    out = df.copy()
    out["found_at"] = pd.to_datetime(out["found_at"], errors="coerce")
    out["mined_at"] = pd.to_datetime(out["mined_at"], errors="coerce")
    out["waittime"] = (out["mined_at"] - out["found_at"]).dt.total_seconds()
    out = out[out["waittime"] > 0]
    out["target"] = np.log1p(out["waittime"])
    return out


def compute_arrival_rank(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add `arrival_time` and `arrival_rank`.

    Preserves notebook behavior: arrival_time is parsed from found_at, then data
    is sorted by arrival_time before percentile rank computation.
    """
    _validate_required_columns(df, ["found_at"])
    out = df.copy()
    out["arrival_time"] = pd.to_datetime(out["found_at"], errors="coerce")
    out = out.sort_values("arrival_time", kind="mergesort")
    out["arrival_rank"] = out["arrival_time"].rank(pct=True)
    return out


def compute_mempool_density(df: pd.DataFrame) -> pd.DataFrame:
    """Add `mempool_density` as count of transactions per arrival_time."""
    _validate_required_columns(df, ["arrival_time", "fee_rate"])
    out = df.copy()
    out["mempool_density"] = out.groupby("arrival_time")["fee_rate"].transform("count")
    return out


def compute_fee_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Add `fee_rank` as percentile rank of fee_rate."""
    _validate_required_columns(df, ["fee_rate"])
    out = df.copy()
    out["fee_rank"] = out["fee_rate"].rank(pct=True)
    return out


def compute_fee_per_weight(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add `fee_per_weight` with division-by-zero safety.

    Rows are not dropped here; downstream code can decide how to handle NaNs.
    """
    _validate_required_columns(df, ["fee_rate", "weight"])
    out = df.copy()
    weight = pd.to_numeric(out["weight"], errors="coerce")
    fee_rate = pd.to_numeric(out["fee_rate"], errors="coerce")
    out["fee_per_weight"] = np.where(weight == 0, np.nan, fee_rate / weight)
    return out


def compute_tx_age_seconds(
    df: pd.DataFrame,
    reference_time: Optional[Union[datetime, pd.Timestamp, pd.Series]] = None,
) -> pd.DataFrame:
    """
    Seconds between found_at and a reference time.

    Offline training uses mined_at (confirmation). Live inference uses UTC now.
    """
    _validate_required_columns(df, ["found_at"])
    out = df.copy()
    found = pd.to_datetime(out["found_at"], errors="coerce", utc=True)

    if reference_time is not None:
        ref = reference_time
    elif "mined_at" in out.columns:
        ref = pd.to_datetime(out["mined_at"], errors="coerce", utc=True)
    else:
        ref = pd.Timestamp.now(tz=timezone.utc)

    if isinstance(ref, pd.Series):
        age = (ref - found).dt.total_seconds()
    else:
        ref_ts = pd.to_datetime(ref, errors="coerce", utc=True)
        age = (ref_ts - found).dt.total_seconds()

    out["tx_age_seconds"] = pd.to_numeric(age, errors="coerce").clip(lower=0)
    return out


def compute_non_fee_pool_features(
    df: pd.DataFrame,
    fee_epsilon: float = FEE_EPSILON,
) -> pd.DataFrame:
    """
    Pool-relative non-fee signals (computed on the full batch / frozen pool).

    - urgency_score = tx_age_seconds / max(fee_rate, epsilon)
    - higher_fee_competitor_count
    - fee_gap_to_pool_max
    - relative_age_percentile
    """
    _validate_required_columns(df, ["fee_rate"])
    if "tx_age_seconds" not in df.columns:
        raise ValueError("compute_tx_age_seconds must run before compute_non_fee_pool_features")

    out = df.copy()
    fee = pd.to_numeric(out["fee_rate"], errors="coerce")
    pool_max = float(fee.max()) if fee.notna().any() else 0.0
    out["fee_gap_to_pool_max"] = pool_max - fee

    fee_rank_desc = fee.rank(ascending=False, method="min")
    out["higher_fee_competitor_count"] = (fee_rank_desc - 1).fillna(0).astype(int)

    age = pd.to_numeric(out["tx_age_seconds"], errors="coerce")
    out["relative_age_percentile"] = age.rank(pct=True)

    fee_vals = fee.to_numpy(dtype=float)
    age_vals = age.to_numpy(dtype=float)
    out["urgency_score"] = age_vals / np.maximum(fee_vals, fee_epsilon)

    return out


def generate_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all engineered features used in current notebook pipeline.

    Includes:
    - target generation (waittime/target)
    - derived transform features
    - ranking/congestion features
    - fee efficiency feature
    """
    _validate_required_columns(df, ["fee_rate", "size", "weight", "found_at", "mined_at"])

    out = generate_target(df)

    # Existing notebook derived features
    out["fee_per_byte"] = out["fee_rate"] / out["size"]
    out["log_size"] = np.log1p(out["size"])
    out["log_fee_rate"] = np.log1p(out["fee_rate"])
    out["fee_percentile"] = out["fee_rate"].rank(pct=True)
    out["size_percentile"] = out["size"].rank(pct=True)

    # Cleanup infinities column-wise (avoids full-frame copy on large DataFrames)
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        values = out[col].to_numpy(copy=False)
        inf_mask = ~np.isfinite(values)
        if inf_mask.any():
            out.loc[inf_mask, col] = np.nan
    out = out.dropna()

    # Existing notebook "new features" stage
    out = compute_arrival_rank(out)
    out = compute_mempool_density(out)
    out = compute_fee_rank(out)
    out = compute_fee_per_weight(out)
    out = compute_tx_age_seconds(out)
    out = compute_non_fee_pool_features(out)

    return out


def generate_live_features(
    df: pd.DataFrame,
    reference_time: Optional[Union[datetime, pd.Timestamp]] = None,
) -> pd.DataFrame:
    """
    Feature pipeline for live mempool batches (no mined_at / historical waittime).

    Uses the same derived and ranking features as offline mode, but skips
    target generation because live transactions are not yet confirmed.

    reference_time:
        Instant used for `tx_age_seconds`. Defaults to UTC now (dashboard behavior).
        Pass the snapshot capture timestamp when replaying a saved freeze so
        age features are reproducible.
    """
    _validate_required_columns(df, ["fee_rate", "size", "weight", "found_at"])

    out = df.copy()
    # input_refs is dependency metadata. A missing value is not a reason to drop the row.
    if "input_refs" in out.columns:
        out = out.drop(columns=["input_refs"])
    if "input_ref_note" in out.columns:
        out = out.drop(columns=["input_ref_note"])
    out["found_at"] = pd.to_datetime(out["found_at"], errors="coerce")
    out["fee_rate"] = pd.to_numeric(out["fee_rate"], errors="coerce")
    out["size"] = pd.to_numeric(out["size"], errors="coerce")
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out = out.dropna(subset=["fee_rate", "size", "weight", "found_at"])
    out = out[out["size"] > 0]

    out["fee_per_byte"] = out["fee_rate"] / out["size"]
    out["log_size"] = np.log1p(out["size"])
    out["log_fee_rate"] = np.log1p(out["fee_rate"])
    out["fee_percentile"] = out["fee_rate"].rank(pct=True)
    out["size_percentile"] = out["size"].rank(pct=True)

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna()

    out = compute_arrival_rank(out)
    out = compute_mempool_density(out)
    out = compute_fee_rank(out)
    out = compute_fee_per_weight(out)
    age_ref = reference_time if reference_time is not None else datetime.now(timezone.utc)
    out = compute_tx_age_seconds(out, reference_time=age_ref)
    out = compute_non_fee_pool_features(out)

    return out.reset_index(drop=True)
