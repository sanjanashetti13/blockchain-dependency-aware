"""Shared orchestration helpers for notebooks and Streamlit app."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from config import (
    LOW_SAMPLE_SIZE,
    MID_BUCKET_RATIO,
    MID_SAMPLE_SIZE,
    RANDOM_STATE,
    TOP_BUCKET_RATIO,
    TOP_SAMPLE_SIZE,
)
from feature_engineering import generate_all_features
from preprocessing import preprocess_transactions


DataSource = Union[str, Path, pd.DataFrame, bytes]


def ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize datetimes to UTC-aware for safe comparisons."""
    if dt is None:
        return None
    if isinstance(dt, pd.Timestamp):
        dt = dt.to_pydatetime()
    if not isinstance(dt, datetime):
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def seconds_since(
    past: Optional[datetime],
    now: Optional[datetime] = None,
) -> float:
    """Elapsed seconds from ``past`` to ``now`` (UTC-safe)."""
    if past is None:
        return float("inf")
    past_utc = ensure_utc(past)
    now_utc = ensure_utc(now) if now is not None else utc_now()
    if past_utc is None or now_utc is None:
        return float("inf")
    return (now_utc - past_utc).total_seconds()


def smart_sample_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stratified fee-rate sampling for manageable runtime.

    Uses quantile buckets (no full sort) to stay memory-efficient on large datasets.
    """
    n = len(df)
    if n == 0:
        return df

    q_high = df["fee_rate"].quantile(1.0 - TOP_BUCKET_RATIO)
    q_mid = df["fee_rate"].quantile(1.0 - MID_BUCKET_RATIO)

    top = df[df["fee_rate"] >= q_high]
    mid = df[(df["fee_rate"] < q_high) & (df["fee_rate"] >= q_mid)]
    low = df[df["fee_rate"] < q_mid]

    top_sample = top.sample(n=min(TOP_SAMPLE_SIZE, len(top)), random_state=RANDOM_STATE)
    mid_sample = mid.sample(n=min(MID_SAMPLE_SIZE, len(mid)), random_state=RANDOM_STATE)
    low_sample = low.sample(n=min(LOW_SAMPLE_SIZE, len(low)), random_state=RANDOM_STATE)

    return pd.concat([top_sample, mid_sample, low_sample]).reset_index(drop=True)


def build_featured_sample(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run full offline pipeline: preprocess -> sample -> feature engineering.

    Sampling runs before feature engineering so large parquet files (10M+ rows)
    do not require multi-gigabyte in-memory transforms.
    """
    processed = preprocess_transactions(raw_df)
    sampled = smart_sample_transactions(processed)
    return generate_all_features(sampled)


def load_uploaded_dataset(uploaded_file) -> pd.DataFrame:
    """Load an uploaded CSV or Parquet file from Streamlit file uploader."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    raise ValueError("Unsupported upload format. Use CSV or Parquet.")


def load_dataset_from_source(source: DataSource) -> pd.DataFrame:
    """Load dataset from path, bytes buffer, or in-memory DataFrame."""
    if isinstance(source, pd.DataFrame):
        return source.copy()

    if isinstance(source, bytes):
        try:
            return pd.read_parquet(io.BytesIO(source))
        except Exception:
            return pd.read_csv(io.BytesIO(source))

    path = Path(source)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported dataset format: {suffix}")
