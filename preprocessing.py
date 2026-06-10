"""Reusable transaction data loading and preprocessing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from config import DEFAULT_MEMPOOL_DATASET, PREPROCESS_PARQUET_COLUMNS


DataPath = Union[str, Path]


def load_transaction_dataset(path: DataPath = DEFAULT_MEMPOOL_DATASET) -> pd.DataFrame:
    """
    Load a transaction dataset from parquet or CSV.

    Keeping this generic helps support uploaded files now and streaming adapters later.
    """
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix == ".parquet":
        try:
            return pd.read_parquet(data_path, columns=PREPROCESS_PARQUET_COLUMNS)
        except (KeyError, ValueError):
            return pd.read_parquet(data_path)
    if suffix == ".csv":
        return pd.read_csv(data_path)

    raise ValueError(f"Unsupported dataset format: {suffix}")


def preprocess_transactions(tx_df: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduce notebook preprocessing logic in a reusable function.

    Includes:
    - timestamp normalization
    - latency/target creation
    - column standardization for alternate field names
    - numeric coercion and invalid row filtering
    """
    df = tx_df.copy()

    # Timestamp normalization for latency calculation
    df["found_at"] = pd.to_datetime(df["found_at"], errors="coerce")
    df["mined_at"] = pd.to_datetime(df["mined_at"], errors="coerce")

    # Target creation
    df["waittime"] = (df["mined_at"] - df["found_at"]).dt.total_seconds()
    df = df[df["waittime"] > 0]
    df["target"] = np.log1p(df["waittime"])

    # Column standardization for dataset compatibility
    if "fee_rate_original" in df.columns:
        df["fee_rate"] = df["fee_rate_original"]
    if "weight_orig" in df.columns:
        df["weight"] = df["weight_orig"]
    if "weight_original" in df.columns and "weight" not in df.columns:
        df["weight"] = df["weight_original"]
    if "size_original" in df.columns and "size" not in df.columns:
        df["size"] = df["size_original"]

    # Cleaning and type normalization
    df["fee_rate"] = pd.to_numeric(df["fee_rate"], errors="coerce")
    df["size"] = pd.to_numeric(df["size"], errors="coerce")
    if "weight" in df.columns:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    else:
        df["weight"] = np.nan

    missing_weight = df["weight"].isna() | (df["weight"] <= 0)
    df.loc[missing_weight, "weight"] = df.loc[missing_weight, "size"] * 4

    required_cols = ["fee_rate", "size", "weight", "target"]
    df = df.dropna(subset=required_cols)
    df = df[df["size"] > 0]

    return df.reset_index(drop=True)


def load_and_preprocess_transactions(
    path: DataPath = DEFAULT_MEMPOOL_DATASET,
) -> pd.DataFrame:
    """Convenience wrapper used by app/notebook orchestration layers."""
    raw_df = load_transaction_dataset(path)
    return preprocess_transactions(raw_df)
