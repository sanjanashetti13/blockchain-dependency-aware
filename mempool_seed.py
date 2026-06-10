"""Load a large initial mempool from the historical dataset (not live API)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import (
    DEFAULT_MEMPOOL_DATASET,
    INITIAL_MEMPOOL_TRANSACTIONS,
    PREPROCESS_PARQUET_COLUMNS,
    RANDOM_STATE,
    SEED_MEMPOOL_CACHE_PATH,
)
from feature_engineering import generate_live_features
from preprocessing import preprocess_transactions


def _parquet_columns(path: Path) -> list[str]:
    schema = pq.read_schema(path)
    names = set(schema.names)
    cols = [c for c in PREPROCESS_PARQUET_COLUMNS if c in names]
    if "txid" in names:
        cols.append("txid")
    return cols or list(names)


def sample_transactions_from_parquet(
    path: Path,
    n: int,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Sample ``n`` rows from a large parquet file without loading the full table.

    Reads a random subset of row groups, then samples down to ``n`` rows.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    pf = pq.ParquetFile(path)
    columns = _parquet_columns(path)
    total_rows = pf.metadata.num_rows
    if total_rows == 0:
        return pd.DataFrame()

    n = min(n, total_rows)
    rng = np.random.default_rng(random_state)
    rg_order = rng.permutation(pf.num_row_groups)

    parts: list[pd.DataFrame] = []
    collected = 0
    for rg_idx in rg_order:
        if collected >= n:
            break
        table = pf.read_row_group(int(rg_idx), columns=columns)
        part = table.to_pandas()
        if part.empty:
            continue
        parts.append(part)
        collected += len(part)

    if not parts:
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    if len(combined) > n:
        combined = combined.sample(n=n, random_state=random_state)
    return combined.reset_index(drop=True)


def _ensure_txids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "txid" not in out.columns:
        out["txid"] = [f"seed_{i:08d}" for i in range(len(out))]
    else:
        out["txid"] = out["txid"].astype(str)
        missing = out["txid"].isna() | (out["txid"] == "")
        if missing.any():
            out.loc[missing, "txid"] = [
                f"seed_{i:08d}" for i in np.where(missing)[0]
            ]
    return out


def prepare_seed_mempool_raw(
    n: int = INITIAL_MEMPOOL_TRANSACTIONS,
    dataset_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Sample and preprocess historical transactions for mempool seeding."""
    path = Path(dataset_path or DEFAULT_MEMPOOL_DATASET)
    raw = sample_transactions_from_parquet(path, n=n)
    if raw.empty:
        return raw

    raw = _ensure_txids(raw)
    processed = preprocess_transactions(raw)
    return processed


def prepare_seed_mempool_featured(
    n: int = INITIAL_MEMPOOL_TRANSACTIONS,
    dataset_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Preprocess + live feature engineering for model-ready mempool rows."""
    processed = prepare_seed_mempool_raw(n=n, dataset_path=dataset_path)
    if processed.empty:
        return processed
    return generate_live_features(processed)


def load_or_build_seed_cache(
    n: int = INITIAL_MEMPOOL_TRANSACTIONS,
    dataset_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Load featured seed mempool from disk cache when available.

    Cache invalidates when the source dataset file mtime changes.
    """
    src = Path(dataset_path or DEFAULT_MEMPOOL_DATASET)
    cache = Path(cache_path or SEED_MEMPOOL_CACHE_PATH)
    src_mtime = src.stat().st_mtime if src.exists() else 0.0

    meta_path = cache.with_suffix(".meta.json")
    if cache.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if float(meta.get("src_mtime", -1)) == src_mtime and int(meta.get("n", 0)) == n:
                return pd.read_parquet(cache)
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    featured = prepare_seed_mempool_featured(n=n, dataset_path=src)
    if featured.empty:
        return featured

    cache.parent.mkdir(parents=True, exist_ok=True)
    featured.to_parquet(cache, index=False)
    meta_path.write_text(
        json.dumps({"src_mtime": src_mtime, "n": n}),
        encoding="utf-8",
    )
    return featured


def seed_pool_stats(df: pd.DataFrame) -> dict:
    now = datetime.now(timezone.utc)
    return {
        "count": len(df),
        "vsize": int(pd.to_numeric(df.get("size"), errors="coerce").fillna(0).sum()),
        "total_fee": float(pd.to_numeric(df.get("fee_rate"), errors="coerce").fillna(0).sum()),
        "fee_histogram": [],
        "rolling_count": len(df),
        "batch_added": len(df),
        "last_updated": now,
        "seeded_from_dataset": True,
    }
