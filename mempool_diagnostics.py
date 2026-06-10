"""Mempool snapshot checksums, ingest metrics, and block-strategy diagnostics."""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import numpy as np
import pandas as pd

from live_diagnostics import block_overlap_pct, block_txid_set


def compute_snapshot_checksum(df: pd.DataFrame) -> str:
    """Deterministic checksum over sorted txids + fee_rate + size."""
    if df.empty or "txid" not in df.columns:
        return "empty"
    work = df[["txid"]].copy()
    work["txid"] = work["txid"].astype(str)
    if "fee_rate" in df.columns:
        work["fee_rate"] = pd.to_numeric(df["fee_rate"], errors="coerce").round(8)
    if "size" in df.columns:
        work["size"] = pd.to_numeric(df["size"], errors="coerce").astype("Int64")
    work = work.sort_values("txid").reset_index(drop=True)
    payload = work.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def pool_dataframe_id(df: Optional[pd.DataFrame]) -> str:
    if df is None:
        return "none"
    return str(id(df))


def pools_are_independent(frozen: Optional[pd.DataFrame], live: Optional[pd.DataFrame]) -> bool:
    if frozen is None or live is None:
        return True
    return id(frozen) != id(live)


def spearman_correlation(a: pd.Series, b: pd.Series) -> Optional[float]:
    a_num = pd.to_numeric(a, errors="coerce")
    b_num = pd.to_numeric(b, errors="coerce")
    mask = a_num.notna() & b_num.notna()
    if mask.sum() < 3:
        return None
    try:
        from scipy.stats import spearmanr

        corr, _ = spearmanr(a_num[mask], b_num[mask])
        return float(corr) if corr is not None and np.isfinite(corr) else None
    except Exception:
        return None


def distribution_summary(series: pd.Series) -> dict[str, float]:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return {"count": 0, "mean": 0.0, "std": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0}
    return {
        "count": int(len(vals)),
        "mean": float(vals.mean()),
        "std": float(vals.std()) if len(vals) > 1 else 0.0,
        "p25": float(vals.quantile(0.25)),
        "p50": float(vals.quantile(0.50)),
        "p75": float(vals.quantile(0.75)),
    }


def score_column_distribution(df: pd.DataFrame, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in ("fee_rate", "rank_score", "final_score", "predicted_waittime"):
        if col in df.columns:
            out[f"{prefix}{col}"] = distribution_summary(df[col])
    return out


def block_pair_diagnostics(
    block_a: pd.DataFrame,
    block_b: pd.DataFrame,
    label_a: str,
    label_b: str,
    pool: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    overlap_a_in_b = block_overlap_pct(block_a, block_b)
    overlap_b_in_a = block_overlap_pct(block_b, block_a)
    set_a = block_txid_set(block_a)
    set_b = block_txid_set(block_b)
    only_a = set_a - set_b
    only_b = set_b - set_a

    diag: dict[str, Any] = {
        "pair": f"{label_a} vs {label_b}",
        "overlap_pct_a_in_b": overlap_a_in_b,
        "overlap_pct_b_in_a": overlap_b_in_a,
        "tx_count_a": len(set_a),
        "tx_count_b": len(set_b),
        "unique_to_a": len(only_a),
        "unique_to_b": len(only_b),
        "jaccard_pct": float(len(set_a & set_b) / max(1, len(set_a | set_b)) * 100.0),
    }

    if pool is not None and not pool.empty and "txid" in pool.columns:
        pool_ids = set(pool["txid"].astype(str))
        rejected_a = pool_ids - set_a
        rejected_b = pool_ids - set_b
        if rejected_a and "fee_rate" in pool.columns:
            sel = pool[pool["txid"].astype(str).isin(set_a)]
            rej = pool[pool["txid"].astype(str).isin(rejected_a)]
            diag[f"{label_a}_selected"] = score_column_distribution(sel, "")
            diag[f"{label_a}_rejected"] = score_column_distribution(rej, "")
        if rejected_b and "fee_rate" in pool.columns:
            sel = pool[pool["txid"].astype(str).isin(set_b)]
            rej = pool[pool["txid"].astype(str).isin(rejected_b)]
            diag[f"{label_b}_selected"] = score_column_distribution(sel, "")
            diag[f"{label_b}_rejected"] = score_column_distribution(rej, "")

    if "rank_score" in block_a.columns and "fee_rate" in block_a.columns:
        diag[f"spearman_rank_fee_{label_a}"] = spearman_correlation(
            block_a["rank_score"], block_a["fee_rate"]
        )
    if "rank_score" in block_b.columns and "fee_rate" in block_b.columns:
        diag[f"spearman_rank_fee_{label_b}"] = spearman_correlation(
            block_b["rank_score"], block_b["fee_rate"]
        )
    if pool is not None and "rank_score" in pool.columns and "fee_rate" in pool.columns:
        diag["spearman_rank_fee_pool"] = spearman_correlation(pool["rank_score"], pool["fee_rate"])

    return diag


def full_strategy_diagnostics(
    miner_block: Optional[pd.DataFrame],
    ai_block: Optional[pd.DataFrame],
    optimized_block: Optional[pd.DataFrame],
    frozen_pool: Optional[pd.DataFrame],
) -> dict[str, Any]:
    result: dict[str, Any] = {"pairs": [], "warnings": []}
    blocks = {
        "Miner": miner_block,
        "AI": ai_block,
        "Optimized": optimized_block,
    }
    present = {k: v for k, v in blocks.items() if v is not None and not v.empty}
    for (la, a), (lb, b) in [
        (("Miner", present.get("Miner")), ("AI", present.get("AI"))),
        (("Miner", present.get("Miner")), ("Optimized", present.get("Optimized"))),
        (("AI", present.get("AI")), ("Optimized", present.get("Optimized"))),
    ]:
        if a is not None and b is not None:
            pair = block_pair_diagnostics(a, b, la, lb, frozen_pool)
            result["pairs"].append(pair)

    pool_spearman = None
    if frozen_pool is not None and not frozen_pool.empty:
        pool_spearman = spearman_correlation(
            frozen_pool.get("rank_score", pd.Series(dtype=float)),
            frozen_pool.get("fee_rate", pd.Series(dtype=float)),
        )
        result["spearman_rank_fee_frozen_pool"] = pool_spearman

    if pool_spearman is not None and pool_spearman > 0.90:
        result["warnings"].append(
            f"Ranker is behaving almost identically to fee ordering "
            f"(Spearman rank_score vs fee_rate = {pool_spearman:.3f} > 0.90)."
        )

    for name, df in present.items():
        if "final_score" in df.columns and "fee_rate" in df.columns:
            s = spearman_correlation(df["final_score"], df["fee_rate"])
            result[f"spearman_final_fee_{name}"] = s
        if "rank_score" in df.columns and "fee_rate" in df.columns:
            s = spearman_correlation(df["rank_score"], df["fee_rate"])
            if s is not None and s > 0.90:
                result["warnings"].append(
                    f"{name} block: rank_score vs fee_rate Spearman = {s:.3f} (> 0.90)."
                )

    return result


def ingest_stats_to_dict(stats: Optional[dict]) -> dict[str, Any]:
    if not stats:
        return {}
    return {
        "current_pool_size": stats.get("current_pool_size", 0),
        "pool_size_before": stats.get("pool_size_before", 0),
        "newly_added_txs": stats.get("newly_added_txs", 0),
        "duplicates_updated": stats.get("duplicates_updated", 0),
        "duplicate_txs_skipped": stats.get("duplicate_txs_skipped", 0),
        "dropped_txs": stats.get("dropped_txs", 0),
        "rolling_limit": stats.get("rolling_limit", 0),
        "monotonic_ok": stats.get("monotonic_ok", True),
    }
