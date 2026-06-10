"""Reusable block construction logic for miner and AI flows."""



from __future__ import annotations



from typing import Optional, Sequence



import numpy as np
import pandas as pd

from config import (

    AI_HIGH_SCORE_PERCENTILE,

    BLOCK_CONSTRAINED_FILL_TARGET,

    BLOCK_CONSTRAINED_MIN_LIMIT,

    BLOCK_FULL_POOL_RATIO,

    BLOCK_SIZE_LIMIT,

    HYBRID_DENSITY_WEIGHT,

    HYBRID_EFFICIENCY_WEIGHT,

    HYBRID_FEE_WEIGHT,

    HYBRID_LATENCY_BONUS_WEIGHT,

    HYBRID_RANK_WEIGHT,

    HYBRID_SCORE_COL,

    HYBRID_UTILIZATION_WEIGHT,

    MIN_AI_FEE_RATE_PERCENTILE,

)

from models import predict_rank
from scoring import HybridScoreCalibrator, compute_hybrid_score, _safe_minmax_normalize_local
from feature_engineering import generate_live_features





def calculate_block_size(block_df: pd.DataFrame, size_col: str = "size") -> float:

    """Return total block size from transaction size column."""

    if size_col not in block_df.columns:

        return 0.0

    return float(pd.to_numeric(block_df[size_col], errors="coerce").fillna(0).sum())





def compute_effective_block_limit(

    mempool_df: pd.DataFrame,

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    size_col: str = "size",

) -> int:

    """

    Block byte limit for the next block.



    If the whole mempool fits under BLOCK_SIZE_LIMIT, returns a smaller cap

    (~70% of pool bytes) so miner (fee) and AI (hybrid score) pick different txs.

    """

    pool_bytes = calculate_block_size(mempool_df, size_col=size_col)

    if pool_bytes <= 0:

        return block_size_limit

    if pool_bytes >= block_size_limit * BLOCK_FULL_POOL_RATIO:

        return block_size_limit



    target = int(pool_bytes * BLOCK_CONSTRAINED_FILL_TARGET)

    capped = max(target, BLOCK_CONSTRAINED_MIN_LIMIT)

    return min(capped, block_size_limit - 1, max(pool_bytes - 1, 1))





def greedy_block_fill(

    df: pd.DataFrame,

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    size_col: str = "size",

) -> pd.DataFrame:

    """Greedily fill block while preserving block_size_limit."""

    if size_col not in df.columns:

        raise ValueError(f"Missing required size column: {size_col}")



    block = []

    current_size = 0



    for _, row in df.iterrows():

        tx_size = row[size_col]



        if tx_size <= 0:

            continue



        if current_size + tx_size <= block_size_limit:

            block.append(row)

            current_size += tx_size



    return pd.DataFrame(block)





def build_miner_block(

    df: pd.DataFrame,

    fee_col: str = "fee_rate",

    size_col: str = "size",

    block_size_limit: int = BLOCK_SIZE_LIMIT,

) -> pd.DataFrame:

    """Build traditional PoW miner block by highest fee rate first."""

    if fee_col not in df.columns:

        raise ValueError(f"Missing required fee column: {fee_col}")



    df_sorted = df.sort_values(by=fee_col, ascending=False)

    block_df = greedy_block_fill(

        df=df_sorted,

        block_size_limit=block_size_limit,

        size_col=size_col,

    )

    block_df.attrs["block_name"] = "PoW Miner Block"

    block_df.attrs["build_strategy"] = "miner_fee"

    return block_df





def _ensure_model_features(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Ensure ranker feature columns exist (engineer on the fly for frozen/live pools)."""
    work = df.copy()
    missing = [f for f in features if f not in work.columns]
    if not missing:
        return work

    if "found_at" not in work.columns:
        work["found_at"] = pd.Timestamp.now(tz="UTC")
    if "weight" not in work.columns and "size" in work.columns:
        work["weight"] = pd.to_numeric(work["size"], errors="coerce") * 4

    try:
        engineered = generate_live_features(work)
    except ValueError:
        return work

    if engineered.empty:
        return work

    if "txid" in work.columns and "txid" in engineered.columns:
        feat_cols = [f for f in features if f in engineered.columns]
        if not feat_cols:
            return work
        eng_sub = engineered[["txid", *feat_cols]].drop_duplicates("txid", keep="last")
        return work.merge(eng_sub, on="txid", how="left", suffixes=("", "_eng"))

    if len(engineered) == len(work):
        for col in features:
            if col in engineered.columns:
                work[col] = engineered[col].values
    return work


def _score_pool_for_ai(

    df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    calibrator: Optional[HybridScoreCalibrator],

    *,

    economic_mode: bool = True,

    latency_bonus_weight: Optional[float] = None,

) -> pd.DataFrame:

    scored_df = _ensure_model_features(df, features)
    missing = [f for f in features if f not in scored_df.columns]

    if missing:
        if "rank_score" in df.columns and pd.to_numeric(df["rank_score"], errors="coerce").notna().sum() >= 3:
            scored_df = df.copy()
            if "fee_per_weight" not in scored_df.columns and "fee_rate" in scored_df.columns:
                weight = pd.to_numeric(scored_df.get("weight"), errors="coerce")
                fee = pd.to_numeric(scored_df["fee_rate"], errors="coerce")
                scored_df["fee_per_weight"] = np.where(weight > 0, fee / weight, np.nan)
        else:
            raise ValueError(f"Missing required feature columns: {missing}")
    else:
        scored_df["rank_score"] = predict_rank(ranker=ranker, df=scored_df, features=features)

    if "rank_score" not in scored_df.columns or scored_df["rank_score"].isna().all():
        if "rank_score" in df.columns:
            scored_df["rank_score"] = pd.to_numeric(df["rank_score"], errors="coerce")
        else:
            raise ValueError("rank_score unavailable for AI block construction")

    bonus_w = HYBRID_LATENCY_BONUS_WEIGHT if latency_bonus_weight is None else latency_bonus_weight

    scored_df = compute_hybrid_score(
        scored_df,
        rank_weight=HYBRID_RANK_WEIGHT,
        fee_weight=HYBRID_FEE_WEIGHT,
        efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
        density_weight=HYBRID_DENSITY_WEIGHT,
        utilization_weight=HYBRID_UTILIZATION_WEIGHT,
        latency_bonus_weight=bonus_w,
        latency_weight=0.0,
        calibrator=calibrator,
        economic_mode=economic_mode,
        pool_local_blend=0.55,
    )

    return scored_df





def build_ai_block(

    df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    sort_col: str = HYBRID_SCORE_COL,

    size_col: str = "size",

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    rank_weight: Optional[float] = None,

    fee_weight: Optional[float] = None,

    efficiency_weight: Optional[float] = None,

    density_weight: Optional[float] = None,

    latency_weight: Optional[float] = None,

    calibrator: Optional[HybridScoreCalibrator] = None,

) -> pd.DataFrame:

    """

    Build AI block using economics-first hybrid scoring (latency is secondary).

    """

    _ = rank_weight, fee_weight, efficiency_weight, density_weight, latency_weight



    scored_df = _score_pool_for_ai(df, ranker, features, calibrator, economic_mode=True)

    if sort_col not in scored_df.columns:
        raise ValueError(f"Missing sort column: {sort_col}")

    scored_df[sort_col] = pd.to_numeric(scored_df[sort_col], errors="coerce").fillna(0.0)

    # Drop only extreme low-fee spam; keep pool large enough for tight block packing.
    if MIN_AI_FEE_RATE_PERCENTILE > 0 and "fee_rate" in scored_df.columns:
        fee_cutoff = scored_df["fee_rate"].quantile(MIN_AI_FEE_RATE_PERCENTILE)
        score_high = scored_df[sort_col].quantile(AI_HIGH_SCORE_PERCENTILE)
        if pd.notna(fee_cutoff):
            keep_mask = scored_df["fee_rate"] >= fee_cutoff
            if pd.notna(score_high):
                keep_mask = keep_mask | (scored_df[sort_col] >= score_high)
            filtered = scored_df.loc[keep_mask].copy()
            min_keep = max(int(len(scored_df) * 0.85), 50)
            if len(filtered) >= min_keep:
                scored_df = filtered

    # Pack-friendly ordering: hybrid score, then fee rate, then smaller txs (better fill).
    df_sorted = scored_df.sort_values(
        by=[sort_col, "fee_rate", size_col],
        ascending=[False, False, True],
    )
    block_df = greedy_block_fill(df_sorted, block_size_limit=block_size_limit, size_col=size_col)

    if block_df.empty and block_size_limit > 0:
        # Small byte limits: pack smallest txs with best scores first.
        small_first = scored_df.sort_values(
            by=[sort_col, size_col],
            ascending=[False, True],
        )
        block_df = greedy_block_fill(small_first, block_size_limit=block_size_limit, size_col=size_col)

    block_df.attrs["block_name"] = "AI Ranker Block"

    block_df.attrs["build_strategy"] = "ai_economic_hybrid"

    block_df.attrs["scored_pool"] = scored_df

    return block_df





def build_ai_block_economic_fallback(

    df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    size_col: str = "size",

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    calibrator: Optional[HybridScoreCalibrator] = None,

) -> pd.DataFrame:

    """

    Miner-preserving fallback: maximize fee economics with light ML rank tie-break.

    No latency bonus — avoids latency-minimization scheduling.

    """

    scored_df = _score_pool_for_ai(

        df,

        ranker,

        features,

        calibrator,

        economic_mode=True,

        latency_bonus_weight=0.0,

    )

    fee_norm = _safe_minmax_normalize_local(scored_df["fee_rate"])

    eff_norm = _safe_minmax_normalize_local(scored_df["fee_per_weight"])

    rank_norm = _safe_minmax_normalize_local(scored_df["rank_score"])

    scored_df["economic_sort_score"] = 0.55 * fee_norm + 0.30 * eff_norm + 0.15 * rank_norm

    fee_cutoff = scored_df["fee_rate"].quantile(MIN_AI_FEE_RATE_PERCENTILE)
    pool = scored_df.loc[scored_df["fee_rate"] >= fee_cutoff].copy() if pd.notna(fee_cutoff) else scored_df
    if len(pool) < max(int(len(scored_df) * 0.85), 50):
        pool = scored_df

    pool = pool.sort_values(
        by=["economic_sort_score", "fee_rate", size_col],
        ascending=[False, False, True],
    )

    block_df = greedy_block_fill(pool, block_size_limit=block_size_limit, size_col=size_col)

    block_df.attrs["block_name"] = "AI Ranker Block (economic fallback)"

    block_df.attrs["build_strategy"] = "ai_economic_fallback"

    block_df.attrs["scored_pool"] = scored_df

    return block_df





def build_ai_block_from_miner_seed(

    pool_df: pd.DataFrame,

    miner_block_df: pd.DataFrame,

    ranker: object,

    features: Sequence[str],

    block_size_limit: int = BLOCK_SIZE_LIMIT,

    calibrator: Optional[HybridScoreCalibrator] = None,

    size_col: str = "size",

) -> pd.DataFrame:

    """

    Start from miner block composition, allow only utility-positive replacements.

    """

    miner_ids = set(miner_block_df["txid"].astype(str)) if "txid" in miner_block_df.columns else set()

    scored_pool = _score_pool_for_ai(pool_df, ranker, features, calibrator, economic_mode=True)



    block = miner_block_df.copy()

    block_size = float(calculate_block_size(block, size_col))

    if "txid" not in scored_pool.columns:

        block.attrs["build_strategy"] = "ai_miner_seed_no_txid"

        return block



    candidates = scored_pool[~scored_pool["txid"].astype(str).isin(miner_ids)].copy()

    if candidates.empty:

        block.attrs["build_strategy"] = "ai_miner_seed_unchanged"

        return block



    candidates = candidates.sort_values(HYBRID_SCORE_COL, ascending=False)

    for _, cand in candidates.iterrows():

        cand_size = float(cand[size_col])

        if cand_size <= 0:

            continue

        if block_size + cand_size > block_size_limit:

            continue

        if block.empty or HYBRID_SCORE_COL not in block.columns:

            break

        worst_idx = block[HYBRID_SCORE_COL].idxmin()

        worst = block.loc[worst_idx]

        worst_size = float(worst[size_col])

        if float(cand[HYBRID_SCORE_COL]) <= float(worst[HYBRID_SCORE_COL]):

            continue

        if float(cand.get("fee_rate", 0)) < float(worst.get("fee_rate", 0)) * 0.95:

            continue

        block = block.drop(index=worst_idx)

        block = pd.concat([block, pd.DataFrame([cand])], ignore_index=True)

        block_size = block_size - worst_size + cand_size



    block.attrs["block_name"] = "AI Ranker Block (miner-seeded)"

    block.attrs["build_strategy"] = "ai_miner_seed"

    block.attrs["scored_pool"] = scored_pool

    return block


