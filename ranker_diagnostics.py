"""Diagnostic study: AI vs Miner convergence and ranker information content."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import (
    FEATURE_IMPORTANCE_TOP_N,
    FEE_DERIVED_FEATURES,
    MODEL_FEATURES,
    RANKER_FEE_DOMINANCE_WARNING_PCT,
    TRAINING_REFERENCE_STATS_PATH,
)
from live_diagnostics import block_txid_set
from models import extract_ranker_feature_importance, predict_rank, summarize_feature_importance
from scoring import HybridScoreCalibrator, compute_hybrid_score


def _safe_spearman(a: pd.Series, b: pd.Series) -> Optional[float]:
    a_clean = pd.to_numeric(a, errors="coerce")
    b_clean = pd.to_numeric(b, errors="coerce")
    mask = a_clean.notna() & b_clean.notna()
    if mask.sum() < 3:
        return None
    corr, _ = spearmanr(a_clean[mask], b_clean[mask])
    if not np.isfinite(corr):
        return None
    return float(corr)


def _top_n_txids(df: pd.DataFrame, sort_col: str, n: int = 50) -> set[str]:
    if df.empty or sort_col not in df.columns:
        return set()
    work = df.copy()
    if "txid" not in work.columns:
        work["txid"] = work.index.astype(str)
    ordered = work.sort_values(sort_col, ascending=False).head(n)
    return set(ordered["txid"].astype(str))


def _overlap_pct(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 100.0
    if not set_a or not set_b:
        return 0.0
    return (len(set_a.intersection(set_b)) / max(1, len(set_a.union(set_b)))) * 100.0


def _load_metadata_feature_importance() -> dict:
    if not TRAINING_REFERENCE_STATS_PATH.exists():
        return {}
    try:
        payload = json.loads(TRAINING_REFERENCE_STATS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    return payload.get("feature_importance", {}) if isinstance(payload, dict) else {}


def _fee_feature_importance_pct(importance_df: pd.DataFrame) -> float:
    if importance_df.empty:
        return 0.0
    return float(
        importance_df.loc[importance_df["feature"].isin(FEE_DERIVED_FEATURES), "importance_pct"].sum()
    )


def _propose_non_fee_signals(fee_dominance_pct: float) -> list[str]:
    if fee_dominance_pct <= 80.0:
        return [
            "Current non-fee features already contribute ≥20% ranker importance; "
            "focus on calibration and block-level utility constraints."
        ]
    return [
        "mempool_age_seconds — time-in-mempool pressure (distinct from fee)",
        "descendant_count / cpfp_cluster_size — RBF/CPFP structure",
        "input_count & output_count — script complexity proxy",
        "witness_discount_ratio — segwit weight efficiency",
        "replace_by_fee_flag — eviction/replacement risk",
        "ancestor_fee_rate — package-aware economics",
        "local_congestion_bucket — fee regime at arrival time",
        "proximity_to_block_template — distance from current tip feerate",
    ]


def run_convergence_diagnostics(
    pool: pd.DataFrame,
    miner_block: pd.DataFrame,
    ai_block: pd.DataFrame,
    ranker: object,
    features: Sequence[str] = MODEL_FEATURES,
    calibrator: Optional[HybridScoreCalibrator] = None,
    top_n: int = 50,
) -> dict[str, Any]:
    """
    Diagnostic study on frozen pool + built blocks.

    Does not modify blocks — measures correlation, overlap, and ranker information content.
    """
    work = pool.copy()
    if "rank_score" not in work.columns:
        work["rank_score"] = predict_rank(ranker, work, features)
    if "final_score" not in work.columns:
        work = compute_hybrid_score(work, calibrator=calibrator)

    if "fee_rank" not in work.columns and "fee_rate" in work.columns:
        work["fee_rank"] = work["fee_rate"].rank(pct=True)

    miner_order = miner_block.copy()
    if "txid" not in miner_order.columns:
        miner_order["txid"] = miner_order.index.astype(str)
    miner_order = miner_order.sort_values("fee_rate", ascending=False).reset_index(drop=True)
    miner_order["miner_rank_position"] = np.arange(1, len(miner_order) + 1)

    merged = work.merge(
        miner_order[["txid", "miner_rank_position"]],
        on="txid",
        how="inner",
    )
    if "final_score" in merged.columns:
        merged["ai_sort_position"] = merged["final_score"].rank(ascending=False, method="first")
        final_vs_miner = _safe_spearman(merged["final_score"], -merged["miner_rank_position"])
    else:
        final_vs_miner = None

    corr_rank_fee = _safe_spearman(work["rank_score"], work["fee_rate"])
    corr_rank_fee_rank = _safe_spearman(work["rank_score"], work["fee_rank"])
    corr_final_fee = _safe_spearman(work["final_score"], work["fee_rate"]) if "final_score" in work.columns else None

    top_miner_fee = _top_n_txids(miner_block, "fee_rate", n=top_n)
    top_ai_final = _top_n_txids(ai_block, "final_score" if "final_score" in ai_block.columns else "rank_score", n=top_n)
    top_ai_fee = _top_n_txids(ai_block, "fee_rate", n=top_n)
    top_pool_rank = _top_n_txids(work, "rank_score", n=top_n)
    top_pool_fee = _top_n_txids(work, "fee_rate", n=top_n)

    miner_ids = set(miner_block["txid"].astype(str)) if "txid" in miner_block.columns else set()
    ai_ids = set(ai_block["txid"].astype(str)) if "txid" in ai_block.columns else set()
    block_tx_overlap = _overlap_pct(miner_ids, ai_ids)

    importance_df = extract_ranker_feature_importance(ranker, features)
    if importance_df.empty:
        meta_imp = _load_metadata_feature_importance()
        if meta_imp.get("full_table"):
            importance_df = pd.DataFrame(meta_imp["full_table"])

    imp_summary = summarize_feature_importance(importance_df, top_n=FEATURE_IMPORTANCE_TOP_N)
    fee_dom_pct = float(imp_summary["fee_derived_importance_pct"])
    non_fee_pct = float(imp_summary["non_fee_importance_pct"])
    primarily_fee_driven = fee_dom_pct > RANKER_FEE_DOMINANCE_WARNING_PCT

    ranker_beyond_fee = (corr_rank_fee is not None and abs(corr_rank_fee) < 0.85) or non_fee_pct >= 30.0

    report_lines = [
        "# AI vs Miner Convergence — Ranker Diagnostic Study",
        "",
        "## Correlation analysis (Spearman, on frozen/scored pool)",
        f"- rank_score vs fee_rate: **{corr_rank_fee:.4f}**" if corr_rank_fee is not None else "- rank_score vs fee_rate: n/a",
        f"- rank_score vs fee_rank: **{corr_rank_fee_rank:.4f}**" if corr_rank_fee_rank is not None else "- rank_score vs fee_rank: n/a",
        f"- final_score vs fee_rate: **{corr_final_fee:.4f}**" if corr_final_fee is not None else "- final_score vs fee_rate: n/a",
        f"- final_score vs miner ordering: **{final_vs_miner:.4f}**" if final_vs_miner is not None else "- final_score vs miner ordering: n/a",
        "",
        "## Top-50 transaction overlap",
        f"- Top {top_n} Miner (by fee_rate) ∩ Top {top_n} AI (by final_score): **{_overlap_pct(top_miner_fee, top_ai_final):.1f}%**",
        f"- Top {top_n} Miner ∩ Top {top_n} AI (by fee_rate): **{_overlap_pct(top_miner_fee, top_ai_fee):.1f}%**",
        f"- Built block tx overlap (Miner vs AI): **{block_tx_overlap:.1f}%**",
        f"- Top {top_n} pool rank_score ∩ Top {top_n} pool fee_rate: **{_overlap_pct(top_pool_rank, top_pool_fee):.1f}%**",
        "",
        "## Ranker feature importance (XGBRanker gain)",
        "",
        "### Top 10 most important features",
    ]
    top_rows = importance_df.head(FEATURE_IMPORTANCE_TOP_N) if not importance_df.empty else pd.DataFrame()
    if not top_rows.empty:
        for _, row in top_rows.iterrows():
            report_lines.append(f"- {row['feature']}: **{row['importance_pct']:.1f}%**")
    else:
        report_lines.append("- n/a (retrain models to populate importance)")

    report_lines.extend([
        "",
        f"- Fee-derived features ({', '.join(FEE_DERIVED_FEATURES)}): **{fee_dom_pct:.1f}%**",
        f"- Non-fee features: **{non_fee_pct:.1f}%**",
        "",
    ])
    if primarily_fee_driven:
        report_lines.append(
            f'> **Ranker behavior is still primarily fee-driven.** '
            f'(Fee-derived importance > {RANKER_FEE_DOMINANCE_WARNING_PCT:.0f}%)'
        )
        report_lines.append("")

    report_lines.extend([
        "## Interpretation",
    ])

    if corr_rank_fee is not None and abs(corr_rank_fee) > 0.90:
        report_lines.append(
            "- rank_score is **highly collinear** with fee_rate → ranker mostly reproduces fee ordering."
        )
    elif ranker_beyond_fee:
        report_lines.append(
            "- rank_score shows **partial independence** from fee_rate and/or non-fee features carry material importance."
        )
    else:
        report_lines.append(
            "- rank_score is **moderately aligned** with fee signals; differentiation is limited under current features."
        )

    if block_tx_overlap >= 95.0:
        report_lines.append(
            "- AI block **converged to miner block** (same transaction set). This is expected when hybrid scoring agrees with fee-first packing under the same capacity constraint — not necessarily a bug."
        )

    if fee_dom_pct > RANKER_FEE_DOMINANCE_WARNING_PCT:
        report_lines.append("")
        report_lines.append("## Proposed additional non-fee signals (>80% fee dominance)")
        for sig in _propose_non_fee_signals(fee_dom_pct):
            report_lines.append(f"- {sig}")

    report_lines.append("")
    report_lines.append("## Conclusion")
    if ranker_beyond_fee and block_tx_overlap < 90.0:
        report_lines.append(
            "The ranker provides **some** information beyond fee ordering, and AI selection **differs** from the miner block."
        )
    elif ranker_beyond_fee and block_tx_overlap >= 90.0:
        report_lines.append(
            "The ranker provides **some** non-fee signal, but **block construction** still converges to miner-like selections under current limits — miner may be near-optimal."
        )
    else:
        report_lines.append(
            "The ranker is **largely fee-aligned**; AI–Miner convergence is expected unless new non-fee features or constraints are introduced."
        )

    return {
        "correlations": {
            "rank_score_vs_fee_rate": corr_rank_fee,
            "rank_score_vs_fee_rank": corr_rank_fee_rank,
            "final_score_vs_fee_rate": corr_final_fee,
            "final_score_vs_miner_order": final_vs_miner,
        },
        "overlap_pct": {
            f"top{top_n}_miner_fee_vs_top{top_n}_ai_final": _overlap_pct(top_miner_fee, top_ai_final),
            f"top{top_n}_miner_fee_vs_top{top_n}_ai_fee": _overlap_pct(top_miner_fee, top_ai_fee),
            "built_block_tx_overlap": block_tx_overlap,
            f"top{top_n}_pool_rank_vs_top{top_n}_pool_fee": _overlap_pct(top_pool_rank, top_pool_fee),
        },
        "feature_importance": importance_df,
        "feature_importance_summary": imp_summary,
        "fee_feature_importance_pct": fee_dom_pct,
        "non_fee_importance_pct": non_fee_pct,
        "ranker_primarily_fee_driven": primarily_fee_driven,
        "ranker_beyond_fee": ranker_beyond_fee,
        "proposed_signals": _propose_non_fee_signals(fee_dom_pct),
        "report_markdown": "\n".join(report_lines),
    }


def compute_ai_differentiation_pct(miner_block: pd.DataFrame, ai_block: pd.DataFrame) -> float:
    """
    AI Differentiation % = 100 × (1 - overlap_tx_count / miner_tx_count)

    Measures how many miner-selected txs were replaced (0% = identical selection).
    """
    miner_ids = block_txid_set(miner_block)
    if not miner_ids:
        return 0.0
    overlap = len(miner_ids & block_txid_set(ai_block))
    return 100.0 * (1.0 - overlap / len(miner_ids))


def compute_ai_gain_pct(utility_miner: float, utility_ai: float) -> float:
    """AI Gain % = (Utility_AI - Utility_Miner) / Utility_Miner × 100"""
    if abs(utility_miner) < 1e-9:
        return 0.0 if abs(utility_ai) < 1e-9 else 100.0
    return ((utility_ai - utility_miner) / utility_miner) * 100.0


def save_diagnostic_report(diag: dict[str, Any], path: str | Path = "AI_RANKER_DIAGNOSTIC_REPORT.md") -> Path:
    """Persist markdown report from run_convergence_diagnostics."""
    out = Path(path)
    out.write_text(diag.get("report_markdown", ""), encoding="utf-8")
    return out


def ai_gain_label(ai_gain_pct: float, tx_overlap_pct: float) -> str:
    if tx_overlap_pct >= 99.0 and abs(ai_gain_pct) < 1.0:
        return "matched"
    if ai_gain_pct > 0.5:
        return "improved"
    if ai_gain_pct < -0.5:
        return "underperformed"
    return "matched"
