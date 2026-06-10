"""Economic KPIs, utility scoring, and AI block acceptance validation."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from config import (
    AI_MIN_FILL_RETENTION,
    AI_MIN_INCENTIVE_RETENTION,
    OPTIMIZER_MIN_ECONOMIC_EFFICIENCY_RETENTION,
    OPTIMIZER_MIN_INCENTIVE_RETENTION_RATIO,
    OPTIMIZER_SUBSTANTIAL_LATENCY_GAIN_PCT,
)

_ECONOMIC_EFFICIENCY_FIELDS = (
    "miner_incentive",
    "fill_pct",
    "fee_density",
    "avg_latency",
)

_UTILITY_FIELDS = (
    "miner_incentive",
    "fill_pct",
    "quality_score_pct",
    "efficiency_score_pct",
    "avg_latency",
)


def build_metric_reference(summaries: list[dict], fields: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    ref: dict[str, tuple[float, float]] = {}
    for field in fields:
        values = [float(s.get(field, 0.0) or 0.0) for s in summaries if s]
        if not values:
            ref[field] = (0.0, 1.0)
            continue
        ref[field] = (min(values), max(values))
    return ref


def _norm_component(value: float, bounds: tuple[float, float], *, higher_is_better: bool) -> float:
    vmin, vmax = bounds
    if vmax <= vmin:
        return 1.0
    scaled = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    return scaled if higher_is_better else 1.0 - scaled


def economic_efficiency_score_pct(summary: dict, ref: dict[str, tuple[float, float]]) -> float:
    """
    Economic Efficiency (0–100): rewards miner revenue, fill, fee density, lower latency.

    Formula:
      0.35 × norm(miner_incentive)
    + 0.30 × norm(fill_pct)
    + 0.25 × norm(fee_density)
    + 0.10 × (1 − norm(avg_latency))
    """
    norm_incentive = _norm_component(
        float(summary.get("miner_incentive", 0.0) or 0.0),
        ref["miner_incentive"],
        higher_is_better=True,
    )
    norm_fill = _norm_component(
        float(summary.get("fill_pct", 0.0) or 0.0),
        ref["fill_pct"],
        higher_is_better=True,
    )
    norm_fee_density = _norm_component(
        float(summary.get("fee_density", 0.0) or 0.0),
        ref["fee_density"],
        higher_is_better=True,
    )
    latency_quality = _norm_component(
        float(summary.get("avg_latency", 0.0) or 0.0),
        ref["avg_latency"],
        higher_is_better=False,
    )
    score = (
        0.35 * norm_incentive
        + 0.30 * norm_fill
        + 0.25 * norm_fee_density
        + 0.10 * latency_quality
    )
    return float(np.clip(score * 100.0, 0.0, 100.0))


def utility_score_pct(summary: dict, ref: dict[str, tuple[float, float]]) -> float:
    """
    Utility Score (0–100): holistic miner-quality comparison metric.

    Formula:
      0.30 × norm(miner_incentive)
    + 0.20 × norm(fill_pct)
    + 0.20 × norm(quality_score_pct)
    + 0.20 × norm(efficiency_score_pct)
    + 0.10 × (1 − norm(avg_latency))
    """
    norm_incentive = _norm_component(
        float(summary.get("miner_incentive", 0.0) or 0.0),
        ref["miner_incentive"],
        higher_is_better=True,
    )
    norm_fill = _norm_component(
        float(summary.get("fill_pct", 0.0) or 0.0),
        ref["fill_pct"],
        higher_is_better=True,
    )
    norm_quality = float(summary.get("quality_score_pct", 0.0) or 0.0) / 100.0
    norm_efficiency = float(summary.get("efficiency_score_pct", 0.0) or 0.0) / 100.0
    latency_quality = _norm_component(
        float(summary.get("avg_latency", 0.0) or 0.0),
        ref["avg_latency"],
        higher_is_better=False,
    )
    score = (
        0.30 * norm_incentive
        + 0.20 * norm_fill
        + 0.20 * np.clip(norm_quality, 0.0, 1.0)
        + 0.20 * np.clip(norm_efficiency, 0.0, 1.0)
        + 0.10 * latency_quality
    )
    return float(np.clip(score * 100.0, 0.0, 100.0))


def build_economic_efficiency_reference(summaries: list[dict]) -> dict[str, tuple[float, float]]:
    return build_metric_reference(summaries, _ECONOMIC_EFFICIENCY_FIELDS)


def build_utility_reference(summaries: list[dict]) -> dict[str, tuple[float, float]]:
    return build_metric_reference(summaries, _UTILITY_FIELDS)


def ai_block_accepted(miner_summary: dict, ai_summary: dict) -> tuple[bool, list[str]]:
    """
    AI block valid when:
      incentive retention >= 95%
      fill retention >= 98%
      AND (quality > miner OR efficiency > miner)
    """
    reasons: list[str] = []
    inc_ret = float(ai_summary.get("miner_incentive", 0)) / max(
        1e-9, float(miner_summary.get("miner_incentive", 0))
    )
    fill_ret = float(ai_summary.get("fill_pct", 0)) / max(1e-9, float(miner_summary.get("fill_pct", 0)))

    if inc_ret < AI_MIN_INCENTIVE_RETENTION:
        reasons.append(f"Incentive retention {inc_ret*100:.1f}% < {AI_MIN_INCENTIVE_RETENTION*100:.0f}%")
    if fill_ret < AI_MIN_FILL_RETENTION:
        reasons.append(f"Fill retention {fill_ret*100:.1f}% < {AI_MIN_FILL_RETENTION*100:.0f}%")

    quality_ok = float(ai_summary.get("quality_score_pct", 0)) > float(
        miner_summary.get("quality_score_pct", 0)
    )
    eff_ok = float(ai_summary.get("efficiency_score_pct", 0)) > float(
        miner_summary.get("efficiency_score_pct", 0)
    )
    if not (quality_ok or eff_ok):
        reasons.append("Neither quality nor efficiency exceeds miner baseline")

    accepted = not reasons
    return accepted, reasons


def optimizer_block_accepted(
    miner_summary: dict,
    opt_summary: dict,
    *,
    latency_gain_pct: float,
) -> tuple[bool, list[str]]:
    """Stricter optimized-block guardrails vs miner baseline."""
    reasons: list[str] = []
    inc_ret = float(opt_summary.get("miner_incentive", 0)) / max(
        1e-9, float(miner_summary.get("miner_incentive", 0))
    )
    fill_ret = float(opt_summary.get("fill_pct", 0)) / max(1e-9, float(miner_summary.get("fill_pct", 0)))
    quality_delta = float(opt_summary.get("quality_score_pct", 0)) - float(
        miner_summary.get("quality_score_pct", 0)
    )
    eff_delta = float(opt_summary.get("efficiency_score_pct", 0)) - float(
        miner_summary.get("efficiency_score_pct", 0)
    )
    econ_delta = float(opt_summary.get("economic_efficiency_pct", 0)) - float(
        miner_summary.get("economic_efficiency_pct", 0)
    )

    if inc_ret < OPTIMIZER_MIN_INCENTIVE_RETENTION_RATIO:
        reasons.append("Incentive below 98% of miner")
    if fill_ret < AI_MIN_FILL_RETENTION:
        reasons.append("Fill below 98% of miner")
    if quality_delta < 0 and eff_delta < 0 and econ_delta < 0:
        if latency_gain_pct < OPTIMIZER_SUBSTANTIAL_LATENCY_GAIN_PCT:
            reasons.append("Quality/efficiency/economic down without substantial latency gain")

    if inc_ret < OPTIMIZER_MIN_ECONOMIC_EFFICIENCY_RETENTION:
        reasons.append("Economic efficiency below miner")

    return len(reasons) == 0, reasons


def pct_change(new_val: float, old_val: float) -> float:
    if abs(old_val) < 1e-9:
        return 0.0
    return ((new_val - old_val) / abs(old_val)) * 100.0
