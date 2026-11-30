"""Global hybrid score calibration and stable normalization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from config import (
    DEBUG_HYBRID_SCORING,
    HYBRID_DENSITY_WEIGHT,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_BONUS_WEIGHT,
    HYBRID_LATENCY_CLIP_PERCENTILE,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
    HYBRID_SCORE_COL,
    HYBRID_UTILIZATION_WEIGHT,
    MODELS_DIR,
    TX_DENSITY_SCORE_COL,
)


CALIBRATOR_FILENAME = "hybrid_calibrator.pkl"
CALIBRATION_COLUMNS = ("fee_rate", "fee_per_weight", "rank_score", "predicted_waittime")
PREDICTED_WAITTIME_COL = "predicted_waittime"


def _sanitize_series(series: pd.Series) -> pd.Series:
    """Replace non-finite values with NaN before normalization."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    values = values.replace([np.inf, -np.inf], np.nan)
    return values


def _safe_minmax_normalize_local(series: pd.Series) -> pd.Series:
    """Batch-local min-max normalize to [0, 1] (fallback when no calibrator)."""
    values = _sanitize_series(series)
    min_val = values.min()
    max_val = values.max()

    if pd.isna(min_val) or pd.isna(max_val) or max_val == min_val:
        return pd.Series(0.5, index=series.index, dtype=float)

    normalized = (values - min_val) / (max_val - min_val)
    return normalized.fillna(0.5).clip(0.0, 1.0)


def _stats_from_series(series: pd.Series) -> Dict[str, float]:
    """Compute global min/max from a sanitized numeric series."""
    values = _sanitize_series(series).dropna()
    if values.empty:
        return {"min": 0.0, "max": 1.0}
    min_val = float(values.min())
    max_val = float(values.max())
    if not np.isfinite(min_val) or not np.isfinite(max_val) or max_val == min_val:
        return {"min": min_val if np.isfinite(min_val) else 0.0, "max": max_val + 1.0 if np.isfinite(max_val) else 1.0}
    return {"min": min_val, "max": max_val}


class HybridScoreCalibrator:
    """
    Global min/max calibration for hybrid scoring features.

    Fitted on the historical training sample so AI block, optimizer refill,
    and live inference share consistent score scales.
    """

    def __init__(self, stats: Optional[Dict[str, Dict[str, float]]] = None) -> None:
        self.stats: Dict[str, Dict[str, float]] = stats or {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.stats)

    def normalize(self, series: pd.Series, column: str) -> pd.Series:
        """Global calibration when available; otherwise batch-local fallback."""
        if column in self.stats:
            return self._normalize_global(series, self.stats[column])
        return _safe_minmax_normalize_local(series)

    @staticmethod
    def _normalize_global(series: pd.Series, bounds: Dict[str, float]) -> pd.Series:
        values = _sanitize_series(series)
        min_val = bounds["min"]
        max_val = bounds["max"]

        if not np.isfinite(min_val) or not np.isfinite(max_val) or max_val == min_val:
            return pd.Series(0.5, index=series.index, dtype=float)

        normalized = (values - min_val) / (max_val - min_val)
        return normalized.fillna(0.5).clip(0.0, 1.0)

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        ranker: Optional[object] = None,
        regressor: Optional[object] = None,
        features: Optional[Sequence[str]] = None,
        max_rows: int = 50_000,
    ) -> "HybridScoreCalibrator":
        """Fit global bounds from the training/historical mempool sample."""
        from models import predict_latency, predict_rank

        work = df.copy()
        if len(work) > max_rows:
            work = work.sample(n=max_rows, random_state=42)

        if "fee_per_weight" not in work.columns:
            weight = pd.to_numeric(work.get("weight"), errors="coerce")
            fee_rate = pd.to_numeric(work.get("fee_rate"), errors="coerce")
            work["fee_per_weight"] = np.where(weight > 0, fee_rate / weight, np.nan)

        if "size" in work.columns and "fee_rate" in work.columns:
            size = pd.to_numeric(work["size"], errors="coerce").replace(0, np.nan)
            fee_rate = pd.to_numeric(work["fee_rate"], errors="coerce")
            work[TX_DENSITY_SCORE_COL] = np.where(size > 0, fee_rate / size, np.nan)

        stats: Dict[str, Dict[str, float]] = {}
        stats["fee_rate"] = _stats_from_series(work["fee_rate"])
        stats["fee_per_weight"] = _stats_from_series(work["fee_per_weight"])

        if ranker is not None and features is not None:
            work["rank_score"] = predict_rank(ranker=ranker, df=work, features=features)
        if "rank_score" in work.columns:
            stats["rank_score"] = _stats_from_series(work["rank_score"])

        if regressor is not None and features is not None:
            work[PREDICTED_WAITTIME_COL] = np.expm1(
                predict_latency(regressor, work, features)
            )
        elif PREDICTED_WAITTIME_COL in work.columns:
            pass
        elif "waittime" in work.columns:
            work[PREDICTED_WAITTIME_COL] = work["waittime"]

        if PREDICTED_WAITTIME_COL in work.columns:
            stats[PREDICTED_WAITTIME_COL] = _stats_from_series(work[PREDICTED_WAITTIME_COL])

        if TX_DENSITY_SCORE_COL in work.columns:
            stats[TX_DENSITY_SCORE_COL] = _stats_from_series(work[TX_DENSITY_SCORE_COL])

        return cls(stats=stats)

    def save(self, path: Optional[Path] = None) -> Path:
        output = Path(path) if path else MODELS_DIR / CALIBRATOR_FILENAME
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.stats, output)
        return output

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "HybridScoreCalibrator":
        source = Path(path) if path else MODELS_DIR / CALIBRATOR_FILENAME
        if not source.exists():
            raise FileNotFoundError(f"Hybrid calibrator not found: {source}")
        stats = joblib.load(source)
        return cls(stats=stats)

    @classmethod
    def load_or_none(cls, path: Optional[Path] = None) -> Optional["HybridScoreCalibrator"]:
        try:
            return cls.load(path)
        except FileNotFoundError:
            return None


def _ensure_predicted_waittime(df: pd.DataFrame) -> pd.DataFrame:
    """Populate predicted_waittime column when possible."""
    out = df
    if PREDICTED_WAITTIME_COL in out.columns:
        return out
    if "waittime" in out.columns:
        out = out.copy()
        out[PREDICTED_WAITTIME_COL] = pd.to_numeric(out["waittime"], errors="coerce")
        return out
    if "score" in out.columns:
        out = out.copy()
        out[PREDICTED_WAITTIME_COL] = np.expm1(
            pd.to_numeric(out["score"], errors="coerce")
        )
        return out
    return out


def compute_tx_density_signal(
    df: pd.DataFrame,
    fee_col: str = "fee_rate",
    size_col: str = "size",
) -> pd.Series:
    """Byte-efficiency signal: fee_rate per byte (higher = better packing economics)."""
    size = pd.to_numeric(df.get(size_col), errors="coerce").replace(0, np.nan).fillna(1.0)
    fee_rate = pd.to_numeric(df.get(fee_col), errors="coerce").fillna(0.0)
    return fee_rate / size


def compute_utilization_signal(
    df: pd.DataFrame,
    size_col: str = "size",
) -> pd.Series:
    """Prefer compact transactions (higher throughput per block byte)."""
    size = pd.to_numeric(df.get(size_col), errors="coerce").replace(0, np.nan).fillna(1.0)
    inv_size = 1.0 / size
    return inv_size


def compute_hybrid_score(
    df: pd.DataFrame,
    rank_col: str = "rank_score",
    fee_col: str = "fee_rate",
    fee_weight_col: str = "fee_per_weight",
    rank_weight: float = HYBRID_RANK_WEIGHT,
    fee_weight: float = HYBRID_FEE_WEIGHT,
    efficiency_weight: float = HYBRID_EFFICIENCY_WEIGHT,
    density_weight: float = HYBRID_DENSITY_WEIGHT,
    utilization_weight: float = HYBRID_UTILIZATION_WEIGHT,
    latency_weight: float = HYBRID_LATENCY_WEIGHT,
    latency_bonus_weight: float = HYBRID_LATENCY_BONUS_WEIGHT,
    output_col: str = HYBRID_SCORE_COL,
    calibrator: Optional[HybridScoreCalibrator] = None,
    economic_mode: bool = True,
    pool_local_blend: float = 0.55,
) -> pd.DataFrame:
    """
    Economics-first hybrid score. Latency is a capped bonus, not a dominant penalty.

    Positive core (renormalized to 1.0):
      fee_rate, fee_per_weight, tx_density, rank_score, utilization (1/size)

    Economic mode (default), with ``latency_bonus_weight`` defaulting to
    ``HYBRID_LATENCY_BONUS_WEIGHT`` (0.10):
      final = (1 - latency_bonus_weight) * positive_core + latency_bonus_weight * (1 - norm_latency)

    When predicted wait is missing, latency is the constant 0.5, so the bonus
    term is the same additive constant on every transaction. Inside a sum of
    scores that constant still changes package rates, because a larger package
    collects the constant more times.

    Legacy mode (economic_mode=False):
      final = positive_core - latency_weight * norm_latency
    """
    if rank_col not in df.columns:
        raise ValueError(f"Missing required rank column: {rank_col}")
    if fee_col not in df.columns:
        raise ValueError(f"Missing required fee column: {fee_col}")

    out = df.copy()
    out = _ensure_predicted_waittime(out)

    density_weight = max(0.0, float(density_weight))
    utilization_weight = max(0.0, float(utilization_weight))
    positive_total = (
        rank_weight + fee_weight + efficiency_weight + density_weight + utilization_weight
    )
    if positive_total <= 0:
        rank_weight, fee_weight, efficiency_weight, density_weight, utilization_weight = (
            HYBRID_RANK_WEIGHT,
            HYBRID_FEE_WEIGHT,
            HYBRID_EFFICIENCY_WEIGHT,
            HYBRID_DENSITY_WEIGHT,
            HYBRID_UTILIZATION_WEIGHT,
        )
        positive_total = (
            rank_weight + fee_weight + efficiency_weight + density_weight + utilization_weight
        )

    rank_weight /= positive_total
    fee_weight /= positive_total
    efficiency_weight /= positive_total
    density_weight /= positive_total
    utilization_weight /= positive_total
    latency_weight = max(0.0, float(latency_weight))
    latency_bonus_weight = max(0.0, float(latency_bonus_weight))

    if fee_weight_col not in out.columns:
        weight = pd.to_numeric(out.get("weight"), errors="coerce")
        fee_rate = pd.to_numeric(out[fee_col], errors="coerce")
        out[fee_weight_col] = np.where(weight > 0, fee_rate / weight, np.nan)

    out[TX_DENSITY_SCORE_COL] = compute_tx_density_signal(out, fee_col=fee_col)
    out["utilization_signal"] = compute_utilization_signal(out)
    if calibrator is not None and calibrator.is_fitted:
        norm_rank = calibrator.normalize(out[rank_col], "rank_score")
        norm_fee = calibrator.normalize(out[fee_col], "fee_rate")
        norm_eff = calibrator.normalize(out[fee_weight_col], "fee_per_weight")
        norm_density = calibrator.normalize(out[TX_DENSITY_SCORE_COL], TX_DENSITY_SCORE_COL)
        if pool_local_blend > 0:
            blend = float(np.clip(pool_local_blend, 0.0, 1.0))
            norm_rank = blend * _safe_minmax_normalize_local(out[rank_col]) + (1 - blend) * norm_rank
            norm_fee = blend * _safe_minmax_normalize_local(out[fee_col]) + (1 - blend) * norm_fee
            norm_eff = blend * _safe_minmax_normalize_local(out[fee_weight_col]) + (1 - blend) * norm_eff
            norm_density = blend * _safe_minmax_normalize_local(out[TX_DENSITY_SCORE_COL]) + (1 - blend) * norm_density
        norm_util = _safe_minmax_normalize_local(out["utilization_signal"])
    else:
        norm_rank = _safe_minmax_normalize_local(out[rank_col])
        norm_fee = _safe_minmax_normalize_local(out[fee_col])
        norm_eff = _safe_minmax_normalize_local(out[fee_weight_col])
        norm_density = _safe_minmax_normalize_local(out[TX_DENSITY_SCORE_COL])
        norm_util = _safe_minmax_normalize_local(out["utilization_signal"])

    positive_core = (
        rank_weight * norm_rank
        + fee_weight * norm_fee
        + efficiency_weight * norm_eff
        + density_weight * norm_density
        + utilization_weight * norm_util
    )

    norm_latency = pd.Series(0.5, index=out.index, dtype=float)
    if PREDICTED_WAITTIME_COL in out.columns:
        lat_values = _sanitize_series(out[PREDICTED_WAITTIME_COL])
        clip_hi = lat_values.quantile(HYBRID_LATENCY_CLIP_PERCENTILE)
        if pd.notna(clip_hi) and np.isfinite(clip_hi):
            lat_values = lat_values.clip(lower=0.0, upper=float(clip_hi))
        if calibrator is not None and calibrator.is_fitted:
            norm_latency = calibrator.normalize(lat_values, PREDICTED_WAITTIME_COL)
        else:
            norm_latency = _safe_minmax_normalize_local(lat_values)
        norm_latency = norm_latency.clip(0.0, 1.0)

    if economic_mode:
        lat_bonus = 1.0 - norm_latency
        final = (1.0 - latency_bonus_weight) * positive_core + latency_bonus_weight * lat_bonus
    elif latency_weight > 0 and PREDICTED_WAITTIME_COL in out.columns:
        final = positive_core - latency_weight * norm_latency
    else:
        final = positive_core

    out[output_col] = (
        pd.to_numeric(final, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.5)
        .clip(0.0, 1.0)
    )
    if DEBUG_HYBRID_SCORING:
        out["normalized_rank"] = pd.to_numeric(norm_rank, errors="coerce").clip(0.0, 1.0)
        out["normalized_fee"] = pd.to_numeric(norm_fee, errors="coerce").clip(0.0, 1.0)
        out["normalized_efficiency"] = pd.to_numeric(norm_eff, errors="coerce").clip(0.0, 1.0)
        out["normalized_density"] = pd.to_numeric(norm_density, errors="coerce").clip(0.0, 1.0)
        out["normalized_utilization"] = pd.to_numeric(norm_util, errors="coerce").clip(0.0, 1.0)
        out["normalized_latency"] = pd.to_numeric(norm_latency, errors="coerce").clip(0.0, 1.0)
    return out
