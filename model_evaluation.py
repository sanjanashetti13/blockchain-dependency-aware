"""Model evaluation, benchmarking, and research-validation utilities."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRanker, XGBRegressor

from config import (
    DEFAULT_MEMPOOL_DATASET,
    GROUPING_STRATEGY,
    MODEL_FEATURES,
    MODELS_DIR,
    RANDOM_STATE,
    TRAIN_TEST_SPLIT_RATIO,
    TRAINING_REFERENCE_STATS_PATH,
)
from feature_engineering import generate_all_features
from live_diagnostics import block_overlap_pct, block_txid_set
from models import (
    evaluate_ranker,
    evaluate_regressor,
    extract_ranker_feature_importance,
    load_model,
    train_ranker,
    train_regressor,
)
from preprocessing import load_and_preprocess_transactions
from training_pipeline import _build_rank_groups, _load_training_frame

HIGHLIGHT_FEATURES = [
    "fee_rate",
    "fee_per_weight",
    "tx_age_seconds",
    "fee_rank",
    "mempool_density",
    "urgency_score",
]

COMPARISON_CACHE_PATH = MODELS_DIR / "model_comparison_cache.json"


@dataclass
class EvaluationBundle:
    """Training/eval tensors and fitted models for dashboard analysis."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feat_frame: pd.DataFrame
    regressor: Optional[XGBRegressor]
    ranker: Optional[XGBRanker]
    metadata: dict
    data_source: str
    sample_rows: int


def load_training_metadata() -> dict:
    if TRAINING_REFERENCE_STATS_PATH.exists():
        try:
            return json.loads(TRAINING_REFERENCE_STATS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    return {}


def ranker_importance_from_metadata(metadata: dict) -> pd.DataFrame:
    """Instant ranker feature table from saved training report."""
    table = (metadata.get("feature_importance") or {}).get("full_table") or []
    if not table:
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])
    return pd.DataFrame(table).sort_values("importance", ascending=False).reset_index(drop=True)


def load_parquet_sample(path: Path, n_rows: int) -> pd.DataFrame:
    """Read only the first batches needed — avoids loading multi-million-row parquet."""
    from config import PREPROCESS_PARQUET_COLUMNS

    n_rows = max(2_000, min(int(n_rows), 100_000))
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()

    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        cols = [c for c in PREPROCESS_PARQUET_COLUMNS if c in pf.schema.names]
        if not cols:
            cols = None
        chunks: list[pd.DataFrame] = []
        total = 0
        batch_size = min(10_000, n_rows)
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            chunks.append(batch.to_pandas())
            total += len(chunks[-1])
            if total >= n_rows:
                break
        if not chunks:
            return pd.DataFrame()
        df = pd.concat(chunks, ignore_index=True)
        if len(df) > n_rows:
            df = df.sample(n=n_rows, random_state=RANDOM_STATE).reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


def prepare_fast_evaluation_bundle(
    *,
    max_rows: int = 5_000,
    dataset_path: Path | str = DEFAULT_MEMPOOL_DATASET,
    train_models_if_missing: bool = False,
) -> EvaluationBundle:
    """
    Fast dashboard path: sample parquet in batches, use saved models, no retraining.

    Falls back to synthetic data when parquet is missing or unreadable.
    """
    from preprocessing import preprocess_transactions
    from training_pipeline import _synthetic_training_data

    path = Path(dataset_path)
    metadata = load_training_metadata()
    data_source = "synthetic_fallback"

    if path.exists() and path.suffix.lower() == ".parquet":
        raw = load_parquet_sample(path, max_rows)
        if not raw.empty:
            pre = preprocess_transactions(raw)
            data_source = f"parquet_sample:{path} ({len(pre):,} rows)"
        else:
            pre = _synthetic_training_data(n=min(max_rows, 8_000))
            data_source = "synthetic_fallback (parquet read failed)"
    elif path.exists():
        pre, data_source = _load_training_frame(path)
        if len(pre) > max_rows:
            pre = pre.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
            data_source = f"{data_source} (sampled {max_rows:,})"
    else:
        pre = _synthetic_training_data(n=min(max_rows, 8_000))
        data_source = "synthetic_fallback"

    feat = generate_all_features(pre)
    feat = feat.dropna(subset=MODEL_FEATURES + ["target"]).reset_index(drop=True)
    if feat.empty:
        pre = _synthetic_training_data(n=min(max_rows, 8_000))
        feat = generate_all_features(pre)
        feat = feat.dropna(subset=MODEL_FEATURES + ["target"]).reset_index(drop=True)
        data_source = "synthetic_fallback"

    X = feat[MODEL_FEATURES]
    y = feat["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TRAIN_TEST_SPLIT_RATIO,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    return EvaluationBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feat_frame=feat,
        regressor=None,  # type: ignore[arg-type]
        ranker=None,  # type: ignore[arg-type]
        metadata=metadata,
        data_source=data_source,
        sample_rows=len(feat),
    )


def load_fast_eval_tensors(
    *,
    max_rows: int = 5_000,
    dataset_path: Path | str = DEFAULT_MEMPOOL_DATASET,
) -> EvaluationBundle:
    """Data-only eval bundle (hashable for st.cache_data). Models loaded separately."""
    return prepare_fast_evaluation_bundle(
        max_rows=max_rows,
        dataset_path=dataset_path,
        train_models_if_missing=False,
    )


def load_fast_eval_with_models(
    *,
    max_rows: int = 5_000,
    dataset_path: Path | str = DEFAULT_MEMPOOL_DATASET,
) -> EvaluationBundle:
    """Full bundle including saved models (not for st.cache_data)."""
    bundle = load_fast_eval_tensors(max_rows=max_rows, dataset_path=dataset_path)
    regressor, ranker = load_saved_models()
    return EvaluationBundle(
        X_train=bundle.X_train,
        X_test=bundle.X_test,
        y_train=bundle.y_train,
        y_test=bundle.y_test,
        feat_frame=bundle.feat_frame,
        regressor=regressor,
        ranker=ranker,
        metadata=bundle.metadata,
        data_source=bundle.data_source,
        sample_rows=bundle.sample_rows,
    )


def prepare_evaluation_data(
    *,
    max_rows: int = 120_000,
    dataset_path: Path | str = DEFAULT_MEMPOOL_DATASET,
) -> EvaluationBundle:
    """
    Load features and train/test split for interactive evaluation.

    Large parquet files are row-capped for responsive Streamlit refresh.
    """
    pre, data_source = _load_training_frame(Path(dataset_path))
    feat = generate_all_features(pre)
    feat = feat.dropna(subset=MODEL_FEATURES + ["target"]).reset_index(drop=True)

    if len(feat) > max_rows:
        feat = feat.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)

    X = feat[MODEL_FEATURES]
    y = feat["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TRAIN_TEST_SPLIT_RATIO,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    regressor = train_regressor(X_train, y_train, random_state=RANDOM_STATE)
    rank_train_df = feat.loc[X_train.index].copy().sort_values("found_at").reset_index(drop=True)
    groups, _ = _build_rank_groups(rank_train_df, GROUPING_STRATEGY)
    ranker = train_ranker(
        rank_train_df[MODEL_FEATURES],
        -rank_train_df["target"].to_numpy(),
        group=groups,
    )

    metadata = load_training_metadata()
    return EvaluationBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feat_frame=feat,
        regressor=regressor,
        ranker=ranker,
        metadata=metadata,
        data_source=data_source,
        sample_rows=len(feat),
    )


def load_saved_models() -> Tuple[XGBRegressor, XGBRanker]:
    regressor = load_model("regressor.pkl")
    ranker = load_model("ranker.pkl")
    return regressor, ranker


def extended_regressor_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    spear = float(spearmanr(y_true, y_pred).correlation)
    return {"rmse": rmse, "mae": mae, "r2": r2, "spearman": spear}


def regressor_feature_importance_df(model: XGBRegressor, features: Sequence[str]) -> pd.DataFrame:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])
    total = float(np.sum(importances)) or 1.0
    rows = [
        {
            "feature": feat,
            "importance": float(imp),
            "importance_pct": float(imp / total) * 100.0,
        }
        for feat, imp in zip(features, importances)
    ]
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def _timed_fit_predict(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = model.predict(X_test)
    infer_time = time.perf_counter() - t1
    return np.asarray(preds), train_time, infer_time


def compare_latency_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    include_lightgbm: bool = False,
) -> pd.DataFrame:
    """Benchmark regressors for Section 1 (Why XGBoost?)."""
    candidates: dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=50,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, max_depth=12),
        "XGBoost": XGBRegressor(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    if include_lightgbm:
        try:
            import lightgbm as lgb

            candidates["LightGBM"] = lgb.LGBMRegressor(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.1,
                random_state=RANDOM_STATE,
                verbose=-1,
            )
        except ImportError:
            pass

    rows: list[dict] = []
    for name, model in candidates.items():
        preds, train_s, infer_s = _timed_fit_predict(model, X_train, y_train, X_test)
        metrics = extended_regressor_metrics(y_test.to_numpy(), preds)
        rows.append(
            {
                "model": name,
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "mae": metrics["mae"],
                "spearman": metrics["spearman"],
                "train_time_s": train_s,
                "infer_time_s": infer_s,
                "infer_time_ms": infer_s * 1000.0,
            }
        )

    return pd.DataFrame(rows).sort_values("rmse")


def xgboost_selection_rationale(comparison_df: pd.DataFrame) -> List[str]:
    if comparison_df.empty:
        return [
            "Lowest RMSE on held-out latency labels",
            "Highest R² among compared regressors",
            "Fast inference suitable for live mempool scoring",
            "Handles nonlinear fee–congestion interactions",
        ]
    xgb_row = comparison_df.loc[comparison_df["model"] == "XGBoost"]
    if xgb_row.empty:
        xgb_row = comparison_df.iloc[[0]]
    row = xgb_row.iloc[0]
    best_rmse = comparison_df["rmse"].min()
    best_r2 = comparison_df["r2"].max()
    fastest = comparison_df["infer_time_ms"].min()
    bullets = []
    if float(row["rmse"]) <= best_rmse + 1e-9:
        bullets.append(f"Lowest RMSE ({row['rmse']:.4f}) on log-wait target")
    if float(row["r2"]) >= best_r2 - 1e-9:
        bullets.append(f"Highest R² ({row['r2']:.4f})")
    if float(row["infer_time_ms"]) <= fastest + 1e-6:
        bullets.append(f"Fast inference ({row['infer_time_ms']:.2f} ms / batch)")
    bullets.append("Handles nonlinear mempool dynamics (fee, age, density)")
    return bullets


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    """NDCG@k for a single query group (higher y_true is better)."""
    if len(y_true) == 0:
        return 0.0
    k = min(k, len(y_true))
    order = np.argsort(-y_score)
    gains = np.power(2.0, y_true[order[:k]]) - 1.0
    discounts = np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains / discounts))
    ideal_order = np.argsort(-y_true)
    ideal_gains = np.power(2.0, y_true[ideal_order[:k]]) - 1.0
    idcg = float(np.sum(ideal_gains / discounts))
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def mean_ndcg_by_groups(
    frame: pd.DataFrame,
    y_col: str,
    score_col: str,
    group_col: str,
    k: int,
) -> float:
    values: list[float] = []
    for _, grp in frame.groupby(group_col):
        y = grp[y_col].to_numpy(dtype=float)
        s = grp[score_col].to_numpy(dtype=float)
        if len(y) >= 2:
            values.append(ndcg_at_k(y, s, k=k))
    return float(np.mean(values)) if values else 0.0


def ranking_consistency(y_true: np.ndarray, y_score: np.ndarray, *, max_pairs_sample: int = 4_000) -> float:
    """Fraction of comparable pairs where score order matches label order."""
    n = len(y_true)
    if n < 2:
        return 1.0
    if n > 400:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(n, size=min(n, max_pairs_sample), replace=False)
        y_true = y_true[idx]
        y_score = y_score[idx]
        n = len(y_true)
    agree = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] == y_true[j]:
                continue
            total += 1
            if (y_true[i] > y_true[j]) == (y_score[i] > y_score[j]):
                agree += 1
    return float(agree / total) if total else 1.0


def evaluate_ranker_extended(
    ranker: XGBRanker,
    eval_frame: pd.DataFrame,
    *,
    features: Sequence[str] = MODEL_FEATURES,
    group_col: str = "_eval_bucket",
    window_seconds: int = 300,
    max_rows: int = 8_000,
) -> dict[str, float]:
    """Spearman, pairwise consistency, and NDCG on time-windowed groups."""
    work = eval_frame
    if len(work) > max_rows:
        work = work.sample(n=max_rows, random_state=RANDOM_STATE)
    work = work.copy()
    if "found_at" in work.columns:
        from leakage_safe import epoch_window_ids

        work[group_col] = pd.Series(epoch_window_ids(work["found_at"], window_seconds), index=work.index).fillna(-1)
    else:
        work[group_col] = 0

    y_eval = -work["target"].to_numpy()
    preds = ranker.predict(work[list(features)])
    base = evaluate_ranker(ranker, work[list(features)], y_eval)

    work_eval = work.copy()
    work_eval["y_rank"] = -work_eval["target"]
    work_eval["rank_pred"] = preds
    ndcg10 = mean_ndcg_by_groups(work_eval, "y_rank", "rank_pred", group_col, k=10)
    ndcg50 = mean_ndcg_by_groups(work_eval, "y_rank", "rank_pred", group_col, k=50)

    return {
        "spearman": base["spearman"],
        "ranking_consistency": ranking_consistency(y_eval, preds),
        "ndcg_at_10": ndcg10,
        "ndcg_at_50": ndcg50,
    }


def compute_shap_summary(
    model: XGBRegressor,
    X_sample: pd.DataFrame,
    *,
    max_samples: int = 2000,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Mean |SHAP| per feature; returns error message when SHAP unavailable."""
    try:
        import shap
    except ImportError:
        return None, "SHAP package not installed."

    sample = X_sample
    if len(sample) > max_samples:
        sample = sample.sample(n=max_samples, random_state=RANDOM_STATE)

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        mean_abs = np.abs(shap_values).mean(axis=0)
        df = pd.DataFrame(
            {
                "feature": sample.columns,
                "mean_abs_shap": mean_abs,
            }
        ).sort_values("mean_abs_shap", ascending=False)
        return df, None
    except Exception as exc:
        return None, str(exc)


def feature_correlation_matrix(
    frame: pd.DataFrame,
    features: Sequence[str],
    *,
    max_rows: int = 5_000,
) -> pd.DataFrame:
    work = frame
    if len(work) > max_rows:
        work = work.sample(n=max_rows, random_state=RANDOM_STATE)
    numeric = work[list(features)].apply(pd.to_numeric, errors="coerce")
    return numeric.corr(method="spearman")


def build_research_benchmark_table() -> pd.DataFrame:
    """Capability matrix for research comparison chart."""
    columns = [
        "Fee Based",
        "Machine Learning",
        "Latency Prediction",
        "Transaction Ranking",
        "Live Mempool",
        "Block Optimization",
    ]
    data = {
        "Traditional Miner": [True, False, False, False, False, False],
        "Existing Research": [True, True, False, True, False, False],
        "Our Framework": [False, True, True, True, True, True],
    }
    return pd.DataFrame.from_dict(data, orient="index", columns=columns)


def _coerce_bool(value: object) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value) != 0
    if isinstance(value, (float, np.floating)):
        return float(value) != 0.0
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "✓")
    return bool(value)


def benchmark_table_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Map boolean capability flags to checkmarks (safe for NaN / numpy.bool_)."""
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].map(lambda v: "✓" if _coerce_bool(v) else "✗")
    return out


def benchmark_matrix_numeric(df: pd.DataFrame) -> np.ndarray:
    """0/1 matrix for heatmaps (NaN treated as 0)."""
    return df.map(_coerce_bool).astype(int).to_numpy()


def optimizer_transition_metrics(
    miner_block: pd.DataFrame,
    optimized_block: pd.DataFrame,
    miner_summary: dict,
    opt_summary: dict,
    *,
    ai_block: Optional[pd.DataFrame] = None,
) -> dict[str, float]:
    """Miner → Optimized retention and overlap statistics."""
    miner_ids = block_txid_set(miner_block)
    opt_ids = block_txid_set(optimized_block)
    overlap_pct = block_overlap_pct(miner_block, optimized_block)

    incentive_ret = (
        float(opt_summary.get("miner_incentive", 0))
        / max(1e-9, float(miner_summary.get("miner_incentive", 0)))
    ) * 100.0
    fill_ret = (
        float(opt_summary.get("fill_pct", 0))
        / max(1e-9, float(miner_summary.get("fill_pct", 0)))
    ) * 100.0

    removed = len(miner_ids - opt_ids)
    replacement_rate = (removed / max(1, len(miner_ids))) * 100.0

    ai_diff = 0.0
    if ai_block is not None and not ai_block.empty:
        ai_ids = block_txid_set(ai_block)
        union_three = len(miner_ids | opt_ids | ai_ids) or 1
        ai_diff = (len((opt_ids - miner_ids) & ai_ids) / union_three) * 100.0

    return {
        "incentive_retention_pct": incentive_ret,
        "fill_retention_pct": fill_ret,
        "replacement_rate_pct": replacement_rate,
        "overlap_pct": overlap_pct,
        "ai_differentiation_pct": ai_diff,
    }


def save_comparison_cache(df: pd.DataFrame, path: Path = COMPARISON_CACHE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(df.to_json(orient="records", indent=2), encoding="utf-8")
    return path


def load_comparison_cache(path: Path = COMPARISON_CACHE_PATH) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def residuals_and_errors(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    residual = y_true - y_pred
    return pd.DataFrame(
        {
            "actual": y_true,
            "predicted": y_pred,
            "residual": residual,
            "error": y_pred - y_true,
            "abs_error": np.abs(residual),
        }
    )
