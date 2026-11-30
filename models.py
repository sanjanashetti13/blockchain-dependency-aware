"""Model training, inference, evaluation, and persistence utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRanker, XGBRegressor

from config import FEE_DERIVED_FEATURES, MODELS_DIR, RANDOM_STATE


PathLike = Union[str, Path]


def _as_feature_frame(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Select and validate feature columns for model I/O."""
    missing = [feature for feature in features if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return df.loc[:, list(features)]


def train_regressor(
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    n_estimators: int = 150,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> XGBRegressor:
    """Train XGBRegressor with notebook-aligned defaults."""
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_ranker(
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    group: Optional[Sequence[int]] = None,
    objective: str = "rank:pairwise",
    n_estimators: int = 100,
    max_depth: int = 6,
    learning_rate: float = 0.1,
) -> XGBRanker:
    """
    Train XGBRanker with notebook-aligned defaults.

    If no group is provided, uses one single group (current notebook behavior).
    """
    if group is None:
        group = [len(X_train)]

    ranker = XGBRanker(
        objective=objective,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
    )
    ranker.fit(X_train, y_train, group=list(group))
    return ranker


def predict_latency(
    model: XGBRegressor,
    df: pd.DataFrame,
    features: Sequence[str],
) -> np.ndarray:
    """Predict latency target values using a trained regressor."""
    X = _as_feature_frame(df, features)
    return model.predict(X)


def predict_rank(
    ranker: XGBRanker,
    df: pd.DataFrame,
    features: Sequence[str],
) -> np.ndarray:
    """Predict ranking scores using a trained ranker."""
    X = _as_feature_frame(df, features)
    return ranker.predict(X)


def evaluate_regressor(
    model: XGBRegressor,
    X_test: pd.DataFrame,
    y_test: Union[pd.Series, np.ndarray],
) -> dict:
    """
    Compute notebook-aligned regression metrics.

    Returns RMSE, R2, and Spearman correlation.
    """
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    spearman = spearmanr(y_test, y_pred).correlation
    return {"rmse": float(rmse), "r2": float(r2), "spearman": float(spearman)}


def evaluate_ranker(
    ranker: XGBRanker,
    X_eval: pd.DataFrame,
    y_eval: Union[pd.Series, np.ndarray],
) -> dict:
    """
    Lightweight ranking evaluation helper.

    y_eval should use the same training target semantics (for current notebook:
    y_eval = -target so higher is better).
    """
    pred_scores = ranker.predict(X_eval)
    spearman = spearmanr(y_eval, pred_scores).correlation
    return {"spearman": float(spearman)}


def save_model(model: object, filename: str, model_dir: PathLike = MODELS_DIR) -> Path:
    """Persist a trained model with joblib under saved_models/ by default."""
    output_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / filename
    joblib.dump(model, model_path)
    return model_path


def load_model(filename: str, model_dir: PathLike = MODELS_DIR) -> object:
    """Load a persisted model from saved_models/ by default."""
    model_path = Path(model_dir) / filename
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    return joblib.load(model_path)


def extract_ranker_feature_importance(
    ranker: XGBRanker,
    features: Sequence[str],
) -> pd.DataFrame:
    """Gain-based feature importance from a trained XGBRanker."""
    rows: list[dict] = []
    try:
        booster = ranker.get_booster()
        scores = booster.get_score(importance_type="gain")
    except Exception:
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

    total = sum(float(v) for v in scores.values()) or 1.0
    for i, feat in enumerate(features):
        imp = float(scores.get(feat, scores.get(f"f{i}", 0.0)))
        rows.append(
            {
                "feature": feat,
                "importance": imp,
                "importance_pct": (imp / total) * 100.0,
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def summarize_feature_importance(
    importance_df: pd.DataFrame,
    fee_features: Sequence[str] = FEE_DERIVED_FEATURES,
    top_n: int = 10,
) -> dict:
    """Aggregate ranker importance into fee vs non-fee contributions."""
    if importance_df.empty:
        return {
            "top_features": [],
            "fee_derived_importance_pct": 0.0,
            "non_fee_importance_pct": 0.0,
            "ranker_primarily_fee_driven": True,
        }

    fee_pct = float(
        importance_df.loc[importance_df["feature"].isin(fee_features), "importance_pct"].sum()
    )
    non_fee_pct = float(100.0 - fee_pct)
    top = importance_df.head(top_n).to_dict(orient="records")
    return {
        "top_features": top,
        "fee_derived_importance_pct": fee_pct,
        "non_fee_importance_pct": non_fee_pct,
        "ranker_primarily_fee_driven": fee_pct > 70.0,
    }


def save_regressor(model: XGBRegressor, filename: str = "regressor.pkl") -> Path:
    """Convenience wrapper for saving latency regressor."""
    return save_model(model=model, filename=filename)


def save_ranker(model: XGBRanker, filename: str = "ranker.pkl") -> Path:
    """Convenience wrapper for saving transaction ranker."""
    return save_model(model=model, filename=filename)


def apply_live_inference(
    df: pd.DataFrame,
    regressor: XGBRegressor,
    ranker: XGBRanker,
    features: Sequence[str],
) -> pd.DataFrame:
    """
    Run real-time inference on a live transaction batch.

    Historical waittime is unavailable for pending transactions, so predicted
    latency (expm1 of regressor output) is used as the runtime waittime proxy.
    No retraining occurs — saved models are used directly.
    """
    from feature_schema import V2_FEATURE_SCHEMA, require_model_inputs

    if list(features) == list(V2_FEATURE_SCHEMA.names):
        require_model_inputs(df, list(features), V2_FEATURE_SCHEMA)
    out = df.copy()
    predicted_target = predict_latency(regressor, out, features)
    out["score"] = predicted_target
    out["rank_score"] = predict_rank(ranker, out, features)
    out["predicted_waittime"] = np.expm1(predicted_target)
    out["waittime"] = out["predicted_waittime"]
    return out


def apply_live_inference_incremental(
    df: pd.DataFrame,
    regressor: XGBRegressor,
    ranker: XGBRanker,
    features: Sequence[str],
    inference_cache: Optional[dict[str, dict]] = None,
) -> pd.DataFrame:
    """
    Run inference only for txids not yet in cache; reuse scores for known txids.

    Reduces repeated rank_score computation across polls when the pool is stable.
    """
    if df.empty:
        return df

    cache = inference_cache if inference_cache is not None else {}

    if "txid" not in df.columns:
        return apply_live_inference(df, regressor, ranker, features)

    txids = df["txid"].astype(str)
    new_mask = ~txids.isin(cache.keys())
    if new_mask.any():
        inferred = apply_live_inference(df.loc[new_mask].copy(), regressor, ranker, features)
        for _, row in inferred.iterrows():
            cache[str(row["txid"])] = row.to_dict()

    rows = [cache[t] for t in txids if t in cache]
    if not rows:
        return apply_live_inference(df, regressor, ranker, features)

    scored = pd.DataFrame(rows)
    if "txid" not in df.columns or "txid" not in scored.columns:
        return scored.reset_index(drop=True)

    score_cols = [c for c in ("rank_score", "score", "predicted_waittime", "waittime") if c in scored.columns]
    merged = df.copy()
    scored_subset = scored[["txid"] + score_cols].drop_duplicates(subset=["txid"])
    merged = merged.drop(columns=[c for c in score_cols if c in merged.columns], errors="ignore")
    merged = merged.merge(scored_subset, on="txid", how="left")
    return merged
