"""
Project Evaluation Dashboard — six focused charts for viva / IEEE / review.

Run: streamlit run app.py  →  sidebar: Model Analysis
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from block_analysis import resolve_blocks_for_analysis, summarize_three_blocks
from config import DEFAULT_MEMPOOL_DATASET, MODEL_FEATURES, PROJECT_ROOT
from dashboard_theme import inject_dashboard_theme, render_hero
from model_analysis_plots import (
    ai_decision_feature_importance,
    block_quality_radar,
    block_strategy_grouped_bar,
    framework_capability_matrix,
    optimizer_before_after_bar,
    why_xgboost_grouped_bar,
)
from model_evaluation import (
    build_research_benchmark_table,
    compare_latency_models,
    load_comparison_cache,
    load_fast_eval_tensors,
    load_saved_models,
    load_training_metadata,
    optimizer_transition_metrics,
    ranker_importance_from_metadata,
    save_comparison_cache,
)
from models import extract_ranker_feature_importance
from paper_export import save_all_figures
from scoring import HybridScoreCalibrator

st.set_page_config(
    page_title="Model Analysis | Bitcoin AI Blocks",
    page_icon="📊",
    layout="wide",
)

inject_dashboard_theme()
render_hero("Project Evaluation Dashboard")
st.caption(
    "Six charts explaining model selection, AI decision factors, research positioning, "
    "and block-strategy outcomes — suitable for project review and publication."
)

DEFAULT_SAMPLE_ROWS = 5_000
_PLOT_CFG = {"displayModeBar": False}


@st.cache_resource(show_spinner=False)
def _cached_models():
    return load_saved_models()


@st.cache_data(show_spinner="Building feature sample…", ttl=3600)
def _cached_fast_tensors(max_rows: int, dataset: str):
    return load_fast_eval_tensors(max_rows=max_rows, dataset_path=dataset)


@st.cache_data(show_spinner=False, ttl=3600)
def _cached_comparison(X_train, X_test, y_train, y_test):
    return compare_latency_models(X_train, X_test, y_train, y_test)


def _show(fig: go.Figure, registry: dict, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, config=_PLOT_CFG)
    registry[key] = fig


def _selection_card() -> None:
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
            border-left: 4px solid #22d3ee;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.5rem 0 1rem 0;
        ">
            <div style="color:#94a3b8; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.05em;">
                Model Selection
            </div>
            <div style="color:#f8fafc; font-size:1.35rem; font-weight:600; margin-top:0.25rem;">
                Selected Model: <span style="color:#22d3ee;">XGBoost</span>
            </div>
            <div style="color:#cbd5e1; font-size:0.9rem; margin-top:0.35rem;">
                Lowest RMSE and highest R² among compared latency predictors.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Sidebar ---
with st.sidebar:
    st.markdown("### Controls")
    max_rows = st.slider(
        "Eval sample size",
        2_000,
        30_000,
        st.session_state.get("ma_sample_rows", DEFAULT_SAMPLE_ROWS),
        step=1_000,
        help="Used only when running model comparison.",
    )
    st.session_state["ma_sample_rows"] = max_rows
    dataset_path = st.text_input("Dataset path (optional)", value=str(DEFAULT_MEMPOOL_DATASET))
    run_comparison = st.button("Run model comparison (slow)", use_container_width=True, type="primary")
    export_btn = st.button("Export all figures", use_container_width=True)

fig_registry: dict[str, go.Figure] = {}
metadata = load_training_metadata()

try:
    regressor, ranker = _cached_models()
    st.sidebar.success("Models loaded")
    bundle = _cached_fast_tensors(max_rows, dataset_path)
except FileNotFoundError:
    st.error("Saved models not found. Run: `python training_pipeline.py`")
    st.stop()
except Exception as exc:
    st.error(f"Could not load evaluation data: {exc}")
    st.stop()

importance_ranker = ranker_importance_from_metadata(metadata)
if importance_ranker.empty:
    importance_ranker = extract_ranker_feature_importance(ranker, MODEL_FEATURES)

comparison_df = load_comparison_cache()
if run_comparison:
    with st.spinner("Benchmarking Linear Regression, Decision Tree, Random Forest, XGBoost…"):
        comparison_df = _cached_comparison(
            bundle.X_train, bundle.X_test, bundle.y_train, bundle.y_test
        )
        save_comparison_cache(comparison_df)
    st.sidebar.success("Model comparison saved")

miner_rec = st.session_state.get("miner_block")
ai_rec = st.session_state.get("ai_block")
opt_rec = st.session_state.get("optimized_block")
block_source = "dashboard" if miner_rec and ai_rec and opt_rec else None

if not block_source:
    live_result = st.session_state.get("live_result") or {}
    featured = live_result.get("featured_df") if isinstance(live_result, dict) else None
    pool = featured if isinstance(featured, pd.DataFrame) and not featured.empty else bundle.feat_frame
    calibrator = HybridScoreCalibrator.load_or_none()
    with st.spinner("Building evaluation blocks for charts 4–6…"):
        miner_rec, ai_rec, opt_rec, block_source = resolve_blocks_for_analysis(
            miner_record=miner_rec,
            ai_record=ai_rec,
            optimized_record=opt_rec,
            pool=pool,
            ranker=ranker,
            regressor=regressor,
            calibrator=calibrator,
        )

summaries = summarize_three_blocks(miner_rec, ai_rec, opt_rec)
if block_source == "auto_built":
    st.caption("Charts 4–6 use auto-built blocks from the evaluation/live mempool sample.")
elif block_source == "dashboard":
    st.caption("Charts 4–6 use blocks built on the main dashboard.")

# =============================================================================
# 1 — Why XGBoost?
# =============================================================================
st.header("1. Why XGBoost?")
st.caption("Latency prediction benchmark on held-out test split.")

if comparison_df is None or comparison_df.empty:
    st.info("Click **Run model comparison (slow)** in the sidebar to generate this chart.")
else:
    _show(why_xgboost_grouped_bar(comparison_df), fig_registry, "01_why_xgboost")
    _selection_card()

# =============================================================================
# 2 — Feature importance
# =============================================================================
st.header("2. Which Factors Influence AI Decisions?")
st.caption("Top signals the ranker uses when prioritizing mempool transactions.")
_show(
    ai_decision_feature_importance(importance_ranker),
    fig_registry,
    "02_feature_importance",
)

# =============================================================================
# 3 — Research comparison
# =============================================================================
st.header("3. Our Framework vs Existing Approaches")
benchmark_df = build_research_benchmark_table()
_show(framework_capability_matrix(benchmark_df), fig_registry, "03_framework_comparison")

# =============================================================================
# 4 — Block comparison (main evaluation)
# =============================================================================
st.header("4. Miner vs AI vs Optimized Block")

if not summaries:
    st.warning("Could not build block comparison — check that models and dataset loaded correctly.")
else:
    _show(block_strategy_grouped_bar(summaries), fig_registry, "04_block_comparison")

# =============================================================================
# 5 — Radar comparison
# =============================================================================
st.header("5. Overall Block Quality Comparison")

if summaries:
    _show(block_quality_radar(summaries), fig_registry, "05_block_radar")
else:
    st.info("Block radar chart unavailable.")

# =============================================================================
# 6 — Optimizer improvement
# =============================================================================
st.header("6. Impact of Optimization")
st.caption("What the optimizer retained and changed relative to the miner block.")

if miner_rec and opt_rec and summaries:
    miner_sum = next(s for s in summaries if s["block_name"] == "Miner")
    opt_sum = next(s for s in summaries if s["block_name"] == "Optimized")
    opt_metrics = optimizer_transition_metrics(
        miner_rec["block_df"],
        opt_rec["block_df"],
        miner_sum,
        opt_sum,
        ai_block=ai_rec["block_df"] if ai_rec else None,
    )
    _show(optimizer_before_after_bar(opt_metrics), fig_registry, "06_optimizer_impact")
else:
    st.info("Optimizer chart unavailable.")

# =============================================================================
# Export
# =============================================================================
st.divider()
st.subheader("Export for Presentation / Paper")
st.caption(f"Saves PNG, SVG, PDF @ ~300 DPI to `{PROJECT_ROOT / 'paper_figures'}`.")
st.session_state.model_analysis_figures = fig_registry

if export_btn:
    if not fig_registry:
        st.warning("No figures to export yet — generate charts above first.")
    else:
        try:
            manifest = save_all_figures(fig_registry)
            st.success(
                f"Exported **{len(manifest)}** figures "
                f"({sum(len(v) for v in manifest.values())} files total)."
            )
        except RuntimeError as exc:
            st.error(str(exc))
            st.code("pip install kaleido", language="bash")
