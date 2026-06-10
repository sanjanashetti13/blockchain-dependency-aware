"""Focused Plotly figures for project evaluation dashboards (6 charts only)."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PUBLICATION_HEIGHT = 520
PUBLICATION_COLORS = ["#6366f1", "#22d3ee", "#a855f7", "#34d399", "#fbbf24", "#f472b6"]

CHART_TEXT = dict(color="#0f172a", size=13, family="Segoe UI, Arial, sans-serif")
CHART_TEXT_BOLD = dict(color="#0f172a", size=14, family="Segoe UI, Arial, sans-serif")
BAR_TEXT = dict(color="#0f172a", size=12, family="Segoe UI, Arial, sans-serif")

PUBLICATION_LAYOUT = dict(
    template="plotly_white",
    font=CHART_TEXT,
    paper_bgcolor="#ffffff",
    plot_bgcolor="#f8fafc",
    margin=dict(l=64, r=32, t=72, b=56),
    height=PUBLICATION_HEIGHT,
    legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0, font=CHART_TEXT),
)

MODEL_ORDER = ["Linear Regression", "Decision Tree", "Random Forest", "XGBoost"]

FEATURE_LABELS = {
    "tx_age_seconds": "Transaction Age",
    "fee_rate": "Fee Rate",
    "urgency_score": "Urgency Score",
    "fee_rank": "Fee Rank",
    "mempool_density": "Mempool Density",
    "higher_fee_competitor_count": "Competitor Count",
}

FEATURE_ORDER = list(FEATURE_LABELS.keys())

RADAR_METRICS = [
    ("miner_incentive", "Incentive"),
    ("fill_pct", "Fill %"),
    ("throughput", "Throughput"),
    ("efficiency_score_pct", "Efficiency"),
    ("utility_score_pct", "Utility"),
    ("avg_predicted_wait", "Latency Performance"),
]

BLOCK_BAR_METRICS = [
    ("tx_count", "Transaction Count"),
    ("fill_pct", "Fill %"),
    ("miner_incentive", "Miner Incentive"),
    ("throughput", "Throughput"),
]

OPTIMIZER_METRICS = [
    ("incentive_retention_pct", "Incentive Retention %"),
    ("fill_retention_pct", "Fill Retention %"),
    ("replacement_rate_pct", "Replacement Rate %"),
    ("ai_differentiation_pct", "AI Differentiation %"),
]


def _style_all_text(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(
        tickfont=CHART_TEXT,
        title_font=CHART_TEXT_BOLD,
        color="#334155",
        linecolor="#64748b",
    )
    fig.update_yaxes(
        tickfont=CHART_TEXT,
        title_font=CHART_TEXT_BOLD,
        color="#334155",
        linecolor="#64748b",
    )
    fig.update_traces(textfont=BAR_TEXT, selector=dict(type="bar"))
    fig.update_traces(textfont=BAR_TEXT, selector=dict(type="scatter"))
    fig.update_traces(textfont=BAR_TEXT, selector=dict(type="scatterpolar"))
    for ann in fig.layout.annotations or []:
        ann.font = CHART_TEXT_BOLD
    if fig.layout.polar:
        fig.update_polars(
            angularaxis=dict(tickfont=CHART_TEXT_BOLD, linecolor="#64748b"),
            radialaxis=dict(tickfont=CHART_TEXT, gridcolor="#cbd5e1", linecolor="#64748b"),
        )
    return fig


def apply_publication_layout(fig: go.Figure, title: str, *, height: Optional[int] = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, font=dict(size=18, color="#0f172a")),
        **{k: v for k, v in PUBLICATION_LAYOUT.items() if k != "height"},
        height=height or PUBLICATION_HEIGHT,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.35)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.35)", zeroline=False)
    return _style_all_text(fig)


def _filter_models(comparison_df: pd.DataFrame) -> pd.DataFrame:
    df = comparison_df.copy()
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    return df[df["model"].isin(MODEL_ORDER)].sort_values("model")


# --- Graph 1: Why XGBoost? ---


def why_xgboost_grouped_bar(comparison_df: pd.DataFrame) -> go.Figure:
    df = _filter_models(comparison_df)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("RMSE (lower is better)", "R² (higher is better)"),
        horizontal_spacing=0.08,
    )
    colors = ["#64748b", "#64748b", "#64748b", "#6366f1"]
    fig.add_trace(
        go.Bar(
            x=df["model"],
            y=df["rmse"],
            marker_color=colors,
            text=[f"{v:.4f}" for v in df["rmse"]],
            textposition="outside",
            textfont=BAR_TEXT,
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df["model"],
            y=df["r2"],
            marker_color=colors,
            text=[f"{v:.4f}" for v in df["r2"]],
            textposition="outside",
            textfont=BAR_TEXT,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="RMSE", row=1, col=1, title_font=CHART_TEXT_BOLD, tickfont=CHART_TEXT)
    fig.update_yaxes(title_text="R²", row=1, col=2, title_font=CHART_TEXT_BOLD, tickfont=CHART_TEXT)
    fig.update_xaxes(tickangle=-25, row=1, col=1, tickfont=CHART_TEXT, linecolor="#64748b")
    fig.update_xaxes(tickangle=-25, row=1, col=2, tickfont=CHART_TEXT, linecolor="#64748b")
    fig.update_layout(
        title=dict(text="Why XGBoost?", x=0.0, font=dict(size=18, color="#0f172a")),
        **{k: v for k, v in PUBLICATION_LAYOUT.items() if k != "height"},
        height=540,
        barmode="group",
    )
    for ann in fig.layout.annotations or []:
        ann.font = CHART_TEXT_BOLD
    return fig


# --- Graph 2: Feature importance ---


def ai_decision_feature_importance(importance_df: pd.DataFrame) -> go.Figure:
    work = importance_df.copy()
    work = work[work["feature"].isin(FEATURE_ORDER)]
    if work.empty:
        work = pd.DataFrame(
            {
                "feature": FEATURE_ORDER,
                "importance": [1.0] * len(FEATURE_ORDER),
                "importance_pct": [100.0 / len(FEATURE_ORDER)] * len(FEATURE_ORDER),
            }
        )
    work["label"] = work["feature"].map(FEATURE_LABELS)
    work["sort_key"] = work["feature"].map({f: i for i, f in enumerate(FEATURE_ORDER)})
    work = work.sort_values("sort_key", ascending=True)
    pct = work["importance_pct"] if "importance_pct" in work.columns else None
    fig = go.Figure(
        go.Bar(
            x=work["importance"],
            y=work["label"],
            orientation="h",
            marker_color="#6366f1",
            text=[f"{p:.1f}%" for p in pct] if pct is not None else None,
            textposition="auto",
            textfont=BAR_TEXT,
        )
    )
    fig.update_xaxes(title="Importance (gain-normalized)")
    fig.update_yaxes(title="")
    return apply_publication_layout(fig, "Which Factors Influence AI Decisions?", height=460)


# --- Graph 3: Research comparison ---


def framework_capability_matrix(benchmark_df: pd.DataFrame) -> go.Figure:
    from model_evaluation import benchmark_matrix_numeric

    z = benchmark_matrix_numeric(benchmark_df)
    labels = [["✓" if v == 1 else "✗" for v in row] for row in z]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(benchmark_df.columns),
            y=list(benchmark_df.index),
            colorscale=[[0.0, "#fecaca"], [1.0, "#86efac"]],
            showscale=False,
            text=labels,
            texttemplate="%{text}",
            textfont=dict(size=26, color="#0f172a", family="Segoe UI, Arial, sans-serif"),
            hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>",
        )
    )
    fig.update_xaxes(tickangle=-15, tickfont=CHART_TEXT_BOLD, side="bottom", linecolor="#64748b")
    fig.update_yaxes(tickfont=CHART_TEXT_BOLD, autorange="reversed", linecolor="#64748b")
    return apply_publication_layout(fig, "Our Framework vs Existing Approaches", height=420)


# --- Graph 4: Block comparison ---


def block_strategy_grouped_bar(summaries: list[dict]) -> go.Figure:
    df = pd.DataFrame(summaries)
    fig = go.Figure()
    blocks = df["block_name"].tolist()
    for i, (col, label) in enumerate(BLOCK_BAR_METRICS):
        fig.add_trace(
            go.Bar(
                name=label,
                x=blocks,
                y=df[col],
                marker_color=PUBLICATION_COLORS[i % len(PUBLICATION_COLORS)],
                text=[
                    f"{v:,.0f}" if col in ("tx_count", "throughput") else f"{v:.1f}"
                    for v in df[col]
                ],
                textposition="outside",
                textfont=BAR_TEXT,
            )
        )
    fig.update_layout(barmode="group", yaxis=dict(title="Value"))
    fig.update_xaxes(title="Block Strategy", tickfont=CHART_TEXT_BOLD)
    return apply_publication_layout(fig, "Miner vs AI vs Optimized Block", height=560)


# --- Graph 5: Radar comparison ---


def block_quality_radar(summaries: list[dict]) -> go.Figure:
    frame = pd.DataFrame(summaries)
    invert = {"avg_predicted_wait"}
    normalized = frame.copy()
    for col, _ in RADAR_METRICS:
        vals = pd.to_numeric(normalized[col], errors="coerce").astype(float)
        lo, hi = vals.min(), vals.max()
        if pd.isna(lo) or pd.isna(hi) or hi == lo:
            normalized[col] = 0.5
        else:
            scaled = (vals - lo) / (hi - lo)
            normalized[col] = 1.0 - scaled if col in invert else scaled

    labels = [label for _, label in RADAR_METRICS]
    cols = [col for col, _ in RADAR_METRICS]
    fig = go.Figure()
    radar_colors = {"Miner": "#fbbf24", "AI": "#6366f1", "Optimized": "#22d3ee"}
    for _, row in normalized.iterrows():
        name = str(row.get("block_name", "Block"))
        r = [float(row[c]) for c in cols] + [float(row[cols[0]])]
        theta = labels + [labels[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=r,
                theta=theta,
                fill="toself",
                name=name,
                line=dict(color=radar_colors.get(name, PUBLICATION_COLORS[0]), width=2),
                opacity=0.45,
            )
        )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#cbd5e1", tickfont=CHART_TEXT),
            angularaxis=dict(tickfont=CHART_TEXT_BOLD, linecolor="#64748b"),
        ),
        legend=dict(font=CHART_TEXT_BOLD),
    )
    return apply_publication_layout(fig, "Overall Block Quality Comparison", height=560)


# --- Graph 6: Optimizer improvement ---


def optimizer_before_after_bar(opt_metrics: dict[str, float]) -> go.Figure:
    labels = [label for _, label in OPTIMIZER_METRICS]
    keys = [key for key, _ in OPTIMIZER_METRICS]
    after = [float(opt_metrics.get(k, 0.0)) for k in keys]
    before = [100.0, 100.0, 0.0, 0.0]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Miner (before)",
            x=labels,
            y=before,
            marker_color="#fbbf24",
            text=["100%" if b == 100 else "0%" for b in before],
            textposition="outside",
            textfont=BAR_TEXT,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Optimized (after)",
            x=labels,
            y=after,
            marker_color="#22d3ee",
            text=[f"{v:.1f}%" for v in after],
            textposition="outside",
            textfont=BAR_TEXT,
        )
    )
    fig.update_layout(barmode="group", yaxis=dict(title="Percent", range=[0, 120]))
    fig.update_xaxes(tickangle=-15, tickfont=CHART_TEXT_BOLD)
    return apply_publication_layout(fig, "Impact of Optimization", height=500)


def collect_figure_registry(**figures: go.Figure) -> Dict[str, go.Figure]:
    return {k: v for k, v in figures.items() if v is not None}
