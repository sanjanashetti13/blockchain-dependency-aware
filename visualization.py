"""Plotly visualization helpers for the Streamlit dashboard."""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


CHART_HEIGHT = 280

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#1a1f2e",
    font=dict(color="#e0e0e0", size=11),
    margin=dict(l=36, r=16, t=36, b=32),
    height=CHART_HEIGHT,
)


def _apply_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=14)), **DARK_LAYOUT)
    return fig


def fee_distribution_plot(block_df: pd.DataFrame, title: str = "Fee Rate Distribution") -> go.Figure:
    fig = px.histogram(
        block_df,
        x="fee_rate",
        nbins=40,
        color_discrete_sequence=["#00d4aa"],
    )
    fig.update_xaxes(title="Fee Rate")
    fig.update_yaxes(title="Count")
    return _apply_layout(fig, title)


def grouped_bar_chart(
    comparison_df: pd.DataFrame,
    metrics: Sequence[str],
    block_col: str = "block_name",
    title: str = "Block Comparison",
) -> go.Figure:
    melted = comparison_df[[block_col] + list(metrics)].melt(
        id_vars=block_col, var_name="metric", value_name="value"
    )
    fig = px.bar(
        melted,
        x=block_col,
        y="value",
        color="metric",
        barmode="group",
        color_discrete_sequence=["#00d4aa", "#4fc3f7", "#ffb74d", "#ef5350", "#ab47bc"],
    )
    fig.update_xaxes(tickangle=-15)
    return _apply_layout(fig, title)


def metric_bar_chart(
    labels: Iterable[str],
    values: Iterable[float],
    title: str,
    y_label: str,
    color: str = "#00d4aa",
) -> go.Figure:
    fig = go.Figure(data=[go.Bar(x=list(labels), y=list(values), marker_color=color)])
    fig.update_yaxes(title=y_label)
    fig.update_xaxes(tickangle=-15)
    return _apply_layout(fig, title)


def latency_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    return metric_bar_chart(
        labels=comparison_df["block_name"],
        values=comparison_df["latency"],
        title="Latency Comparison",
        y_label="Avg Waittime (s)",
        color="#4fc3f7",
    )


def miner_incentive_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """Dedicated chart so miner incentive does not dominate grouped scales."""
    return metric_bar_chart(
        labels=comparison_df["block_name"],
        values=comparison_df["miner_incentive"],
        title="Miner Incentive Comparison",
        y_label="Total Fee Rate (sum)",
        color="#ffb74d",
    )


def normalized_metrics_chart(
    comparison_df: pd.DataFrame,
    metrics: Sequence[str],
    block_col: str = "block_name",
    title: str = "Normalized Metrics Comparison",
) -> go.Figure:
    """Min-max normalize each metric across blocks for fair visual comparison."""
    normalized = comparison_df[[block_col] + list(metrics)].copy()
    for metric in metrics:
        values = pd.to_numeric(normalized[metric], errors="coerce").astype(float)
        min_val = values.min()
        max_val = values.max()
        if pd.isna(min_val) or pd.isna(max_val) or max_val == min_val:
            normalized[metric] = 0.5
        else:
            normalized[metric] = (values - min_val) / (max_val - min_val)

    melted = normalized.melt(id_vars=block_col, var_name="metric", value_name="value")
    fig = px.bar(
        melted,
        x=block_col,
        y="value",
        color="metric",
        barmode="group",
        color_discrete_sequence=["#4fc3f7", "#00d4aa", "#ef5350", "#ab47bc", "#ffb74d"],
    )
    fig.update_yaxes(title="Normalized value (0–1)", range=[0, 1.05])
    fig.update_xaxes(tickangle=-15)
    return _apply_layout(fig, title)


def hybrid_score_distribution_plot(block_df: pd.DataFrame) -> go.Figure:
    """Distribution of hybrid final_score inside a block."""
    fig = px.histogram(
        block_df,
        x="final_score",
        nbins=35,
        color_discrete_sequence=["#ab47bc"],
    )
    fig.update_xaxes(title="Hybrid Final Score")
    fig.update_yaxes(title="Count")
    return _apply_layout(fig, "Hybrid Score Distribution")


def throughput_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    return metric_bar_chart(
        labels=comparison_df["block_name"],
        values=comparison_df["throughput"],
        title="Throughput Comparison",
        y_label="Transaction Count",
        color="#00d4aa",
    )


def pareto_tradeoff_plot(pareto_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pareto_df["avg_fee_rate"],
            y=pareto_df["latency"],
            mode="markers+lines",
            marker=dict(size=10, color="#ffb74d"),
            line=dict(color="#ffb74d", width=1),
            text=[f"{int(r * 100)}%" for r in pareto_df["removal_rate"]],
            hovertemplate="Removal: %{text}<br>Fee: %{x:.2f}<br>Latency: %{y:.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Average Fee Rate")
    fig.update_yaxes(title="Latency")
    return _apply_layout(fig, "Pareto Trade-off: Latency vs Miner Incentive")


def sequential_metric_line(
    progression_df: pd.DataFrame,
    y_col: str,
    title: str,
    y_label: str,
    color: str = "#00d4aa",
    fill: bool = False,
) -> go.Figure:
    """Line chart over block_id for sequential blockchain metrics."""
    fig = go.Figure()
    if progression_df.empty:
        return _apply_layout(fig, title)

    x = progression_df["block_id"]
    y = progression_df[y_col]
    trace = go.Scatter(
        x=x,
        y=y,
        mode="lines+markers",
        line=dict(color=color, width=2),
        marker=dict(size=7, color=color),
        name=y_label,
    )
    fig.add_trace(trace)
    if fill:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(width=0),
                fill="tozeroy",
                fillcolor="rgba(0, 212, 170, 0.2)",
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(title="Block Number", dtick=1)
    fig.update_yaxes(title=y_label)
    return _apply_layout(fig, title)


def mempool_depletion_chart(progression_df: pd.DataFrame) -> go.Figure:
    """Remaining mempool size as blocks are mined."""
    return sequential_metric_line(
        progression_df,
        y_col="remaining_mempool",
        title="Mempool Depletion",
        y_label="Remaining Transactions",
        color="#4fc3f7",
        fill=True,
    )


def tx_per_block_chart(progression_df: pd.DataFrame) -> go.Figure:
    """Transactions included in each sequential block."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=progression_df["block_id"],
                y=progression_df["tx_count"],
                marker_color="#00d4aa",
            )
        ]
    )
    fig.update_xaxes(title="Block Number", dtick=1)
    fig.update_yaxes(title="Transactions Processed")
    return _apply_layout(fig, "Transactions per Block")


def block_utilization_chart(progression_df: pd.DataFrame) -> go.Figure:
    """Block size utilization (% of BLOCK_SIZE_LIMIT)."""
    return sequential_metric_line(
        progression_df,
        y_col="size_utilization_pct",
        title="Block Size Utilization",
        y_label="Utilization (%)",
        color="#ab47bc",
    )


def sequential_latency_chart(progression_df: pd.DataFrame) -> go.Figure:
    return sequential_metric_line(
        progression_df,
        y_col="avg_latency",
        title="Average Latency per Block",
        y_label="Avg Waittime (s)",
        color="#4fc3f7",
    )


def sequential_fee_chart(progression_df: pd.DataFrame) -> go.Figure:
    return sequential_metric_line(
        progression_df,
        y_col="avg_fee_rate",
        title="Average Fee Rate per Block",
        y_label="Avg Fee Rate",
        color="#ffb74d",
    )


def cumulative_miner_incentive_chart(progression_df: pd.DataFrame) -> go.Figure:
    return sequential_metric_line(
        progression_df,
        y_col="cumulative_miner_incentive",
        title="Cumulative Miner Incentive",
        y_label="Cumulative Fee Sum",
        color="#ffb74d",
        fill=True,
    )


def strategy_drainage_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing tx-per-block drainage across strategies."""
    return metric_bar_chart(
        labels=comparison_df["strategy"],
        values=comparison_df["drainage_tx_per_block"],
        title="Mempool Drainage Speed (Tx / Block)",
        y_label="Avg Tx per Block",
        color="#00d4aa",
    )


def mempool_activity_chart(history_df: pd.DataFrame) -> go.Figure:
    """Rolling vs network mempool over recent poll cycles."""
    fig = go.Figure()
    if history_df.empty:
        return _apply_layout(fig, "Mempool Activity")

    fig.add_trace(
        go.Scatter(
            x=history_df["cycle"],
            y=history_df["rolling_count"],
            mode="lines+markers",
            name="Rolling pool",
            line=dict(color="#00d4aa", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history_df["cycle"],
            y=history_df["network_count"],
            mode="lines",
            name="Network mempool",
            line=dict(color="#4fc3f7", width=1.5, dash="dot"),
        )
    )
    fig.update_xaxes(title="Poll cycle")
    fig.update_yaxes(title="Transactions")
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12, x=0))
    return _apply_layout(fig, "Real-Time Mempool Activity")


def fee_rate_heatmap(df: pd.DataFrame) -> go.Figure:
    """Fee-rate vs rank-score density heatmap."""
    fig = go.Figure()
    if df.empty or "rank_score" not in df.columns:
        return _apply_layout(fig, "Fee-Rate Heatmap")

    fig.add_trace(
        go.Histogram2d(
            x=df["rank_score"],
            y=df["fee_rate"],
            colorscale="Viridis",
            nbinsx=24,
            nbinsy=24,
            colorbar=dict(title="Tx count"),
        )
    )
    fig.update_xaxes(title="Rank Score")
    fig.update_yaxes(title="Fee Rate")
    return _apply_layout(fig, "Fee-Rate Heatmap")


def congestion_gauge(congestion_pct: float, title: str = "Network Congestion") -> go.Figure:
    """Gauge 0–100 derived from mempool density / backlog proxy."""
    value = float(max(0.0, min(100.0, congestion_pct)))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00d4aa"},
                "bgcolor": "#1a1f2e",
                "steps": [
                    {"range": [0, 40], "color": "#1e3a2f"},
                    {"range": [40, 70], "color": "#3d3520"},
                    {"range": [70, 100], "color": "#3d2020"},
                ],
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        height=CHART_HEIGHT,
        margin=dict(l=24, r=24, t=48, b=16),
        title=dict(text=title, x=0.02, font=dict(size=14)),
    )
    return fig


def block_fill_gauge(fill_pct: float, block_name: str) -> go.Figure:
    """Block capacity utilization gauge."""
    value = float(max(0.0, min(100.0, fill_pct)))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%"},
            title={"text": block_name, "font": {"size": 12}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#4fc3f7"},
                "bgcolor": "#1a1f2e",
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        height=CHART_HEIGHT,
        margin=dict(l=20, r=20, t=56, b=12),
    )
    return fig


def ai_score_distribution_chart(df: pd.DataFrame, score_col: str = "rank_score") -> go.Figure:
    """Distribution of AI ranking / hybrid scores in the live pool."""
    if score_col not in df.columns and "final_score" in df.columns:
        score_col = "final_score"
    if df.empty or score_col not in df.columns:
        fig = go.Figure()
        return _apply_layout(fig, "AI Score Distribution")

    fig = px.histogram(
        df,
        x=score_col,
        nbins=30,
        color_discrete_sequence=["#ab47bc"],
    )
    fig.update_xaxes(title=score_col.replace("_", " ").title())
    fig.update_yaxes(title="Count")
    return _apply_layout(fig, "Rolling AI Score Distribution")


def transaction_flow_chart(df: pd.DataFrame) -> go.Figure:
    """Transaction flow: fee rate vs predicted latency (live pool)."""
    fig = go.Figure()
    if df.empty:
        return _apply_layout(fig, "Transaction Flow")

    y_col = "predicted_waittime" if "predicted_waittime" in df.columns else "waittime"
    x_col = "rank_score" if "rank_score" in df.columns else "fee_rate"
    fig.add_trace(
        go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode="markers",
            marker=dict(
                size=7,
                color=df["fee_rate"],
                colorscale="Plasma",
                opacity=0.75,
                line=dict(width=0.5, color="#0e1117"),
            ),
            hovertemplate="Fee: %{marker.color:.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(title=x_col.replace("_", " ").title())
    fig.update_yaxes(title="Predicted wait (s)")
    return _apply_layout(fig, "Live Transaction Flow")


def strategy_radar_chart(comp: pd.DataFrame) -> go.Figure:
    """Normalized radar comparing miner / AI / optimized blocks."""
    fig = go.Figure()
    if comp.empty:
        return _apply_layout(fig, "Strategy Radar")

    metrics = ["throughput", "avg_fee_rate", "miner_incentive", "latency", "fairness"]
    present = [m for m in metrics if m in comp.columns]
    if not present:
        return _apply_layout(fig, "Strategy Radar")

    normalized = comp[["block_name"] + present].copy()
    for metric in present:
        vals = pd.to_numeric(normalized[metric], errors="coerce").astype(float)
        lo, hi = vals.min(), vals.max()
        if pd.isna(lo) or pd.isna(hi) or hi == lo:
            normalized[metric] = 0.5
        else:
            if metric == "latency" or metric == "fairness":
                normalized[metric] = 1.0 - (vals - lo) / (hi - lo)
            else:
                normalized[metric] = (vals - lo) / (hi - lo)

    for _, row in normalized.iterrows():
        r_vals = [row[m] for m in present]
        r_vals.append(r_vals[0])
        theta = [m.replace("_", " ") for m in present]
        theta.append(theta[0])
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals,
                theta=theta,
                fill="toself",
                name=str(row["block_name"]),
                opacity=0.55,
            )
        )

    fig.update_layout(
        polar=dict(
            bgcolor="#1a1f2e",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#2d3748"),
            angularaxis=dict(gridcolor="#2d3748"),
        ),
        showlegend=True,
        legend=dict(orientation="h", y=-0.15),
        **{k: v for k, v in DARK_LAYOUT.items() if k != "height"},
        height=CHART_HEIGHT + 40,
        title=dict(text="Strategy Radar (normalized)", x=0.02, font=dict(size=14)),
    )
    return fig


def multi_strategy_depletion_chart(
    progressions: dict[str, pd.DataFrame],
    title: str = "Mempool Drainage by Strategy",
) -> go.Figure:
    """Overlay remaining mempool curves for strategy comparison."""
    fig = go.Figure()
    palette = {"Miner": "#00d4aa", "AI": "#4fc3f7", "Optimized": "#ffb74d"}
    for label, prog in progressions.items():
        if prog.empty:
            continue
        color = palette.get(label, "#e0e0e0")
        fig.add_trace(
            go.Scatter(
                x=prog["block_id"],
                y=prog["remaining_mempool"],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=6),
            )
        )
    fig.update_xaxes(title="Block Number")
    fig.update_yaxes(title="Remaining Transactions")
    return _apply_layout(fig, title)


def strategy_blocks_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    return metric_bar_chart(
        labels=comparison_df["strategy"],
        values=comparison_df["total_blocks"],
        title="Blocks Required to Clear Mempool",
        y_label="Block Count",
        color="#4fc3f7",
    )


STRATEGY_COLORS = {"Miner": "#fbbf24", "AI": "#22d3ee", "Optimized": "#a855f7"}


def performance_revenue_chart(
    labels: Sequence[str],
    values: Sequence[float],
    title: str = "Revenue Comparison",
) -> go.Figure:
    colors = [STRATEGY_COLORS.get(str(l), "#6366f1") for l in labels]
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(labels),
                y=list(values),
                marker=dict(
                    color=colors,
                    line=dict(width=1, color="rgba(255,255,255,0.15)"),
                ),
                text=[f"{v:,.2f}" for v in values],
                textposition="outside",
            )
        ]
    )
    fig.update_yaxes(title="Miner Incentive (fees)")
    fig.update_xaxes(tickangle=0)
    return _apply_layout(fig, title)


def performance_wait_chart(
    labels: Sequence[str],
    values: Sequence[float],
    title: str = "Wait Time Comparison",
) -> go.Figure:
    colors = [STRATEGY_COLORS.get(str(l), "#6366f1") for l in labels]
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(labels),
                y=list(values),
                marker=dict(color=colors),
                text=[f"{v:.1f}s" for v in values],
                textposition="outside",
            )
        ]
    )
    fig.update_yaxes(title="Avg Predicted Wait (s)")
    return _apply_layout(fig, title)


def efficiency_gauge_chart(
    value: float,
    title: str = "Efficiency Score",
    *,
    suffix: str = "%",
) -> go.Figure:
    val = float(max(0.0, min(100.0, value)))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": suffix, "font": {"size": 28, "color": "#f8fafc"}},
            title={"text": title, "font": {"size": 13, "color": "#94a3b8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": "#22d3ee", "thickness": 0.75},
                "bgcolor": "#1a1f2e",
                "borderwidth": 1,
                "bordercolor": "rgba(99,102,241,0.45)",
                "steps": [
                    {"range": [0, 45], "color": "rgba(99,102,241,0.18)"},
                    {"range": [45, 75], "color": "rgba(34,211,238,0.18)"},
                    {"range": [75, 100], "color": "rgba(52,211,153,0.22)"},
                ],
            },
        )
    )
    layout = {k: v for k, v in DARK_LAYOUT.items() if k not in ("height", "margin")}
    fig.update_layout(
        **layout,
        height=CHART_HEIGHT + 20,
        margin=dict(l=24, r=24, t=48, b=16),
    )
    return fig


def inclusion_quality_radar_chart(
    rows: Sequence[dict],
    title: str = "Inclusion Quality",
) -> go.Figure:
    """Radar over fill, incentive, throughput, latency score, efficiency."""
    fig = go.Figure()
    if not rows:
        return _apply_layout(fig, title)

    metrics = ["fill_pct", "miner_incentive", "throughput", "latency_score", "efficiency_score_pct"]
    labels = ["Fill %", "Incentive", "Throughput", "Latency Score", "Efficiency"]
    frame = pd.DataFrame(rows)
    for metric in metrics:
        if metric not in frame.columns:
            frame[metric] = 0.0

    normalized = frame.copy()
    for metric in metrics:
        vals = pd.to_numeric(normalized[metric], errors="coerce").astype(float)
        lo, hi = vals.min(), vals.max()
        if pd.isna(lo) or pd.isna(hi) or hi == lo:
            normalized[metric] = 0.5
        else:
            normalized[metric] = (vals - lo) / (hi - lo)

    palette_rgba = {
        "Miner": "rgba(251,191,36,0.15)",
        "AI": "rgba(34,211,238,0.15)",
        "Optimized": "rgba(168,85,247,0.15)",
    }
    for _, row in normalized.iterrows():
        r_vals = [float(row[m]) for m in metrics]
        r_vals.append(r_vals[0])
        theta = labels + [labels[0]]
        name = str(row.get("block_name", "Block"))
        color = STRATEGY_COLORS.get(name, "#6366f1")
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals,
                theta=theta,
                fill="toself",
                name=name,
                opacity=0.55,
                line=dict(color=color),
                fillcolor=palette_rgba.get(name, "rgba(99,102,241,0.15)"),
            )
        )

    fig.update_layout(
        polar=dict(
            bgcolor="#1a1f2e",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#2d3748", tickfont=dict(size=9)),
            angularaxis=dict(gridcolor="#2d3748", tickfont=dict(size=10)),
        ),
        showlegend=True,
        legend=dict(orientation="h", y=-0.12, font=dict(size=10)),
        **{k: v for k, v in DARK_LAYOUT.items() if k != "height"},
        height=CHART_HEIGHT + 50,
        title=dict(text=title, x=0.02, font=dict(size=14)),
    )
    return fig


def shap_importance_plot(feature_names: Sequence[str], mean_abs_shap: Sequence[float]) -> go.Figure:
    order = sorted(range(len(feature_names)), key=lambda i: mean_abs_shap[i])
    sorted_features = [feature_names[i] for i in order]
    sorted_values = [mean_abs_shap[i] for i in order]

    fig = go.Figure(
        go.Bar(
            x=sorted_values,
            y=sorted_features,
            orientation="h",
            marker_color="#ab47bc",
        )
    )
    fig.update_xaxes(title="Mean |SHAP value|")
    fig.update_yaxes(title="Feature")
    return _apply_layout(fig, "SHAP Feature Importance")
