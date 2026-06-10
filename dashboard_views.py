"""Streamlit UI — simple live mempool + manual block building."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Dict, Optional

import pandas as pd
import streamlit as st

from block_builder import calculate_block_size
from config import BLOCK_SIZE_LIMIT, MIN_REALISTIC_POOL_SIZE, MODELS_DIR
from metrics import compare_blocks, summarize_block

CHART_CONFIG = {"displayModeBar": False, "responsive": True}

MEMPOOL_PREVIEW_COLS = [
    "txid",
    "fee_rate",
    "size",
    "weight",
    "rank_score",
    "predicted_waittime",
    "mempool_density",
]


def inject_command_center_theme() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1rem; max-width: 1400px; }
        .hero-title {
            font-size: 1.6rem; font-weight: 700; color: #5fd4b8; margin-bottom: 0.25rem;
        }
        .hero-sub { color: #8892a4; font-size: 0.88rem; margin-bottom: 1rem; }
        .metric-card {
            background: #151b28; border: 1px solid #2a3548; border-radius: 10px;
            padding: 0.75rem 1rem; text-align: center;
        }
        .metric-card .label {
            color: #7d8aa0; font-size: 0.68rem; text-transform: uppercase;
        }
        .metric-card .value { color: #5fd4b8; font-size: 1.2rem; font-weight: 700; margin-top: 0.25rem; }
        .section-header {
            color: #5fd4b8; font-size: 1rem; font-weight: 600;
            border-left: 3px solid #5fd4b8; padding-left: 0.5rem;
            margin: 1.25rem 0 0.6rem 0;
        }
        .live-indicator {
            display: inline-flex; align-items: center; gap: 0.4rem;
            color: #6ee7b7; font-size: 0.85rem; margin-bottom: 0.75rem;
        }
        .live-dot {
            width: 8px; height: 8px; border-radius: 50%; background: #6ee7b7;
            animation: pulse 1.4s ease-in-out infinite;
        }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def models_available() -> bool:
    return (MODELS_DIR / "regressor.pkl").exists() and (MODELS_DIR / "ranker.pkl").exists()


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="label">{label}</div><div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(f'<p class="section-header">{text}</p>', unsafe_allow_html=True)


def render_live_controls() -> tuple[bool, int, bool]:
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        live_on = st.toggle("Live stream", value=st.session_state.get("live_enabled", True))
        st.session_state.live_enabled = live_on
    with c2:
        interval = st.selectbox(
            "Poll interval (s)",
            [3, 5, 10, 15],
            index=[3, 5, 10, 15].index(st.session_state.get("live_poll_interval", 5))
            if st.session_state.get("live_poll_interval", 5) in [3, 5, 10, 15]
            else 1,
        )
        st.session_state.live_poll_interval = interval
    with c3:
        refresh = st.button("Refresh mempool", type="secondary", key="live_refresh_btn")
    return live_on, interval, refresh


def render_offline_debug_expander(
    load_default_cb: Callable[[], None],
    train_models_cb: Callable[[], None],
) -> None:
    with st.expander("Offline tools (train models / load dataset)"):
        if st.button("Load default training dataset", key="dbg_load"):
            load_default_cb()
        if st.session_state.get("sample_df") is not None:
            st.caption(f"Offline sample: {len(st.session_state.sample_df):,} rows")
            if st.button("Train / refresh models", key="dbg_train"):
                train_models_cb()


def _render_block_summary(block_df: pd.DataFrame, title: str) -> None:
    if block_df is None or block_df.empty:
        st.caption(f"{title}: not built yet.")
        return
    metrics = summarize_block(
        block_df,
        block_name=title,
        score_col="rank_score" if "rank_score" in block_df.columns else "score",
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions", metrics["throughput"])
    c2.metric("Block size", f"{metrics['total_size']:,.0f}")
    c3.metric("Avg fee rate", f"{metrics['avg_fee_rate']:.2f}")
    c4.metric("Avg latency", f"{metrics['latency']:.1f}s")
    c5.metric("Fill", f"{calculate_block_size(block_df) / BLOCK_SIZE_LIMIT * 100:.1f}%")
    preview = [c for c in ["txid", "fee_rate", "rank_score", "size"] if c in block_df.columns]
    with st.expander(f"{title} — transaction list"):
        st.dataframe(block_df[preview].head(25), use_container_width=True, hide_index=True)


def render_simple_live_dashboard(
    ingest_result: dict,
    live_on: bool,
    build_miner_cb: Callable[[], None],
    build_ai_cb: Callable[[], None],
    optimize_cb: Callable[[], None],
) -> None:
    """Mempool table first, then manual block-build buttons."""
    st.markdown('<p class="hero-title">Live AI Mempool Intelligence</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-sub">Ingest live transactions, then build blocks on demand.</p>',
        unsafe_allow_html=True,
    )

    stats = ingest_result.get("mempool_stats", {})
    pool = ingest_result.get("featured_df", pd.DataFrame())
    pool_size = int(ingest_result.get("pool_size", len(pool)))
    network = int(stats.get("count", 0))
    batch_added = int(stats.get("batch_added", 0))
    updated = ingest_result.get("updated_at")
    ts = updated.strftime("%H:%M:%S UTC") if updated else "—"

    if live_on:
        st.markdown(f'<div class="live-indicator"><span class="live-dot"></span> Live · {ts}</div>', unsafe_allow_html=True)
    else:
        st.caption(f"Standby · last update {ts}")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Local AI pool", f"{pool_size:,}")
    with m2:
        metric_card("Global network mempool", f"{network:,}")
    with m3:
        metric_card("Added this poll", f"+{batch_added}")
    with m4:
        metric_card("Block limit", f"{BLOCK_SIZE_LIMIT:,} B")

    section_title("Mempool transactions")
    if pool.empty:
        st.info("No transactions yet. Enable **Live stream** or click **Refresh mempool**.")
        return

    display_cols = [c for c in MEMPOOL_PREVIEW_COLS if c in pool.columns]
    st.dataframe(
        pool[display_cols].sort_values("fee_rate", ascending=False),
        use_container_width=True,
        hide_index=True,
        height=360,
    )
    st.caption(f"Showing {len(pool):,} transactions in the local AI pool (sorted by fee rate).")

    if pool_size < MIN_REALISTIC_POOL_SIZE:
        st.warning(
            f"Pool has {pool_size:,} transactions — recommend {MIN_REALISTIC_POOL_SIZE:,}+ "
            "for meaningful block differences. Keep streaming to accumulate more."
        )

    section_title("Build blocks")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Build Miner Block", type="primary", use_container_width=True):
            build_miner_cb()
    with b2:
        if st.button("Build AI Block", type="primary", use_container_width=True):
            build_ai_cb()
    with b3:
        if st.button("Optimize Miner Block", type="primary", use_container_width=True):
            optimize_cb()

    section_title("Block results")
    tab_miner, tab_ai, tab_opt = st.tabs(["Miner block", "AI block", "Optimized block"])

    with tab_miner:
        _render_block_summary(st.session_state.get("miner_block"), "PoW Miner Block")
    with tab_ai:
        _render_block_summary(st.session_state.get("ai_block"), "AI Ranker Block")
    with tab_opt:
        _render_block_summary(st.session_state.get("optimized_block"), "Optimized Block")

    blocks = {
        "PoW Miner": st.session_state.get("miner_block"),
        "AI Ranker": st.session_state.get("ai_block"),
        "Optimized": st.session_state.get("optimized_block"),
    }
    built = {k: v for k, v in blocks.items() if v is not None and not v.empty}
    if len(built) >= 2:
        summaries = {}
        for name, bdf in built.items():
            score_col = "rank_score" if name != "PoW Miner" else "score"
            summaries[name] = summarize_block(bdf, block_name=name, score_col=score_col)
        section_title("Comparison")
        st.dataframe(compare_blocks(summaries), use_container_width=True, hide_index=True)
