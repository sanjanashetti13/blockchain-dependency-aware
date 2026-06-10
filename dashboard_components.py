"""Reusable dashboard UI components (Streamlit)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd
import streamlit as st

from dashboard_state import get_mempool_feed_cached, mempool_feed_cache_key
from dashboard_theme import render_status_chip, section_card
from config import MIN_REALISTIC_POOL_SIZE
from visualization import (
    efficiency_gauge_chart,
    inclusion_quality_radar_chart,
    performance_revenue_chart,
    performance_wait_chart,
)


def _truncate_txid(txid: str, left: int = 8, right: int = 6) -> str:
    s = str(txid)
    if len(s) <= left + right + 1:
        return s
    return f"{s[:left]}…{s[-right:]}"


def normalize_mempool_pool(pool: pd.DataFrame) -> pd.DataFrame:
    """Ensure display/scoring columns exist regardless of ingest mode."""
    if pool.empty:
        return pool

    work = pool.copy()
    if "txid" not in work.columns:
        for alt in ("hash", "tx_hash", "TXID", "txId"):
            if alt in work.columns:
                work["txid"] = work[alt].astype(str)
                break

    if "fee_rate" not in work.columns:
        fee = pd.to_numeric(work.get("fee"), errors="coerce")
        denom = pd.to_numeric(work.get("vsize"), errors="coerce")
        if denom is None or denom.isna().all():
            denom = pd.to_numeric(work.get("size"), errors="coerce")
        if fee is not None and denom is not None:
            safe_denom = denom.replace(0, pd.NA)
            work["fee_rate"] = fee / safe_denom
    else:
        work["fee_rate"] = pd.to_numeric(work["fee_rate"], errors="coerce")

    return work


def prepare_mempool_feed_df(
    pool: pd.DataFrame,
    *,
    search: str,
    sort_by: str,
    sort_asc: bool,
    fee_min: Optional[float],
    row_limit: int,
) -> pd.DataFrame:
    pool = normalize_mempool_pool(pool)
    if pool.empty:
        return pool

    view = pool.copy()
    if search.strip():
        q = search.strip().lower()
        if "txid" in view.columns:
            view = view[view["txid"].astype(str).str.lower().str.contains(q, na=False)]

    if fee_min is not None and "fee_rate" in view.columns:
        view = view[pd.to_numeric(view["fee_rate"], errors="coerce") >= fee_min]

    col_map = {
        "Fee Rate": "fee_rate",
        "Rank Score": "rank_score",
        "Predicted Wait": "predicted_waittime",
    }
    sort_col = col_map.get(sort_by, "fee_rate")
    if sort_col in view.columns:
        view = view.sort_values(sort_col, ascending=sort_asc, na_position="last")
    elif "fee_rate" in view.columns:
        view = view.sort_values("fee_rate", ascending=False)

    display = pd.DataFrame()
    if "txid" in view.columns:
        display["TX Hash"] = view["txid"].astype(str).map(_truncate_txid)
        display["_full_txid"] = view["txid"].astype(str)
    if "fee_rate" in view.columns:
        display["Fee Rate"] = pd.to_numeric(view["fee_rate"], errors="coerce").round(2)
    if "rank_score" in view.columns:
        display["Rank Score"] = pd.to_numeric(view["rank_score"], errors="coerce").round(4)
    elif "score" in view.columns:
        display["Rank Score"] = pd.to_numeric(view["score"], errors="coerce").round(4)
    wait_col = "predicted_waittime" if "predicted_waittime" in view.columns else "waittime"
    if wait_col in view.columns:
        display["Predicted Wait Time"] = pd.to_numeric(view[wait_col], errors="coerce").round(1)

    if display.empty and not view.empty:
        display["TX Hash"] = view.index.astype(str).map(lambda i: f"row-{i}")
        for col in view.columns[:3]:
            display[str(col)] = view[col]

    return display.head(row_limit)


def render_mempool_live_ticker(
    *,
    live_pending_count: int,
    frozen_n: int,
    has_frozen: bool,
    frozen_at: Optional[datetime],
    last_updated: Optional[datetime] = None,
) -> None:
    """Lightweight metrics row — safe inside a fast Streamlit fragment."""
    ts = frozen_at.strftime("%Y-%m-%d %H:%M:%S UTC") if frozen_at and has_frozen else "—"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Live pending", f"{live_pending_count:,}")
    m2.metric("Frozen snapshot", f"{frozen_n:,}" if has_frozen else "—")
    m3.metric("Feed", "Live")
    m4.metric("Frozen at", ts.split(" ")[1] if ts != "—" else "—")
    if last_updated is not None:
        age = max(0.0, (datetime.now(timezone.utc) - last_updated).total_seconds())
        st.caption(f"Live pool · last sync **{age:.0f}s** ago · count updates in background.")


def render_mempool_controls(
    *,
    has_frozen: bool,
) -> tuple[bool, bool]:
    b1, b2 = st.columns(2)
    with b1:
        freeze_clicked = st.button(
            "Freeze snapshot",
            use_container_width=True,
            key="btn_freeze_mempool",
        )
    with b2:
        clear_clicked = False
        if has_frozen:
            clear_clicked = st.button(
                "Clear frozen snapshot",
                use_container_width=True,
                key="btn_clear_frozen",
            )

    if not has_frozen:
        st.caption(
            "Live mempool auto-updates in the background. **Freeze snapshot** captures an immutable copy for block building."
        )
    else:
        st.caption(
            "Live mempool continues updating. Block construction uses the **frozen snapshot** only."
        )
    return freeze_clicked, clear_clicked


def render_mempool_transaction_table(
    *,
    pool: pd.DataFrame,
    live_pending_count: int,
    row_limit: int = 300,
    network_mempool_count: Optional[int] = None,
) -> None:
    """Search + transaction table — refresh on a slower cadence than the live ticker."""
    pool = normalize_mempool_pool(pool)
    pending_n = live_pending_count if live_pending_count > 0 else len(pool)

    if pool.empty:
        st.info("Waiting for mempool.space data — use **Refresh mempool** in the sidebar.")
        return

    st.markdown('<div class="bc-divider"></div>', unsafe_allow_html=True)

    fc1, fc2, fc3, fc4 = st.columns([2, 1, 1, 1])
    with fc1:
        search = st.text_input("Search", placeholder="Transaction hash…", key="mempool_tx_search")
    with fc2:
        sort_by = st.selectbox("Sort", ["Fee Rate", "Rank Score", "Predicted Wait"], key="mempool_sort_by")
    with fc3:
        sort_dir = st.selectbox("Order", ["Descending", "Ascending"], key="mempool_sort_dir")
    with fc4:
        fee_min = st.number_input("Min fee", min_value=0.0, value=0.0, step=1.0, key="mempool_fee_min")

    fee_threshold = fee_min if fee_min > 0 else None
    cache_key = mempool_feed_cache_key(
        pool,
        search=search,
        sort_by=sort_by,
        sort_asc=sort_dir == "Ascending",
        fee_min=fee_threshold,
        row_limit=row_limit,
    )
    feed = get_mempool_feed_cached(
        pool,
        lambda: prepare_mempool_feed_df(
            pool,
            search=search,
            sort_by=sort_by,
            sort_asc=sort_dir == "Ascending",
            fee_min=fee_threshold,
            row_limit=row_limit,
        ),
        cache_key=cache_key,
    )

    st.caption(f"{len(feed):,} of {pending_n:,} transactions shown")

    show_cols = [c for c in feed.columns if not c.startswith("_")]
    table_df = feed[show_cols].reset_index(drop=True)
    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        height=min(400, 35 * max(len(table_df), 1) + 38),
    )

    if network_mempool_count is not None:
        growth = (
            f" · target **{MIN_REALISTIC_POOL_SIZE:,}** for block building"
            if pending_n < MIN_REALISTIC_POOL_SIZE
            else ""
        )
        st.caption(
            f"Bitcoin network mempool: **{int(network_mempool_count):,}** pending · "
            f"Local rolling pool: **{pending_n:,}**"
            + growth
        )


def render_mempool_dashboard(
    *,
    pool: pd.DataFrame,
    live_pending_count: Optional[int] = None,
    frozen_n: int,
    has_frozen: bool,
    frozen_at: Optional[datetime],
    on_freeze: Callable[[], None],
    on_clear_frozen: Callable[[], None],
    row_limit: int = 300,
    network_mempool_count: Optional[int] = None,
    last_updated: Optional[datetime] = None,
) -> None:
    """Full mempool panel (non-fragment). Prefer split render_* calls for live UI."""
    pending_n = live_pending_count if live_pending_count is not None else len(pool)
    with section_card("Mempool"):
        render_mempool_live_ticker(
            live_pending_count=pending_n,
            frozen_n=frozen_n,
            has_frozen=has_frozen,
            frozen_at=frozen_at,
            last_updated=last_updated,
        )
        render_mempool_controls(has_frozen=has_frozen)
        render_mempool_transaction_table(
            pool=pool,
            live_pending_count=pending_n,
            row_limit=row_limit,
            network_mempool_count=network_mempool_count,
        )


def render_block_strategy_comparison_table(comparison_df: pd.DataFrame) -> None:
    """Side-by-side Miner / AI / Optimized metrics."""
    st.markdown("**Block comparison**")
    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
        height=min(320, 42 * max(len(comparison_df), 1) + 38),
    )


def queue_block_build(action: str) -> None:
    """Queue a block build for the next rerun (progress shows in Block Construction card)."""
    st.session_state["pending_block_build"] = action


def queue_miner_block() -> None:
    queue_block_build("miner")


def queue_ai_block() -> None:
    queue_block_build("ai")


def queue_optimized_block() -> None:
    queue_block_build("opt")


def render_block_workstation(
    *,
    comparison_df: pd.DataFrame,
    block_size_min: int,
    block_size_max: int,
    using_frozen: bool = False,
    frozen_tx_count: int = 0,
    miner_block_ready: bool = False,
    build_progress_fn=None,
) -> None:
    with section_card("Block Construction"):
        if using_frozen and frozen_tx_count > 0:
            render_status_chip(
                f"Frozen snapshot active — {frozen_tx_count:,} transactions ready for block building.",
                variant="success",
            )
        else:
            render_status_chip(
                "Load live transactions, then click Freeze snapshot in the Mempool panel before building blocks.",
                variant="info",
            )

        st.number_input(
            "Block size (bytes)",
            min_value=block_size_min,
            max_value=block_size_max,
            step=1000,
            key="block_size_bytes",
        )

        b1, b2, b3 = st.columns(3)
        build_disabled = not using_frozen or frozen_tx_count == 0
        with b1:
            st.button(
                "Build miner block",
                type="primary",
                use_container_width=True,
                key="btn_build_miner",
                disabled=build_disabled,
                on_click=queue_miner_block,
            )
        with b2:
            st.button(
                "Build AI block",
                type="primary",
                use_container_width=True,
                key="btn_build_ai",
                disabled=build_disabled,
                on_click=queue_ai_block,
            )
        with b3:
            st.button(
                "Build optimized block",
                type="primary",
                use_container_width=True,
                key="btn_build_opt",
                disabled=build_disabled or not miner_block_ready,
                on_click=queue_optimized_block,
            )

        if build_progress_fn is not None:
            build_progress_fn()

        render_block_strategy_comparison_table(comparison_df)


_PLOTLY_CONFIG = {"displayModeBar": False}


def render_performance_comparison(
    *,
    labels: list[str],
    revenues: list[float],
    waits: list[float],
    efficiency_best: float,
    radar_rows: list[dict],
) -> None:
    if not labels:
        return

    with section_card("Analytics"):
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                performance_revenue_chart(labels, revenues),
                use_container_width=True,
                config=_PLOTLY_CONFIG,
            )
        with c2:
            st.plotly_chart(
                performance_wait_chart(labels, waits),
                use_container_width=True,
                config=_PLOTLY_CONFIG,
            )

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                efficiency_gauge_chart(efficiency_best, title="Efficiency (best strategy)"),
                use_container_width=True,
                config=_PLOTLY_CONFIG,
            )
        with c4:
            st.plotly_chart(
                inclusion_quality_radar_chart(radar_rows, title="Inclusion quality"),
                use_container_width=True,
                config=_PLOTLY_CONFIG,
            )


def render_performance_comparison_cached(
    *,
    revenue_fig,
    wait_fig,
    gauge_fig,
    radar_fig,
) -> None:
    """Render pre-built Plotly figures (avoids rebuilding traces on every rerun)."""
    with section_card("Analytics"):
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(revenue_fig, use_container_width=True, config=_PLOTLY_CONFIG)
        with c2:
            st.plotly_chart(wait_fig, use_container_width=True, config=_PLOTLY_CONFIG)
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(gauge_fig, use_container_width=True, config=_PLOTLY_CONFIG)
        with c4:
            st.plotly_chart(radar_fig, use_container_width=True, config=_PLOTLY_CONFIG)


def render_block_details_panel(
    *,
    miner_block: Optional[dict],
    ai_block: Optional[dict],
    optimized_block: Optional[dict],
    render_block_fn: Callable,
) -> None:
    with section_card("Selected transactions"):
        tab1, tab2, tab3 = st.tabs(["Miner", "AI", "Optimized"])
        with tab1:
            render_block_fn(miner_block, "Miner")
        with tab2:
            render_block_fn(ai_block, "AI")
        with tab3:
            render_block_fn(optimized_block, "Optimized")
