"""Session-backed caches and invalidation for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any, Callable, Optional, TypeVar

import pandas as pd
import streamlit as st

from mempool_diagnostics import pool_dataframe_id

T = TypeVar("T")

_CACHE_KEYS = (
    "comparison_metrics",
    "_block_summaries",
    "_performance_bundle",
    "_plotly_figure_cache",
    "_mempool_feed_cache",
)


def ensure_dashboard_session_keys() -> None:
    if "dashboard_theme" not in st.session_state:
        st.session_state.dashboard_theme = "v8"
    if "snapshot" not in st.session_state:
        st.session_state.snapshot = None
    if "comparison_metrics" not in st.session_state:
        st.session_state.comparison_metrics = None
    if "_plotly_figure_cache" not in st.session_state:
        st.session_state._plotly_figure_cache = {}


def invalidate_block_caches() -> None:
    """Call after miner / AI / optimized block changes or snapshot clear."""
    for key in _CACHE_KEYS:
        st.session_state.pop(key, None)


def _block_fingerprint(session_key: str) -> str:
    rec = st.session_state.get(session_key)
    if not rec or rec.get("block_df") is None:
        return "none"
    df = rec["block_df"]
    if df.empty:
        return "empty"
    limit = rec.get("block_size_limit_used", "")
    return f"{len(df)}:{limit}:{pool_dataframe_id(df)}"


def metrics_cache_key() -> str:
    return "|".join(
        [
            str(st.session_state.get("frozen_snapshot_id")),
            str(st.session_state.get("block_size_bytes")),
            _block_fingerprint("miner_block"),
            _block_fingerprint("ai_block"),
            _block_fingerprint("optimized_block"),
        ]
    )


def get_cached_value(
    cache_attr: str,
    key: str,
    builder: Callable[[], T],
) -> T:
    """Generic session cache: rebuild only when key changes."""
    bundle = st.session_state.get(cache_attr)
    if isinstance(bundle, dict) and bundle.get("key") == key:
        return bundle["value"]
    value = builder()
    st.session_state[cache_attr] = {"key": key, "value": value}
    return value


def mempool_feed_cache_key(
    pool: pd.DataFrame,
    *,
    search: str,
    sort_by: str,
    sort_asc: bool,
    fee_min: Optional[float],
    row_limit: int,
) -> tuple:
    pid = pool_dataframe_id(pool) if not pool.empty else "empty"
    return (pid, search.strip().lower(), sort_by, sort_asc, fee_min, row_limit)


def get_mempool_feed_cached(
    pool: pd.DataFrame,
    builder: Callable[[], pd.DataFrame],
    *,
    cache_key: tuple,
) -> pd.DataFrame:
    store: dict = st.session_state.setdefault("_mempool_feed_cache", {})
    if cache_key in store:
        return store[cache_key]
    result = builder()
    store[cache_key] = result
    if len(store) > 32:
        store.clear()
    return result


def get_plotly_figure(
    figure_id: str,
    cache_key: str,
    builder: Callable[[], Any],
) -> Any:
    figures: dict = st.session_state.setdefault("_plotly_figure_cache", {})
    entry = figures.get(figure_id)
    if isinstance(entry, dict) and entry.get("key") == cache_key:
        return entry["fig"]
    fig = builder()
    figures[figure_id] = {"key": cache_key, "fig": fig}
    return fig
