"""Streamlit UI for AI-assisted pre-consensus block construction."""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from block_builder import build_ai_block, build_ai_block_economic_fallback, build_ai_block_from_miner_seed, build_miner_block, calculate_block_size
from block_economics import (
    build_economic_efficiency_reference,
    build_utility_reference,
    economic_efficiency_score_pct,
    optimizer_block_accepted,
    pct_change,
    utility_score_pct,
)
from ranker_diagnostics import (
    ai_gain_label,
    compute_ai_differentiation_pct,
    compute_ai_gain_pct,
    run_convergence_diagnostics,
    save_diagnostic_report,
)
from blockchain_simulator import SequentialBlockEngine
from config import (
    BLOCK_CONSTRAINED_FILL_TARGET,
    BLOCK_CONSTRAINED_MIN_LIMIT,
    BLOCK_SIZE_LIMIT,
    DEFAULT_USER_BLOCK_SIZE_BYTES,
    INITIAL_MEMPOOL_TRANSACTIONS,
    LIVE_FEATURE_DIAGNOSTICS,
    LIVE_MAX_ROLLING_TRANSACTIONS,
    LIVE_POLL_INTERVAL_SECONDS,
    LIVE_RECENT_TX_LIMIT,
    LIVE_BOOTSTRAP_POLL_LIMIT,
    LIVE_BACKGROUND_POLL_SECONDS,
    LIVE_ML_INGEST_INTERVAL_SECONDS,
    LIVE_TABLE_REFRESH_SECONDS,
    LIVE_UI_TICKER_SECONDS,
    MIN_REALISTIC_POOL_SIZE,
    AI_WARN_FILL_RETENTION,
    AI_WARN_INCENTIVE_RETENTION,
    AI_WARN_THROUGHPUT_RETENTION,
    AI_MIN_FILL_RETENTION,
    AI_MIN_INCENTIVE_RETENTION,
    MAX_LATENCY_MULTIPLIER,
    MINER_PROFIT_RETENTION_RATIO,
    MIN_FILL_RETENTION_RATIO,
    MIN_QUALITY_GAIN_FOR_DEGRADATION,
    MIN_USER_BLOCK_SIZE_BYTES,
    OPTIMIZER_MIN_FILL_RETENTION_RATIO,
    OPTIMIZER_MIN_INCENTIVE_RETENTION_RATIO,
    OPTIMIZER_MIN_THROUGHPUT_RETENTION_RATIO,
    MODEL_FEATURES,
    OPTIMIZER_MIN_MINER_OVERLAP_PCT,
    SEED_MEMPOOL_FROM_DATASET,
    TRAINING_REFERENCE_STATS_PATH,
    GROUPING_STRATEGY,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
)
from live_diagnostics import block_overlap_pct, normalize_strategy_score
from mempool_diagnostics import (
    full_strategy_diagnostics,
    ingest_stats_to_dict,
    pool_dataframe_id,
    pools_are_independent,
)
from live_background_poller import bind_poller, ensure_background_poller_running, set_streaming
from live_mempool import RollingMempoolState
from live_pipeline import (
    _align_scored_to_snapshot,
    load_inference_models,
    poll_live_mempool_only,
    run_fast_live_ingest,
    score_existing_snapshot,
)
from feature_engineering import generate_live_features
from models import apply_live_inference
from utils import ensure_utc, seconds_since, utc_now
from metrics import (
    build_efficiency_reference,
    efficiency_score_pct,
    summarize_block,
)
from optimizer import optimize_miner_with_ranker
from scoring import HybridScoreCalibrator
from dashboard_state import (
    ensure_dashboard_session_keys,
    get_cached_value,
    get_plotly_figure,
    invalidate_block_caches,
    metrics_cache_key,
)
from dashboard_theme import inject_dashboard_theme, render_hero, render_status_chip
from dashboard_components import (
    render_block_details_panel,
    render_block_workstation,
    render_mempool_controls,
    render_mempool_live_ticker,
    render_mempool_transaction_table,
    render_performance_comparison_cached,
    section_card,
)
from visualization import (
    efficiency_gauge_chart,
    inclusion_quality_radar_chart,
    performance_revenue_chart,
    performance_wait_chart,
)

st.set_page_config(
    page_title="AI-Assisted Pre-Consensus Block Construction",
    page_icon="⛓️",
    layout="wide",
)

LIVE_TABLE_PREVIEW_ROWS = 300


@st.cache_resource(show_spinner=False)
def _load_inference_models_cached():
    """Load XGB models once per server process (not per rerun)."""
    return load_inference_models()


def _init_session_state() -> None:
    defaults = {
        "snapshot": None,
        "comparison_metrics": None,
        "dashboard_theme": "v8",
        "live_streaming": True,
        "use_frozen_snapshot": False,
        "live_state": None,
        "live_result": None,
        "live_poll_interval": LIVE_BACKGROUND_POLL_SECONDS,
        "last_live_ingest_ts": None,
        "last_ml_ingest_ts": None,
        "last_live_feature_ts": None,
        "live_history": [],
        "regressor": None,
        "ranker": None,
        "hybrid_rank_weight": 0.5,
        "hybrid_fee_weight": 0.3,
        "hybrid_eff_weight": 0.2,
        "hybrid_latency_weight": 0.0,
        "hybrid_calibrator": HybridScoreCalibrator.load_or_none(),
        "frozen_mempool": None,
        "frozen_at": None,
        "frozen_snapshot_id": None,
        "frozen_pool_object_id": None,
        "live_pool_object_id": None,
        "freeze_notice": None,
        "freeze_scoring_pending": False,
        "ui_notice": None,
        "miner_block": None,
        "ai_block": None,
        "optimized_block": None,
        "miner_optimized_comparison": None,
        "ai_vs_miner_comparison": None,
        "ai_build_meta": None,
        "ai_explainability": None,
        "ranker_diagnostic_report": None,
        "optimizer_build_meta": {},
        "feature_diagnostics": {},
        "mempool_seeded": False,
        "block_size_bytes": DEFAULT_USER_BLOCK_SIZE_BYTES,
        "debug_mode": False,
        "pending_block_build": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    ensure_dashboard_session_keys()


def _hybrid_policy():
    """Use config economics-first weights (not legacy session overrides)."""
    calibrator = st.session_state.get("hybrid_calibrator")
    if calibrator is None:
        calibrator = HybridScoreCalibrator.load_or_none()
        st.session_state.hybrid_calibrator = calibrator
    return (
        HYBRID_RANK_WEIGHT,
        HYBRID_FEE_WEIGHT,
        HYBRID_EFFICIENCY_WEIGHT,
        HYBRID_LATENCY_WEIGHT,
        calibrator,
    )


def _reset_stale_dataset_session() -> None:
    """Clear a prior 1M dataset seed when running live-only mode."""
    if SEED_MEMPOOL_FROM_DATASET:
        return
    prior = st.session_state.get("live_result") or {}
    if not prior.get("seeded_from_dataset"):
        return
    st.session_state.live_state = None
    st.session_state.live_result = None
    st.session_state.last_live_ingest_ts = None
    st.session_state.last_live_feature_ts = None
    st.session_state.live_history = []
    st.session_state.mempool_seeded = False


def _ensure_initial_mempool_seed() -> None:
    """Live-only mode: no dataset preload; mempool fills from mempool.space."""
    if st.session_state.get("mempool_seeded") and _live_pool_for_display().shape[0] > 0:
        return
    if st.session_state.get("mempool_seeded") and st.session_state.live_result is None:
        st.session_state.mempool_seeded = False
    if SEED_MEMPOOL_FROM_DATASET:
        from live_pipeline import seed_initial_mempool_from_dataset

        try:
            with st.spinner(
                f"Loading initial mempool ({INITIAL_MEMPOOL_TRANSACTIONS:,} transactions from dataset)…"
            ):
                result = seed_initial_mempool_from_dataset(
                    st.session_state.regressor,
                    st.session_state.ranker,
                )
            _apply_ingest_result(result)
            st.session_state.last_live_feature_ts = ensure_utc(result.get("last_feature_ts"))
        except Exception as exc:
            st.error(f"Initial mempool seed failed: {exc}")
            st.session_state.mempool_seeded = False
            return
    elif st.session_state.live_streaming:
        try:
            _ensure_background_poller()
            _run_live_ingest(poll_only=True, bootstrap=False)
        except Exception as exc:
            st.session_state.live_ingest_error = str(exc)
    st.session_state.mempool_seeded = True


def _bootstrap_models() -> bool:
    if st.session_state.regressor is not None and st.session_state.ranker is not None:
        return True
    try:
        regressor, ranker = _load_inference_models_cached()
    except FileNotFoundError:
        return False
    st.session_state.regressor = regressor
    st.session_state.ranker = ranker
    return True


def _append_live_history(result: dict) -> None:
    stats = result.get("mempool_stats", {})
    pool = result.get("featured_df", pd.DataFrame())
    st.session_state.live_history.append(
        {
            "ts": result.get("updated_at"),
            "pool_size": len(pool),
            "batch_added": int(stats.get("batch_added", 0)),
        }
    )
    st.session_state.live_history = st.session_state.live_history[-80:]


def _apply_ingest_result(result: dict) -> None:
    st.session_state.live_state = result["state"]
    st.session_state.live_result = result
    st.session_state.last_live_ingest_ts = ensure_utc(result.get("updated_at")) or utc_now()
    if result.get("last_feature_ts") is not None:
        st.session_state.last_live_feature_ts = ensure_utc(result["last_feature_ts"])
    if result.get("feature_diagnostics") is not None:
        st.session_state.feature_diagnostics = result.get("feature_diagnostics") or {}
    stats = result.get("mempool_stats") or {}
    st.session_state.last_ingest_diagnostics = ingest_stats_to_dict(stats)
    pool = result.get("featured_df")
    if isinstance(pool, pd.DataFrame):
        st.session_state.live_pool_object_id = pool_dataframe_id(pool)
    _append_live_history(result)


def _run_live_ingest(*, poll_only: bool = False, bootstrap: bool = False) -> None:
    state = st.session_state.live_state
    poll_limit = LIVE_BOOTSTRAP_POLL_LIMIT if bootstrap else LIVE_RECENT_TX_LIMIT
    if poll_only:
        result = poll_live_mempool_only(
            state=state,
            poll_limit=poll_limit,
            bootstrap_mode=bootstrap,
        )
        prior = st.session_state.live_result or {}
        cached = prior.get("featured_df")
        snap = result.get("featured_df")
        if isinstance(cached, pd.DataFrame) and isinstance(snap, pd.DataFrame) and not snap.empty:
            result["featured_df"] = _align_scored_to_snapshot(snap, cached)
        _apply_ingest_result(result)
        return

    try:
        prior = st.session_state.live_result or {}
        cached = prior.get("featured_df")
        result = run_fast_live_ingest(
            state=state,
            regressor=st.session_state.regressor,
            ranker=st.session_state.ranker,
            poll_limit=LIVE_RECENT_TX_LIMIT,
            last_feature_ts=st.session_state.last_live_feature_ts,
            cached_scored=cached if isinstance(cached, pd.DataFrame) else None,
            previous_feature_diagnostics=st.session_state.feature_diagnostics,
        )
        result["poll_only"] = False
        featured = result.get("featured_df")
        if not isinstance(featured, pd.DataFrame) or featured.empty:
            rolling = result.get("state") or state
            if rolling is not None and rolling.transaction_count() > 0:
                result = poll_live_mempool_only(state=rolling, poll_limit=LIVE_RECENT_TX_LIMIT)
                result["poll_only"] = True
        _apply_ingest_result(result)
    except Exception as exc:
        fallback = poll_live_mempool_only(state=state, poll_limit=LIVE_RECENT_TX_LIMIT)
        _apply_ingest_result(fallback)
        st.session_state.live_ingest_warning = (
            f"ML scoring skipped ({exc}). Showing raw mempool transactions."
        )


def _has_frozen_snapshot() -> bool:
    """True when an immutable frozen snapshot exists for block construction."""
    frozen = st.session_state.get("frozen_mempool")
    return frozen is not None and not frozen.empty


def _using_frozen_snapshot() -> bool:
    """Alias kept for compatibility — frozen snapshot exists."""
    return _has_frozen_snapshot()


def _ensure_background_poller() -> None:
    """Start daemon API polling against the session rolling state (non-blocking UI)."""
    if st.session_state.live_state is None:
        st.session_state.live_state = RollingMempoolState()
    bind_poller(
        state=st.session_state.live_state,
        streaming=bool(st.session_state.get("live_streaming", True)),
    )
    ensure_background_poller_running(interval=LIVE_BACKGROUND_POLL_SECONDS)


def _sync_live_pool_for_display() -> None:
    """Main-thread sync of featured_df from rolling state — no network calls."""
    state = st.session_state.get("live_state")
    if state is None or state.transaction_count() == 0:
        return
    snapshot = state.snapshot()
    prior = st.session_state.live_result or {}
    cached = prior.get("featured_df")
    if isinstance(cached, pd.DataFrame) and not cached.empty:
        featured = _align_scored_to_snapshot(snapshot, cached)
    else:
        featured = snapshot
    stats = dict(prior.get("mempool_stats") or {})
    stats["rolling_count"] = state.transaction_count()
    if state.last_ingest_stats:
        stats.update(state.last_ingest_stats)
    now = utc_now()
    st.session_state.live_result = {
        **prior,
        "state": state,
        "featured_df": featured,
        "pool_size": len(snapshot),
        "updated_at": now,
        "mempool_stats": stats,
    }
    st.session_state.last_live_ingest_ts = now
    st.session_state.live_pool_object_id = pool_dataframe_id(featured)
    st.session_state.last_ingest_diagnostics = ingest_stats_to_dict(stats)


def _maybe_run_ml_ingest_main_thread() -> None:
    """Heavy ML scoring — runs rarely on main thread, not during ticker refresh."""
    if not st.session_state.live_streaming:
        return
    state = st.session_state.live_state
    pool_n = state.transaction_count() if state is not None else 0
    if pool_n < MIN_REALISTIC_POOL_SIZE:
        return
    last_ml = ensure_utc(st.session_state.get("last_ml_ingest_ts"))
    if last_ml is not None and seconds_since(last_ml) < LIVE_ML_INGEST_INTERVAL_SECONDS:
        return
    try:
        prior = st.session_state.live_result or {}
        snapshot = state.snapshot() if state is not None else pd.DataFrame()
        cached = prior.get("featured_df")
        stats = prior.get("mempool_stats") or {}
        result = score_existing_snapshot(
            snapshot,
            state=state,
            regressor=st.session_state.regressor,
            ranker=st.session_state.ranker,
            last_feature_ts=st.session_state.last_live_feature_ts,
            cached_scored=cached if isinstance(cached, pd.DataFrame) else None,
            previous_feature_diagnostics=st.session_state.feature_diagnostics,
            mempool_stats=stats,
        )
        result["poll_only"] = False
        _apply_ingest_result(result)
        st.session_state.last_ml_ingest_ts = utc_now()
    except Exception as exc:
        st.session_state.live_ingest_warning = str(exc)


def _maybe_run_live_ingest() -> None:
    """Legacy hook — background poller handles API ticks; sync display only."""
    _ensure_background_poller()
    set_streaming(bool(st.session_state.get("live_streaming", True)))
    if st.session_state.pop("mempool_force_bootstrap", False):
        try:
            _run_live_ingest(poll_only=True, bootstrap=True)
        except Exception as exc:
            st.session_state.live_ingest_error = str(exc)
    else:
        _sync_live_pool_for_display()


def _live_pending_count() -> int:
    """Authoritative live pool size from rolling state (not stale featured_df)."""
    state = st.session_state.get("live_state")
    if state is not None:
        n = state.transaction_count()
        if n > 0:
            return n
    stats = (st.session_state.live_result or {}).get("mempool_stats") or {}
    rolling = stats.get("rolling_count")
    if rolling is not None:
        return int(rolling)
    pool = _live_pool_for_display()
    return len(pool)


def _live_pool_for_display() -> pd.DataFrame:
    """Always return the live rolling pool — never the frozen snapshot."""
    result = st.session_state.live_result or {}
    live_pool = result.get("featured_df", pd.DataFrame())
    state = st.session_state.get("live_state")

    if state is not None and state.transaction_count() > 0:
        snapshot = state.snapshot()
        if not snapshot.empty:
            if isinstance(live_pool, pd.DataFrame) and not live_pool.empty:
                if len(live_pool) != len(snapshot):
                    return _align_scored_to_snapshot(snapshot, live_pool)
                return live_pool.copy()
            return snapshot.copy()

    if isinstance(live_pool, pd.DataFrame) and not live_pool.empty:
        return live_pool.copy()
    return pd.DataFrame()


def _pool_has_build_scores(pool: pd.DataFrame) -> bool:
    if pool.empty:
        return False
    for col in ("rank_score", "predicted_waittime", "fee_rate"):
        if col not in pool.columns:
            return False
        if pool[col].notna().sum() < max(3, int(0.05 * len(pool))):
            return False
    return True


def _frozen_snapshot_count() -> int:
    frozen = st.session_state.get("frozen_mempool")
    if frozen is not None and not frozen.empty:
        return len(frozen)
    notice = st.session_state.get("freeze_notice") or {}
    return int(notice.get("tx_count") or 0)


def _snapshot_for_freeze() -> pd.DataFrame:
    """Authoritative pool for freeze — rolling state snapshot + merged scores."""
    state = st.session_state.get("live_state")
    if state is not None and state.transaction_count() > 0:
        live = state.snapshot()
    else:
        live = _live_pool_for_display()
    if live.empty:
        return live
    result = st.session_state.live_result or {}
    featured = result.get("featured_df")
    if isinstance(featured, pd.DataFrame) and not featured.empty and "txid" in live.columns:
        live = _align_scored_to_snapshot(live, featured)
    return live


def _live_pool_for_freeze() -> pd.DataFrame:
    """Fast path: reuse already-scored featured_df when it matches rolling state."""
    return _snapshot_for_freeze()


def _on_blocks_or_snapshot_changed() -> None:
    invalidate_block_caches()


def _apply_frozen_snapshot(frozen: pd.DataFrame) -> None:
    st.session_state.frozen_mempool = frozen
    st.session_state.snapshot = frozen
    st.session_state.frozen_at = datetime.now(timezone.utc)
    st.session_state.frozen_snapshot_id = str(uuid.uuid4())
    st.session_state.frozen_pool_object_id = pool_dataframe_id(frozen)
    st.session_state.use_frozen_snapshot = True
    st.session_state.miner_block = None
    st.session_state.ai_block = None
    st.session_state.optimized_block = None
    st.session_state.miner_optimized_comparison = None
    st.session_state.ai_vs_miner_comparison = None
    st.session_state.freeze_notice = {"tx_count": len(frozen)}
    st.session_state.ui_notice = None
    _on_blocks_or_snapshot_changed()


def _maybe_finalize_freeze_metadata() -> None:
    """Finish optional ML scoring on frozen pool (background, not on freeze click)."""
    frozen = st.session_state.get("frozen_mempool")
    if frozen is None or frozen.empty:
        st.session_state.freeze_scoring_pending = False
        return

    if st.session_state.get("freeze_scoring_pending") and not _pool_has_build_scores(frozen):
        try:
            scored = _ensure_pool_scored_for_building(frozen.copy(deep=True))
            if not scored.empty and len(scored) >= max(1, int(0.8 * len(frozen))):
                st.session_state.frozen_mempool = scored
                st.session_state.freeze_scoring_pending = False
                notice = st.session_state.get("freeze_notice") or {}
                notice["tx_count"] = len(scored)
                st.session_state.freeze_notice = notice
        except Exception:
            pass


def _clear_frozen_snapshot() -> None:
    """Discard frozen snapshot; live mempool keeps updating."""
    st.session_state.frozen_mempool = None
    st.session_state.snapshot = None
    st.session_state.frozen_at = None
    st.session_state.frozen_snapshot_id = None
    st.session_state.frozen_pool_object_id = None
    st.session_state.use_frozen_snapshot = False
    st.session_state.freeze_notice = None
    st.session_state.freeze_scoring_pending = False
    st.session_state.miner_block = None
    st.session_state.ai_block = None
    st.session_state.optimized_block = None
    st.session_state.miner_optimized_comparison = None
    st.session_state.ai_vs_miner_comparison = None
    _on_blocks_or_snapshot_changed()


def _resume_live_feed() -> None:
    _clear_frozen_snapshot()
    st.session_state.last_live_ingest_ts = None


def _on_freeze_mempool() -> None:
    """Capture immutable snapshot from rolling live state."""
    live = _snapshot_for_freeze()
    if live.empty:
        st.session_state.ui_notice = (
            "warn",
            "No live mempool data to freeze yet. Wait for transactions to load.",
        )
        return
    frozen = live.copy(deep=True)
    _apply_frozen_snapshot(frozen)
    st.session_state.freeze_scoring_pending = not _pool_has_build_scores(frozen)
    if st.session_state.freeze_scoring_pending:
        try:
            scored = _ensure_pool_scored_for_building(frozen.copy(deep=True))
            if not scored.empty and len(scored) >= max(1, int(0.8 * len(frozen))):
                st.session_state.frozen_mempool = scored
                st.session_state.freeze_scoring_pending = False
                notice = st.session_state.get("freeze_notice") or {}
                notice["tx_count"] = len(scored)
                st.session_state.freeze_notice = notice
        except Exception as exc:
            st.session_state.ui_notice = ("warn", f"Snapshot frozen; scoring deferred ({exc}).")


def _maybe_complete_freeze_scoring() -> None:
    _maybe_finalize_freeze_metadata()


def _block_record_ready(rec: Optional[dict]) -> bool:
    return rec is not None and rec.get("block_df") is not None and not rec["block_df"].empty


_BLOCK_BUILD_UI: dict[str, dict] = {
    "miner": {
        "title": "Building PoW miner block…",
        "complete": "Miner block ready",
        "steps": [
            "Validating frozen snapshot and fee scores…",
            "Applying block size limit…",
            "Sorting transactions by fee rate (descending)…",
            "Greedy fill to byte budget…",
            "Saving block metrics…",
        ],
    },
    "ai": {
        "title": "Building AI block…",
        "complete": "AI block ready",
        "steps": [
            "Validating frozen snapshot and ML scores…",
            "Computing hybrid final scores (rank + fee + efficiency)…",
            "Applying fee-floor filter…",
            "Ranking candidates with XGBRanker…",
            "Greedy fill and miner baseline check…",
        ],
    },
    "opt": {
        "title": "Optimizing miner block…",
        "complete": "Optimized block ready",
        "steps": [
            "Loading miner block baseline…",
            "Scoring in-block transactions with hybrid model…",
            "Trying remove-and-refill candidates…",
            "Evaluating miner-preservation constraints…",
            "Selecting best optimized block…",
        ],
    },
}


def _execute_pending_block_build_if_any() -> None:
    """Run queued block build with in-card st.status + progress (build logic unchanged)."""
    action = st.session_state.get("pending_block_build")
    if not action:
        return

    spec = _BLOCK_BUILD_UI.get(str(action))
    if spec is None:
        st.session_state.pending_block_build = None
        return

    frozen_n = _frozen_snapshot_count()
    block_limit = int(st.session_state.get("block_size_bytes") or DEFAULT_USER_BLOCK_SIZE_BYTES)
    st.caption(
        f"Building with **{frozen_n:,}** frozen transactions · "
        f"limit **{block_limit:,}** bytes"
    )

    final_state = "complete"
    final_label = spec["complete"]

    with st.status(spec["title"], expanded=True) as status:
        progress = st.progress(0.05, text="Initializing…")
        log_slot = st.empty()
        shown: list[str] = []
        steps = spec["steps"]
        total = len(steps)

        for idx, step in enumerate(steps[:-1]):
            shown.append(f"**Step {idx + 1}/{total}** — {step}")
            log_slot.markdown("\n\n".join(shown))
            progress.progress(0.1 + (0.5 * (idx + 1) / total), text=step)

        last_step = steps[-1]
        shown.append(f"**Step {total}/{total}** — {last_step}")
        log_slot.markdown("\n\n".join(shown))
        progress.progress(0.85, text=f"{last_step} (working…)")

        try:
            if action == "miner":
                _build_single_block("miner")
            elif action == "ai":
                _build_single_block("ai")
            elif action == "opt":
                _optimize_miner_block()
            else:
                raise ValueError(f"Unknown build action: {action}")
        except Exception as exc:
            final_state = "error"
            final_label = f"Build failed: {exc}"
            shown.append(f"**Error** — {exc}")
            log_slot.markdown("\n\n".join(shown))
        else:
            progress.progress(1.0, text=spec["complete"])
            log_slot.markdown("\n\n".join(shown) + f"\n\n**{spec['complete']}**")

        status.update(label=final_label, state=final_state, expanded=(final_state == "error"))

    st.session_state.pending_block_build = None


def _render_dashboard_header() -> None:
    render_hero("AI-Assisted Pre-Consensus Block Construction")


def _build_block_comparison_df() -> pd.DataFrame:
    """Comparison table rows for Miner / AI / Optimized blocks."""
    miner_rec = st.session_state.get("miner_block")
    ai_rec = st.session_state.get("ai_block")
    opt_rec = st.session_state.get("optimized_block")

    def cell(rec: Optional[dict], label: str, key: str, fmt: str = "raw") -> str:
        if not _block_record_ready(rec):
            return "—"
        val = _summary_for_record(rec, label).get(key)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "—"
        if fmt == "int":
            return f"{int(val):,}"
        if fmt == "pct":
            return f"{float(val):.1f}%"
        if fmt == "money":
            return f"{float(val):,.2f}"
        if fmt == "bytes":
            return f"{float(val):,.0f}"
        if fmt == "sec":
            return f"{float(val):.1f}s"
        return str(val)

    def gain_vs_miner() -> str:
        if not _block_record_ready(miner_rec) or not _block_record_ready(opt_rec):
            return "—"
        m = _summary_for_record(miner_rec, "MINER")["miner_incentive"]
        o = _summary_for_record(opt_rec, "OPTIMIZED")["miner_incentive"]
        return f"{pct_change(o, m):+.2f}%"

    specs = [
        ("Transactions", "tx_count", "int"),
        ("Block size (bytes)", "total_size", "bytes"),
        ("Fill %", "fill_pct", "pct"),
        ("Miner incentive", "miner_incentive", "money"),
        ("Avg predicted wait", "avg_latency", "sec"),
        ("Efficiency score", "efficiency_score_pct", "pct"),
    ]
    rows = []
    for metric, key, fmt in specs:
        rows.append(
            {
                "Metric": metric,
                "Miner": cell(miner_rec, "MINER", key, fmt),
                "AI": cell(ai_rec, "AI", key, fmt),
                "Optimized": cell(opt_rec, "OPTIMIZED", key, fmt),
            }
        )
    rows.append(
        {
            "Metric": "Incentive vs miner",
            "Miner": "—",
            "AI": (
                f"{pct_change(_summary_for_record(ai_rec, 'AI')['miner_incentive'], _summary_for_record(miner_rec, 'MINER')['miner_incentive']):+.2f}%"
                if _block_record_ready(miner_rec) and _block_record_ready(ai_rec)
                else "—"
            ),
            "Optimized": gain_vs_miner(),
        }
    )
    return pd.DataFrame(rows)


def _cached_block_comparison_df() -> pd.DataFrame:
    key = metrics_cache_key()
    return get_cached_value(
        "comparison_metrics",
        key,
        _build_block_comparison_df,
    )


def _cached_performance_bundle() -> tuple[list[str], list[float], list[float], float, list[dict]]:
    key = metrics_cache_key()

    def _build():
        return _performance_comparison_data()

    return get_cached_value("_performance_bundle", key, _build)


def _performance_comparison_data() -> tuple[list[str], list[float], list[float], float, list[dict]]:
    labels: list[str] = []
    revenues: list[float] = []
    waits: list[float] = []
    radar_rows: list[dict] = []
    best_eff = 0.0

    for name, key, lbl in (
        ("Miner", "miner_block", "MINER"),
        ("AI", "ai_block", "AI"),
        ("Optimized", "optimized_block", "OPTIMIZED"),
    ):
        rec = st.session_state.get(key)
        if not _block_record_ready(rec):
            continue
        summary = _summary_for_record(rec, lbl)
        labels.append(name)
        revenues.append(float(summary["miner_incentive"]))
        waits.append(float(summary["avg_latency"] or 0.0))
        best_eff = max(best_eff, float(summary["efficiency_score_pct"]))
        lat = float(summary["avg_latency"] or 0.0)
        latency_score = max(0.0, 100.0 - min(100.0, lat))
        radar_rows.append(
            {
                "block_name": name,
                "fill_pct": float(summary["fill_pct"]),
                "miner_incentive": float(summary["miner_incentive"]),
                "throughput": float(summary["throughput"]),
                "latency_score": latency_score,
                "efficiency_score_pct": float(summary["efficiency_score_pct"]),
            }
        )

    return labels, revenues, waits, best_eff, radar_rows


def _refresh_mempool() -> None:
    st.session_state.last_live_ingest_ts = None
    st.session_state.live_ingest_warning = None
    st.session_state.live_ingest_error = None
    st.session_state.mempool_force_bootstrap = True


def _live_mempool_ticker_body() -> None:
    """Sync pool from rolling state + optional ML scoring (gated); no filter widgets."""
    _ensure_background_poller()
    set_streaming(bool(st.session_state.get("live_streaming", True)))
    if st.session_state.pop("mempool_force_bootstrap", False):
        try:
            _run_live_ingest(poll_only=True, bootstrap=True)
        except Exception as exc:
            st.session_state.live_ingest_error = str(exc)
    _sync_live_pool_for_display()
    if st.session_state.get("freeze_scoring_pending"):
        _maybe_complete_freeze_scoring()
    elif st.session_state.live_streaming:
        _maybe_run_ml_ingest_main_thread()
    using_frozen = _using_frozen_snapshot()
    frozen_n = _frozen_snapshot_count()
    state = st.session_state.get("live_state")
    last_ts = None
    if state is not None and state.last_updated is not None:
        last_ts = ensure_utc(state.last_updated)
    if last_ts is None:
        last_ts = ensure_utc(st.session_state.get("last_live_ingest_ts"))
    render_mempool_live_ticker(
        live_pending_count=_live_pending_count(),
        frozen_n=frozen_n,
        has_frozen=using_frozen,
        frozen_at=st.session_state.frozen_at,
        last_updated=last_ts,
    )


def _mempool_table_display_body() -> None:
    """Fee/search/sort filters + table only — no sync, no ML, no API."""
    pool = _live_pool_for_display()
    stats = (st.session_state.live_result or {}).get("mempool_stats") or {}
    network_n = stats.get("count")
    render_mempool_transaction_table(
        pool=pool,
        live_pending_count=_live_pending_count(),
        row_limit=LIVE_TABLE_PREVIEW_ROWS,
        network_mempool_count=int(network_n) if network_n else None,
    )


if hasattr(st, "fragment"):
    _live_mempool_ticker = st.fragment(run_every=timedelta(seconds=LIVE_UI_TICKER_SECONDS))(
        _live_mempool_ticker_body
    )
    # Filter widgets rerun only this fragment (not the full page).
    _mempool_table_display = st.fragment(_mempool_table_display_body)
else:
    _live_mempool_ticker = _live_mempool_ticker_body
    _mempool_table_display = _mempool_table_display_body


def _render_ui_notices() -> None:
    notice = st.session_state.pop("ui_notice", None)
    if notice:
        variant, msg = notice if isinstance(notice, tuple) else ("info", str(notice))
        render_status_chip(msg, variant=variant)
    freeze = st.session_state.get("freeze_notice")
    if freeze and isinstance(freeze, dict):
        pending = st.session_state.get("freeze_scoring_pending")
        extra = " · scoring in background…" if pending else " · live pool continues updating"
        render_status_chip(
            f"Frozen snapshot: {freeze['tx_count']:,} transactions{extra}",
            variant="success",
        )


def _render_live_mempool_module() -> None:
    err = st.session_state.pop("live_ingest_error", None)
    if err:
        render_status_chip(f"Live ingest failed: {err}", variant="error")
    warn = st.session_state.pop("live_ingest_warning", None)
    if warn:
        render_status_chip(warn, variant="warn")

    using_frozen = _using_frozen_snapshot()
    with section_card("Mempool"):
        _render_ui_notices()
        freeze_click, clear_click = render_mempool_controls(has_frozen=using_frozen)
        if freeze_click:
            _on_freeze_mempool()
        if clear_click:
            _clear_frozen_snapshot()
        _live_mempool_ticker()
        _mempool_table_display()
    if st.session_state.get("debug_mode"):
        _render_mempool_debug_expander()


def _render_block_builder_module() -> None:
    using_frozen = _has_frozen_snapshot()
    frozen_n = _frozen_snapshot_count()
    render_block_workstation(
        comparison_df=_cached_block_comparison_df(),
        block_size_min=MIN_USER_BLOCK_SIZE_BYTES,
        block_size_max=BLOCK_SIZE_LIMIT,
        using_frozen=using_frozen,
        frozen_tx_count=frozen_n,
        miner_block_ready=_block_record_ready(st.session_state.get("miner_block")),
        build_progress_fn=_execute_pending_block_build_if_any,
    )

    if any(
        _block_record_ready(st.session_state.get(k))
        for k in ("miner_block", "ai_block", "optimized_block")
    ):
        render_block_details_panel(
            miner_block=st.session_state.get("miner_block"),
            ai_block=st.session_state.get("ai_block"),
            optimized_block=st.session_state.get("optimized_block"),
            render_block_fn=_render_single_block,
        )


def _render_comparison_module() -> None:
    labels, revenues, waits, best_eff, radar_rows = _cached_performance_bundle()
    if len(labels) < 2:
        return
    chart_key = metrics_cache_key()
    revenue_fig = get_plotly_figure(
        "perf_revenue",
        chart_key,
        lambda: performance_revenue_chart(labels, revenues),
    )
    wait_fig = get_plotly_figure(
        "perf_wait",
        chart_key,
        lambda: performance_wait_chart(labels, waits),
    )
    gauge_fig = get_plotly_figure(
        "perf_efficiency",
        chart_key,
        lambda: efficiency_gauge_chart(best_eff, title="Efficiency (best strategy)"),
    )
    radar_fig = get_plotly_figure(
        "perf_radar",
        chart_key,
        lambda: inclusion_quality_radar_chart(radar_rows, title="Inclusion quality"),
    )
    render_performance_comparison_cached(
        revenue_fig=revenue_fig,
        wait_fig=wait_fig,
        gauge_fig=gauge_fig,
        radar_fig=radar_fig,
    )


def _freeze_current_mempool() -> None:
    """Programmatic freeze (same as button callback)."""
    _on_freeze_mempool()


def _kpi_refs_for_built_blocks() -> tuple[Optional[dict], Optional[dict], Optional[dict]]:
    partials: list[dict] = []
    for label, key in (
        ("MINER", "miner_block"),
        ("AI", "ai_block"),
        ("OPTIMIZED", "optimized_block"),
    ):
        rec = st.session_state.get(key)
        if rec and rec.get("block_df") is not None and not rec["block_df"].empty:
            partials.append(_block_summary_row(rec, label, refs=None))
    if not partials:
        return None, None, None
    return (
        build_efficiency_reference(partials),
        build_economic_efficiency_reference(partials),
        build_utility_reference(partials),
    )


def _efficiency_ref_for_built_blocks() -> Optional[dict]:
    eff_ref, _, _ = _kpi_refs_for_built_blocks()
    return eff_ref


def _summary_for_record(block_record: dict, label: str) -> dict:
    eff_ref, econ_ref, util_ref = _kpi_refs_for_built_blocks()
    return _block_summary_row(block_record, label, refs=(eff_ref, econ_ref, util_ref))


def _block_summary_row(
    block_record: dict,
    strategy_label: str,
    refs: Optional[tuple[Optional[dict], Optional[dict], Optional[dict]]] = None,
) -> dict:
    block_df = block_record["block_df"]
    limit_used = int(block_record.get("block_size_limit_used") or BLOCK_SIZE_LIMIT)
    quality = None
    if "final_score" in block_df.columns:
        quality = float(normalize_strategy_score(block_df["final_score"]).mean())
    elif "rank_score" in block_df.columns:
        quality = float(normalize_strategy_score(block_df["rank_score"]).mean())
    metrics = summarize_block(
        block_df,
        block_name=f"{strategy_label} Block",
        score_col="rank_score" if "rank_score" in block_df.columns else "score",
    )
    total_size = float(block_record.get("total_size") or calculate_block_size(block_df))
    summary = {
        "strategy": strategy_label,
        "tx_count": int(block_record.get("tx_count") or len(block_df)),
        "total_size": total_size,
        "avg_fee_rate": float(block_record.get("avg_fee_rate") or 0.0),
        "avg_latency": float(block_record.get("avg_latency") or 0.0),
        "fill_pct": (total_size / limit_used) * 100.0 if limit_used else 0.0,
        "block_limit_bytes": limit_used,
        "throughput": int(metrics["throughput"]),
        "throughput_density": float(int(metrics["throughput"]) / max(1.0, total_size)),
        "miner_incentive": float(metrics["miner_incentive"]),
        "fee_density": float(float(metrics["miner_incentive"]) / max(1.0, total_size)),
        "fill_efficiency": float((total_size / max(1, limit_used)) * 100.0),
        "fairness": float(metrics.get("fairness", 0.0) or 0.0),
        "optimization_quality": quality,
        "quality_score_pct": _quality_score_pct(block_df, limit_used),
    }
    eff_ref, econ_ref, util_ref = refs if refs else (None, None, None)
    if eff_ref is None:
        eff_ref = build_efficiency_reference([summary])
    if econ_ref is None:
        econ_ref = build_economic_efficiency_reference([summary])
    if util_ref is None:
        util_ref = build_utility_reference([summary])
    summary["efficiency_score_pct"] = efficiency_score_pct(summary, eff_ref)
    summary["economic_efficiency_pct"] = economic_efficiency_score_pct(summary, econ_ref)
    summary["utility_score_pct"] = utility_score_pct(summary, util_ref)
    return summary


def _quality_score_pct(block_df: pd.DataFrame, block_limit_bytes: int) -> float:
    if block_df is None or block_df.empty:
        return 0.0
    fee_norm = float(normalize_strategy_score(block_df["fee_rate"]).mean()) if "fee_rate" in block_df.columns else 0.5
    rank_src = block_df["rank_score"] if "rank_score" in block_df.columns else block_df.get("fee_rate")
    rank_norm = float(normalize_strategy_score(rank_src).mean()) if rank_src is not None else 0.5
    latency_col = "predicted_waittime" if "predicted_waittime" in block_df.columns else "waittime"
    lat_norm = 0.5
    if latency_col in block_df.columns:
        lat_norm = float(1.0 - normalize_strategy_score(block_df[latency_col]).mean())
    fill = min(1.0, float(calculate_block_size(block_df)) / max(1, block_limit_bytes))
    score = (0.45 * fee_norm) + (0.25 * rank_norm) + (0.20 * fill) + (0.10 * lat_norm)
    return float(np.clip(score * 100.0, 0.0, 100.0))


_TX_TABLE_CORE = ("txid", "fee_rate", "rank_score", "final_score", "predicted_waittime")
_TX_TABLE_DEBUG = (
    "size",
    "weight",
    "fee_per_weight",
    "fee_rank",
    "mempool_density",
    "waittime",
    "tx_age_seconds",
    "urgency_score",
    "higher_fee_competitor_count",
    "fee_gap_to_pool_max",
    "relative_age_percentile",
    "arrival_rank",
    "score",
)


def _tx_table_columns(df: pd.DataFrame, *, debug: bool) -> list[str]:
    cols = [c for c in _TX_TABLE_CORE if c in df.columns]
    if debug:
        for c in _TX_TABLE_DEBUG:
            if c in df.columns and c not in cols:
                cols.append(c)
        for c in MODEL_FEATURES:
            if c in df.columns and c not in cols:
                cols.append(c)
    return cols


def _avg_pred_waittime(df: pd.DataFrame) -> float:
    if df is None or df.empty:
        return 0.0
    if "predicted_waittime" in df.columns:
        return float(pd.to_numeric(df["predicted_waittime"], errors="coerce").mean())
    if "waittime" in df.columns:
        return float(pd.to_numeric(df["waittime"], errors="coerce").mean())
    return 0.0


def _make_engine(max_blocks: int = 20) -> SequentialBlockEngine:
    rank_w, fee_w, eff_w, lat_w, calibrator = _hybrid_policy()
    return SequentialBlockEngine(
        ranker=st.session_state.ranker,
        regressor=st.session_state.regressor,
        calibrator=calibrator,
        rank_weight=rank_w,
        fee_weight=fee_w,
        efficiency_weight=eff_w,
        latency_weight=lat_w,
        max_blocks=max_blocks,
    )


def _require_frozen_pool() -> pd.DataFrame | None:
    """Block construction uses ONLY the immutable frozen snapshot (deep copy)."""
    if not _has_frozen_snapshot():
        render_status_chip(
            "Freeze the current mempool snapshot first (Freeze snapshot), then build blocks.",
            variant="warn",
        )
        return None
    if st.session_state.get("freeze_scoring_pending"):
        _maybe_finalize_freeze_metadata()
    raw = st.session_state.frozen_mempool
    if raw is None or raw.empty:
        return None
    pool = _prepare_frozen_pool_for_simulation(raw.copy(deep=True))
    pool = _ensure_pool_scored_for_building(pool)
    live = _live_pool_for_display()
    if not pools_are_independent(pool, live):
        st.error("Frozen pool and live pool share the same object reference — re-freeze.")
        return None
    if len(pool) < MIN_REALISTIC_POOL_SIZE:
        render_status_chip(
            f"Frozen snapshot has {len(pool):,} transactions (recommended {MIN_REALISTIC_POOL_SIZE:,}+). "
            "Results may be less representative.",
            variant="warn",
        )
    return pool


def _prepare_frozen_pool_for_simulation(pool: pd.DataFrame) -> pd.DataFrame:
    """Normalize frozen snapshot columns for block_builder and metrics."""
    out = pool.copy()
    if "size" not in out.columns and "vsize" in out.columns:
        out["size"] = pd.to_numeric(out["vsize"], errors="coerce")
    if "weight" not in out.columns and "size" in out.columns:
        out["weight"] = pd.to_numeric(out["size"], errors="coerce") * 4
    if "fee_rate" not in out.columns and "fee" in out.columns and "size" in out.columns:
        fee = pd.to_numeric(out["fee"], errors="coerce")
        size = pd.to_numeric(out["size"], errors="coerce")
        out["fee_rate"] = np.where(size > 0, fee / size, 0.0)
    if "found_at" not in out.columns:
        out["found_at"] = pd.Timestamp.now(tz="UTC")
    if "predicted_waittime" in out.columns and "waittime" not in out.columns:
        out["waittime"] = pd.to_numeric(out["predicted_waittime"], errors="coerce")
    if "waittime" not in out.columns:
        out["waittime"] = 0.0
    return out


def _clamp_block_size_limit(requested: int, pool: pd.DataFrame) -> int:
    """Clamp user block size to valid range (bytes)."""
    limit = int(requested)
    limit = max(MIN_USER_BLOCK_SIZE_BYTES, min(limit, BLOCK_SIZE_LIMIT))
    pool_bytes = int(calculate_block_size(pool))
    if pool_bytes > 0:
        limit = min(limit, pool_bytes)
    return limit


def _effective_competitive_limit(requested: int, pool: pd.DataFrame) -> int:
    """
    Keep user intent, but enforce selection pressure when requested size fits whole pool.

    If every transaction would fit, strategies converge to identical outputs.
    We shrink to ~70% of pool bytes so Miner/AI/Optimized remain comparable.
    """
    requested_limit = _clamp_block_size_limit(requested, pool)
    pool_bytes = int(calculate_block_size(pool))
    pool_n = len(pool)
    if pool_n < MIN_REALISTIC_POOL_SIZE or pool_bytes < BLOCK_CONSTRAINED_MIN_LIMIT * 2:
        return requested_limit
    if pool_bytes <= 0:
        return requested_limit
    if requested_limit < pool_bytes:
        return requested_limit

    target = int(pool_bytes * BLOCK_CONSTRAINED_FILL_TARGET)
    competitive = max(BLOCK_CONSTRAINED_MIN_LIMIT, target)
    competitive = min(competitive, max(pool_bytes - 1, MIN_USER_BLOCK_SIZE_BYTES))
    competitive = max(MIN_USER_BLOCK_SIZE_BYTES, competitive)
    return competitive


def _validate_frozen_pool_for_blocks(pool: pd.DataFrame) -> bool:
    missing = [c for c in ("size", "fee_rate") if c not in pool.columns]
    if missing:
        st.error(
            f"Frozen pool is missing {missing}. Wait for live scoring to finish, then freeze again."
        )
        return False
    if calculate_block_size(pool) <= 0:
        st.error("Frozen pool has no valid transaction sizes. Re-freeze after live data loads.")
        return False
    return True


def _snapshot_build_meta() -> dict:
    frozen = st.session_state.get("frozen_mempool")
    frozen_at = st.session_state.get("frozen_at")
    return {
        "frozen_snapshot_id": st.session_state.get("frozen_snapshot_id"),
        "frozen_at": frozen_at.isoformat() if frozen_at is not None else None,
        "frozen_snapshot_tx_count": len(frozen) if frozen is not None and not frozen.empty else 0,
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _validate_frozen_scores(pool: pd.DataFrame) -> bool:
    missing = [c for c in ("rank_score", "predicted_waittime", "fee_rate") if c not in pool.columns]
    if missing:
        st.error(
            f"Frozen snapshot missing score columns {missing}. Re-freeze after the live pool loads."
        )
        return False
    return True


def _render_mempool_debug_expander() -> None:
    if not st.session_state.get("debug_mode"):
        return
    with st.expander("Mempool ingest diagnostics (debug)", expanded=False):
        ingest = st.session_state.get("last_ingest_diagnostics") or {}
        live_pool = _live_pool_for_display()
        frozen = st.session_state.get("frozen_mempool")
        live_id = st.session_state.get("live_pool_object_id") or pool_dataframe_id(live_pool)
        frozen_id = st.session_state.get("frozen_pool_object_id") or "none"
        st.markdown("**Last ingest**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("current_pool_size", ingest.get("current_pool_size", len(live_pool)))
        c2.metric("newly_added_txs", ingest.get("newly_added_txs", 0))
        c3.metric("duplicate_txs_skipped", ingest.get("duplicate_txs_skipped", 0))
        c4.metric("dropped_txs", ingest.get("dropped_txs", 0))
        c5, c6, c7 = st.columns(3)
        c5.metric("rolling_limit", ingest.get("rolling_limit", "—"))
        c6.metric("pool_size_before", ingest.get("pool_size_before", "—"))
        c7.metric("monotonic_ok", str(ingest.get("monotonic_ok", "—")))
        st.json(ingest)
        st.markdown("**Pool separation proof**")
        independent = pools_are_independent(
            frozen if frozen is not None and not frozen.empty else None,
            live_pool if not live_pool.empty else None,
        )
        st.write(
            {
                "live_pool_tx_count": len(live_pool),
                "frozen_snapshot_tx_count": len(frozen) if frozen is not None and not frozen.empty else 0,
                "live_pool_object_id": live_id,
                "frozen_pool_object_id": frozen_id,
                "frozen_pool_id != live_pool_id": independent,
            }
        )
        if frozen is not None and not frozen.empty and not live_pool.empty and not independent:
            st.error("frozen_pool_id == live_pool_id — pools share the same object reference.")


def _render_snapshot_details_panel() -> None:
    if not _has_frozen_snapshot():
        return
    frozen = st.session_state.frozen_mempool
    live_pool = _live_pool_for_display()
    with section_card("Snapshot Details"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Frozen tx count", f"{len(frozen):,}")
        c2.metric("Live tx count", f"{len(live_pool):,}")
        frozen_at = st.session_state.get("frozen_at")
        c3.metric("Frozen at", frozen_at.strftime("%H:%M:%S UTC") if frozen_at else "—")
        st.caption("Live pool keeps updating; block builds use the frozen snapshot only.")


def _render_convergence_diagnostics_panel() -> None:
    if not st.session_state.get("debug_mode"):
        return
    miner_rec = st.session_state.get("miner_block")
    ai_rec = st.session_state.get("ai_block")
    opt_rec = st.session_state.get("optimized_block")
    if not any(r and r.get("block_df") is not None for r in (miner_rec, ai_rec, opt_rec)):
        return
    frozen = st.session_state.get("frozen_mempool")
    diag = full_strategy_diagnostics(
        miner_rec["block_df"] if miner_rec else None,
        ai_rec["block_df"] if ai_rec else None,
        opt_rec["block_df"] if opt_rec else None,
        frozen,
    )
    with st.expander("Block convergence diagnostics (debug)", expanded=False):
        for warning in diag.get("warnings", []):
            st.warning(warning)
        pool_spearman = diag.get("spearman_rank_fee_frozen_pool")
        if pool_spearman is not None:
            st.metric("Spearman(rank_score, fee_rate) — frozen pool", f"{pool_spearman:.3f}")
        for pair in diag.get("pairs", []):
            st.markdown(f"**{pair['pair']}**")
            st.write(
                {
                    "overlap_a_in_b_pct": round(pair.get("overlap_pct_a_in_b", 0), 1),
                    "overlap_b_in_a_pct": round(pair.get("overlap_pct_b_in_a", 0), 1),
                    "jaccard_pct": round(pair.get("jaccard_pct", 0), 1),
                    "unique_to_a": pair.get("unique_to_a"),
                    "unique_to_b": pair.get("unique_to_b"),
                }
            )
        opt_meta = st.session_state.get("optimizer_build_meta")
        if opt_meta:
            st.markdown("**Optimizer last run**")
            st.json(opt_meta)


def _tx_id_set(df: pd.DataFrame) -> set[str]:
    if "txid" in df.columns:
        return set(df["txid"].astype(str))
    return set(df.index.astype(str))


def _build_single_block(strategy: str, block_size_limit: Optional[int] = None) -> None:
    pool = _require_frozen_pool()
    if pool is None:
        return
    if not _validate_frozen_scores(pool):
        return
    if not _validate_frozen_pool_for_blocks(pool):
        return

    snapshot_meta = _snapshot_build_meta()

    if block_size_limit is None:
        block_size_limit = int(st.session_state.block_size_bytes)

    requested_limit = int(block_size_limit)
    block_size_limit = _effective_competitive_limit(requested_limit, pool)
    pool_bytes = int(calculate_block_size(pool))
    if block_size_limit != _clamp_block_size_limit(requested_limit, pool):
        st.warning(
            f"Requested {requested_limit:,} bytes fits the full frozen pool ({pool_bytes:,} bytes). "
            f"Using competitive cap {block_size_limit:,} bytes so strategies do not collapse to identical outputs."
        )
    st.info(
        f"Building one **{strategy.upper()}** block (max **{block_size_limit:,} bytes**)."
    )

    rank_w, fee_w, eff_w, lat_w, calibrator = _hybrid_policy()

    if strategy == "ai":
        record, build_meta = _build_ai_block_validated(
            pool=pool,
            block_size_limit=block_size_limit,
            calibrator=calibrator,
        )
        if record is None:
            errors = build_meta.get("fallback_errors") or build_meta.get("error")
            err_detail = ""
            if errors:
                if isinstance(errors, list):
                    err_detail = " " + "; ".join(str(e) for e in errors[:3])
                else:
                    err_detail = f" {errors}"
            st.session_state.ai_build_meta = build_meta
            render_status_chip(
                f"AI block could not be built.{err_detail} "
                "Try building the miner block first, increase block size, or re-freeze after ML scoring completes.",
                variant="error",
            )
            return
        st.session_state.ai_block = record
        st.session_state.ai_build_meta = build_meta
        _on_blocks_or_snapshot_changed()
        _record_ai_vs_miner_diagnostics()
        render_status_chip(
            f"AI block created with {len(record['block_df']):,} transactions "
            f"({build_meta.get('strategy_used', 'ai')}).",
            variant="success",
        )
        return

    if strategy == "miner":
        block_df = build_miner_block(pool, block_size_limit=block_size_limit)
    else:
        st.error(f"Unknown strategy: {strategy}")
        return

    if block_df.empty:
        st.error("Block could not be built. Try a larger block size or re-freeze the mempool.")
        return

    record = {
        "block_id": 1,
        "tx_count": len(block_df),
        "total_size": float(calculate_block_size(block_df)),
        "avg_fee_rate": float(block_df["fee_rate"].mean()) if "fee_rate" in block_df.columns else None,
        "avg_latency": float(block_df["predicted_waittime"].mean())
        if "predicted_waittime" in block_df.columns
        else None,
        "block_type": "PoW Miner Block",
        "block_size_limit_used": block_size_limit,
        "block_df": block_df.copy(),
        **snapshot_meta,
    }
    st.session_state.miner_block = record
    st.session_state.optimized_block = None
    st.session_state.miner_optimized_comparison = None
    st.session_state.ai_vs_miner_comparison = None
    _on_blocks_or_snapshot_changed()
    st.success(f"{strategy.upper()} block created with {len(block_df):,} transactions.")


def _ensure_pool_scored_for_building(pool: pd.DataFrame) -> pd.DataFrame:
    """Score pool at freeze/build time without dropping transactions."""
    work = _prepare_frozen_pool_for_simulation(pool.copy())
    base_n = len(work)
    if base_n == 0:
        return work

    missing_feats = [f for f in MODEL_FEATURES if f not in work.columns]
    if missing_feats:
        if "found_at" not in work.columns:
            work["found_at"] = pd.Timestamp.now(tz="UTC")
        if "weight" not in work.columns and "size" in work.columns:
            work["weight"] = pd.to_numeric(work["size"], errors="coerce") * 4
        try:
            featured = generate_live_features(work)
            if not featured.empty and "txid" in work.columns and "txid" in featured.columns:
                feat_cols = [c for c in MODEL_FEATURES if c in featured.columns]
                sub = featured[["txid", *feat_cols]].drop_duplicates("txid", keep="last")
                work = work.merge(sub, on="txid", how="left", suffixes=("", "_feat"))
                for col in feat_cols:
                    dup = f"{col}_feat"
                    if dup in work.columns:
                        if col in work.columns:
                            work[col] = work[col].combine_first(work.pop(dup))
                        else:
                            work[col] = work.pop(dup)
            elif len(featured) == len(work):
                for col in MODEL_FEATURES:
                    if col in featured.columns:
                        work[col] = featured[col].values
        except ValueError:
            pass

    score_cols = ("rank_score", "predicted_waittime")
    need_scores = any(
        col not in work.columns
        or pd.to_numeric(work[col], errors="coerce").notna().sum() < max(3, int(0.05 * len(work)))
        for col in score_cols
    )
    if need_scores:
        work = apply_live_inference(
            work,
            st.session_state.regressor,
            st.session_state.ranker,
            MODEL_FEATURES,
        )
    from block_builder import _ensure_model_features

    work = _ensure_model_features(work, MODEL_FEATURES)
    if "fee_rate" not in work.columns and "fee" in work.columns and "size" in work.columns:
        fee = pd.to_numeric(work["fee"], errors="coerce")
        size = pd.to_numeric(work["size"], errors="coerce").replace(0, np.nan)
        work["fee_rate"] = fee / size
    if len(work) < max(1, int(0.5 * base_n)):
        return _prepare_frozen_pool_for_simulation(pool.copy())
    return work


def _ai_beats_baseline(ai_summary: dict, baseline_summary: dict) -> bool:
    """True when AI is at least as good as baseline on incentive and fill."""
    fill_ok = ai_summary["fill_pct"] >= baseline_summary["fill_pct"] * AI_MIN_FILL_RETENTION
    inc_ok = ai_summary["miner_incentive"] >= baseline_summary["miner_incentive"] * AI_MIN_INCENTIVE_RETENTION
    return fill_ok and inc_ok


def _make_block_record(block_df: pd.DataFrame, block_type: str, block_size_limit: int) -> dict:
    avg_latency = None
    if "predicted_waittime" in block_df.columns:
        avg_latency = float(block_df["predicted_waittime"].mean())
    elif "waittime" in block_df.columns:
        avg_latency = float(block_df["waittime"].mean())
    return {
        "block_id": 1,
        "tx_count": int(len(block_df)),
        "total_size": float(calculate_block_size(block_df)),
        "avg_fee_rate": float(block_df["fee_rate"].mean()) if "fee_rate" in block_df.columns else None,
        "avg_latency": avg_latency,
        "block_type": block_type,
        "block_size_limit_used": block_size_limit,
        "block_df": block_df.copy(),
        **_snapshot_build_meta(),
    }


def _build_ai_block_validated(
    pool: pd.DataFrame,
    block_size_limit: int,
    calibrator: Optional[HybridScoreCalibrator],
) -> tuple[Optional[dict], dict]:
    """
    Build AI block from pre-scored frozen snapshot; fall back if worse than miner on fill/incentive.
    """
    meta: dict = {"strategy_used": "ai_economic_hybrid", "matched_miner_baseline": False}
    miner_rec = st.session_state.get("miner_block")

    def _try_build(strategy: str, builder) -> tuple[Optional[pd.DataFrame], str]:
        try:
            block_df = builder()
            if block_df is not None and not block_df.empty:
                return block_df, strategy
        except Exception as exc:
            meta.setdefault("fallback_errors", []).append(f"{strategy}: {exc}")
        return None, strategy

    block_df, strategy = _try_build(
        "ai_economic_hybrid",
        lambda: build_ai_block(
            pool,
            st.session_state.ranker,
            MODEL_FEATURES,
            block_size_limit=block_size_limit,
            calibrator=calibrator,
        ),
    )
    if block_df is None:
        errors = meta.get("fallback_errors") or []
        if not errors and meta.get("error"):
            errors = meta["error"] if isinstance(meta["error"], list) else [meta["error"]]
        meta["fallback_errors"] = errors
        meta["error"] = errors or ["AI block build returned no transactions"]
        return None, meta

    record = _make_block_record(block_df, "AI Ranker Block", block_size_limit)
    meta["strategy_used"] = strategy

    if miner_rec and miner_rec.get("block_df") is not None:
        miner_summary = _summary_for_record(miner_rec, "MINER")
        ai_summary = _summary_for_record(record, "AI")
        if not _ai_beats_baseline(ai_summary, miner_summary):
            fallback_df, fb_strategy = _try_build(
                "ai_economic_fallback",
                lambda: build_ai_block_economic_fallback(
                    pool,
                    st.session_state.ranker,
                    MODEL_FEATURES,
                    block_size_limit=block_size_limit,
                    calibrator=calibrator,
                ),
            )
            if fallback_df is not None:
                fb_record = _make_block_record(fallback_df, "AI Ranker Block", block_size_limit)
                fb_summary = _summary_for_record(fb_record, "AI")
                if _ai_beats_baseline(fb_summary, miner_summary) or fb_summary["miner_incentive"] > ai_summary["miner_incentive"]:
                    block_df, record, strategy = fallback_df, fb_record, fb_strategy
                    meta["strategy_used"] = fb_strategy

            ai_summary = _summary_for_record(record, "AI")
            if not _ai_beats_baseline(ai_summary, miner_summary):
                seeded_df, seed_strategy = _try_build(
                    "ai_miner_seed",
                    lambda: build_ai_block_from_miner_seed(
                        pool,
                        miner_rec["block_df"],
                        st.session_state.ranker,
                        MODEL_FEATURES,
                        block_size_limit=block_size_limit,
                        calibrator=calibrator,
                    ),
                )
                if seeded_df is not None:
                    seed_record = _make_block_record(seeded_df, "AI Ranker Block", block_size_limit)
                    seed_summary = _summary_for_record(seed_record, "AI")
                    if _ai_beats_baseline(seed_summary, miner_summary) or seed_summary["miner_incentive"] >= ai_summary["miner_incentive"]:
                        block_df, record, strategy = seeded_df, seed_record, seed_strategy
                        meta["strategy_used"] = seed_strategy

    _build_ai_explainability(miner_rec, block_df, pool)

    if miner_rec and miner_rec.get("block_df") is not None:
        miner_summary = _summary_for_record(miner_rec, "MINER")
        ai_summary = _summary_for_record(record, "AI")
        tx_overlap = block_overlap_pct(miner_rec["block_df"], block_df)
        ai_gain = compute_ai_gain_pct(miner_summary["utility_score_pct"], ai_summary["utility_score_pct"])
        ai_diff = compute_ai_differentiation_pct(miner_rec["block_df"], block_df)
        meta["ai_gain_pct"] = ai_gain
        meta["ai_differentiation_pct"] = ai_diff
        meta["tx_overlap_pct"] = tx_overlap
        meta["ai_utility_pct"] = ai_summary["utility_score_pct"]
        meta["ai_gain_label"] = ai_gain_label(ai_gain, tx_overlap)
        meta["matched_miner_baseline"] = meta["ai_gain_label"] == "matched"

        if not _ai_beats_baseline(ai_summary, miner_summary):
            st.warning(
                f"AI block is below miner on fill ({ai_summary['fill_pct']:.1f}% vs "
                f"{miner_summary['fill_pct']:.1f}%) or incentive ({ai_summary['miner_incentive']:.2f} vs "
                f"{miner_summary['miner_incentive']:.2f}). Strategy used: **{meta['strategy_used']}**."
            )
        elif meta["matched_miner_baseline"]:
            st.info("No superior candidate block found under current constraints.")
        _run_ranker_diagnostics(pool, miner_rec["block_df"], block_df, calibrator)

    return record, meta


def _run_ranker_diagnostics(
    pool: pd.DataFrame,
    miner_block: pd.DataFrame,
    ai_block: pd.DataFrame,
    calibrator: Optional[HybridScoreCalibrator],
) -> None:
    try:
        diag = run_convergence_diagnostics(
            pool=pool,
            miner_block=miner_block,
            ai_block=ai_block,
            ranker=st.session_state.ranker,
            features=MODEL_FEATURES,
            calibrator=calibrator,
        )
        st.session_state.ranker_diagnostic_report = diag
        report_path = Path(__file__).resolve().parent / "AI_RANKER_DIAGNOSTIC_REPORT.md"
        save_diagnostic_report(diag, report_path)
    except Exception as exc:
        st.session_state.ranker_diagnostic_report = {"error": str(exc)}


def _build_ai_explainability(
    miner_rec: Optional[dict],
    ai_block_df: pd.DataFrame,
    pool: pd.DataFrame,
) -> None:
    selected_rows = []
    for _, row in ai_block_df.iterrows():
        selected_rows.append({
            "txid": str(row.get("txid", "")),
            "fee_rate": float(row.get("fee_rate", 0)),
            "rank_score": float(row.get("rank_score", 0)) if "rank_score" in row else None,
            "predicted_waittime": float(row.get("predicted_waittime", 0))
            if "predicted_waittime" in row
            else None,
            "final_score": float(row.get("final_score", 0)) if "final_score" in row else None,
            "fee_rank_pct": float(row.get("fee_rank", 0)) * 100 if "fee_rank" in row else None,
            "reason": "Selected: high economic hybrid score",
        })
    rejected_rows = []
    if miner_rec and miner_rec.get("block_df") is not None:
        ai_ids = _tx_id_set(ai_block_df)
        miner_only = miner_rec["block_df"]
        if "txid" in miner_only.columns:
            miner_only = miner_only[~miner_only["txid"].astype(str).isin(ai_ids)]
        for _, row in miner_only.iterrows():
            rejected_rows.append({
                "txid": str(row.get("txid", "")),
                "fee_rate": float(row.get("fee_rate", 0)),
                "final_score": float(row.get("final_score", 0)) if "final_score" in row else None,
                "reason": "Rejected from miner block: lower utility than AI replacement set",
            })

    st.session_state.ai_explainability = {
        "selected": pd.DataFrame(selected_rows),
        "rejected_from_miner": pd.DataFrame(rejected_rows),
    }


def _record_ai_vs_miner_diagnostics() -> None:
    miner_rec = st.session_state.get("miner_block")
    ai_rec = st.session_state.get("ai_block")
    if not miner_rec or not ai_rec:
        st.session_state.ai_vs_miner_comparison = None
        return
    if miner_rec.get("block_df") is None or ai_rec.get("block_df") is None:
        return

    m = _summary_for_record(miner_rec, "MINER")
    a = _summary_for_record(ai_rec, "AI")
    ai_gain = compute_ai_gain_pct(m["utility_score_pct"], a["utility_score_pct"])
    tx_overlap = block_overlap_pct(miner_rec["block_df"], ai_rec["block_df"])
    ai_diff = compute_ai_differentiation_pct(miner_rec["block_df"], ai_rec["block_df"])

    st.session_state.ai_vs_miner_comparison = {
        "ai_gain_pct": ai_gain,
        "ai_differentiation_pct": ai_diff,
        "ai_utility_pct": a["utility_score_pct"],
        "ai_gain_label": ai_gain_label(ai_gain, tx_overlap),
        "incentive_change_pct": pct_change(a["miner_incentive"], m["miner_incentive"]),
        "fee_density_change_pct": pct_change(a["fee_density"], m["fee_density"]),
        "latency_change_pct": pct_change(a["avg_latency"], m["avg_latency"]),
        "quality_change_pct": a["quality_score_pct"] - m["quality_score_pct"],
        "efficiency_change_pct": a["efficiency_score_pct"] - m["efficiency_score_pct"],
        "economic_efficiency_change_pct": a["economic_efficiency_pct"] - m["economic_efficiency_pct"],
        "utility_change_pct": a["utility_score_pct"] - m["utility_score_pct"],
        "throughput_retention_pct": (a["throughput"] / max(1, m["throughput"])) * 100.0,
        "fill_retention_pct": (a["fill_pct"] / max(1e-9, m["fill_pct"])) * 100.0,
        "incentive_retention_pct": (a["miner_incentive"] / max(1e-9, m["miner_incentive"])) * 100.0,
        "miner_utility_pct": m["utility_score_pct"],
        "ai_utility_pct": a["utility_score_pct"],
        "tx_overlap_pct": tx_overlap,
        "matched_miner_baseline": ai_gain_label(ai_gain, tx_overlap) == "matched",
    }

    pool = st.session_state.get("frozen_mempool")
    if pool is not None and not pool.empty:
        _run_ranker_diagnostics(pool, miner_rec["block_df"], ai_rec["block_df"], st.session_state.get("hybrid_calibrator"))


def _optimize_miner_block() -> None:
    miner_record = st.session_state.miner_block
    if miner_record is None or miner_record.get("block_df") is None:
        st.warning("Create a miner block first, then optimize it.")
        return

    pool = _require_frozen_pool()
    if pool is None:
        return
    if not _validate_frozen_pool_for_blocks(pool):
        return

    miner_df = miner_record["block_df"]
    block_size_limit = int(
        miner_record.get("block_size_limit_used") or st.session_state.block_size_bytes
    )
    block_size_limit = _effective_competitive_limit(block_size_limit, pool)

    rank_w, fee_w, eff_w, lat_w, calibrator = _hybrid_policy()
    miner_ids = _tx_id_set(miner_df)
    miner_record_for_metrics = {
        "tx_count": len(miner_df),
        "total_size": float(calculate_block_size(miner_df)),
        "avg_fee_rate": float(miner_df["fee_rate"].mean()) if "fee_rate" in miner_df.columns else 0.0,
        "avg_latency": float(miner_df["predicted_waittime"].mean()) if "predicted_waittime" in miner_df.columns else 0.0,
        "block_size_limit_used": block_size_limit,
        "block_df": miner_df,
    }
    miner_summary = _summary_for_record(miner_record_for_metrics, "MINER")

    best_candidate: Optional[pd.DataFrame] = None
    best_score = -1e9
    best_diag: Optional[dict] = None
    best_valid_candidate: Optional[pd.DataFrame] = None
    best_valid_score = -1e9
    best_valid_diag: Optional[dict] = None
    last_error = None
    for removal_rate in (0.20, 0.15, 0.10, 0.05, 0.03):
        try:
            candidate = optimize_miner_with_ranker(
                miner_block=miner_df,
                full_df=pool,
                ranker=st.session_state.ranker,
                features=MODEL_FEATURES,
                block_size_limit=block_size_limit,
                removal_rate=removal_rate,
                rank_weight=rank_w,
                fee_weight=fee_w,
                efficiency_weight=eff_w,
                latency_weight=lat_w,
                calibrator=calibrator,
            )
        except ValueError as exc:
            last_error = str(exc)
            continue

        if candidate.empty:
            continue

        cand_record = {
            "tx_count": len(candidate),
            "total_size": float(calculate_block_size(candidate)),
            "avg_fee_rate": float(candidate["fee_rate"].mean()) if "fee_rate" in candidate.columns else 0.0,
            "avg_latency": float(candidate["predicted_waittime"].mean()) if "predicted_waittime" in candidate.columns else 0.0,
            "block_size_limit_used": block_size_limit,
            "block_df": candidate,
        }
        cand_summary = _summary_for_record(cand_record, "OPTIMIZED")
        cand_ids = _tx_id_set(candidate)

        incentive_retention = cand_summary["miner_incentive"] / max(1e-9, miner_summary["miner_incentive"])
        fill_retention = cand_summary["fill_pct"] / max(1e-9, miner_summary["fill_pct"])
        throughput_retention = cand_summary["throughput"] / max(1, miner_summary["throughput"])
        throughput_density_ratio = cand_summary["throughput_density"] / max(1e-9, miner_summary["throughput_density"])
        latency_gain_pct = (
            (miner_summary["avg_latency"] - cand_summary["avg_latency"]) / max(1e-9, miner_summary["avg_latency"])
        ) * 100.0
        quality_gain_pct = cand_summary["quality_score_pct"] - miner_summary["quality_score_pct"]
        efficiency_gain_pct = cand_summary["efficiency_score_pct"] - miner_summary["efficiency_score_pct"]
        fairness_gain = cand_summary["fairness"] - miner_summary["fairness"]

        opt_accepted, opt_reasons = optimizer_block_accepted(
            miner_summary,
            cand_summary,
            latency_gain_pct=latency_gain_pct,
        )
        miner_preserving = (
            fill_retention >= OPTIMIZER_MIN_FILL_RETENTION_RATIO
            and incentive_retention >= OPTIMIZER_MIN_INCENTIVE_RETENTION_RATIO
            and throughput_retention >= OPTIMIZER_MIN_THROUGHPUT_RETENTION_RATIO
            and opt_accepted
        )
        composite = (
            0.25 * incentive_retention
            + 0.20 * fill_retention
            + 0.20 * min(1.5, throughput_retention)
            + 0.15 * np.clip((latency_gain_pct + 50.0) / 100.0, 0.0, 1.0)
            + 0.10 * np.clip((efficiency_gain_pct + 20.0) / 100.0, 0.0, 1.0)
            + 0.10 * np.clip((quality_gain_pct + 20.0) / 100.0, 0.0, 1.0)
        )
        diag = {
            "removal_rate_used": removal_rate,
            "incentive_retention_pct": incentive_retention * 100.0,
            "fill_retention_pct": fill_retention * 100.0,
            "throughput_retention_pct": throughput_retention * 100.0,
            "throughput_density_ratio": throughput_density_ratio,
            "latency_gain_pct": latency_gain_pct,
            "quality_gain_pct": quality_gain_pct,
            "efficiency_gain_pct": efficiency_gain_pct,
            "miner_preserving": miner_preserving,
            "fairness_gain": fairness_gain,
            "replacement_gain_pct": (len(miner_ids - cand_ids) / max(1, len(miner_ids))) * 100.0,
            "removed_tx_count": len(miner_ids - cand_ids),
            "added_tx_count": len(cand_ids - miner_ids),
            "retained_tx_count": len(miner_ids.intersection(cand_ids)),
            "miner_efficiency_pct": miner_summary["efficiency_score_pct"],
            "optimized_efficiency_pct": cand_summary["efficiency_score_pct"],
            "economic_efficiency_gain_pct": (
                cand_summary["economic_efficiency_pct"] - miner_summary["economic_efficiency_pct"]
            ),
            "utility_gain_pct": cand_summary["utility_score_pct"] - miner_summary["utility_score_pct"],
            "optimizer_accepted": opt_accepted,
        }
        if composite > best_score:
            best_score = composite
            best_candidate = candidate
            best_diag = diag
        if miner_preserving and composite > best_valid_score:
            best_valid_score = composite
            best_valid_candidate = candidate
            best_valid_diag = diag

    if best_valid_candidate is not None:
        best_candidate = best_valid_candidate
        best_diag = best_valid_diag
    else:
        st.warning(
            "Optimization rollback: no candidate met miner-preservation thresholds "
            f"(fill ≥ {OPTIMIZER_MIN_FILL_RETENTION_RATIO*100:.0f}%, "
            f"incentive ≥ {OPTIMIZER_MIN_INCENTIVE_RETENTION_RATIO*100:.0f}%, "
            f"throughput ≥ miner). Using original miner block."
        )
        st.session_state.optimized_block = miner_record_for_metrics
        _on_blocks_or_snapshot_changed()
        st.session_state.optimizer_build_meta = {
            "rollback": True,
            "reason": last_error or "profit/fill/quality constraints not met",
            "removed_tx_count": 0,
            "added_tx_count": 0,
        }
        st.session_state.miner_optimized_comparison = pd.DataFrame(
            [
                {
                    "rollback": True,
                    "reason": last_error or "profit/fill/quality constraints not met",
                    "miner_optimized_overlap_pct": 100.0,
                    "incentive_retention_pct": 100.0,
                    "fill_retention_pct": 100.0,
                }
            ]
        )
        return
    opt_df = best_candidate

    avg_latency = None
    if "waittime" in opt_df.columns:
        avg_latency = float(opt_df["waittime"].mean())
    elif "predicted_waittime" in opt_df.columns:
        avg_latency = float(opt_df["predicted_waittime"].mean())

    opt_record = {
        "block_id": 1,
        "tx_count": int(len(opt_df)),
        "total_size": float(calculate_block_size(opt_df)),
        "avg_fee_rate": float(opt_df["fee_rate"].mean()) if "fee_rate" in opt_df.columns else None,
        "avg_latency": avg_latency,
        "block_type": "Optimized Miner Block",
        "block_size_limit_used": block_size_limit,
        "block_df": opt_df.copy(),
        **_snapshot_build_meta(),
    }
    st.session_state.optimized_block = opt_record
    st.session_state.optimizer_build_meta = {
        **(best_diag or {}),
        "rollback": False,
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
    }
    _on_blocks_or_snapshot_changed()
    opt_summary = _summary_for_record(opt_record, "OPTIMIZED")

    opt_ids = _tx_id_set(opt_df)
    ai_df = (
        st.session_state.ai_block["block_df"]
        if st.session_state.ai_block and st.session_state.ai_block.get("block_df") is not None
        else None
    )
    miner_opt_overlap = block_overlap_pct(miner_df, opt_df)
    miner_ai_overlap = block_overlap_pct(miner_df, ai_df) if ai_df is not None else None
    replace_pct = (len(miner_ids - opt_ids) / max(1, len(miner_ids))) * 100.0
    st.session_state.miner_optimized_comparison = pd.DataFrame(
        [
            {
                "miner_optimized_overlap_pct": miner_opt_overlap,
                "miner_ai_overlap_pct": miner_ai_overlap,
                "miner_tx_count": len(miner_df),
                "optimized_tx_count": len(opt_df),
                "replacement_pct": replace_pct,
                "min_required_overlap_pct": OPTIMIZER_MIN_MINER_OVERLAP_PCT * 100.0,
                "latency_improvement": float(
                    miner_df["waittime"].mean() - opt_df["waittime"].mean()
                    if "waittime" in miner_df.columns and "waittime" in opt_df.columns
                    else (
                        miner_df["predicted_waittime"].mean() - opt_df["predicted_waittime"].mean()
                        if "predicted_waittime" in miner_df.columns
                        and "predicted_waittime" in opt_df.columns
                        else 0.0
                    )
                ),
                "fee_improvement": float(opt_df["fee_rate"].mean() - miner_df["fee_rate"].mean())
                if "fee_rate" in miner_df.columns and "fee_rate" in opt_df.columns
                else 0.0,
                "removed_tx_count": len(miner_ids - opt_ids),
                "added_tx_count": len(opt_ids - miner_ids),
                "avg_fee_delta": float(opt_df["fee_rate"].mean() - miner_df["fee_rate"].mean())
                if "fee_rate" in opt_df.columns and "fee_rate" in miner_df.columns
                else 0.0,
                "avg_latency_delta": float(opt_df["predicted_waittime"].mean() - miner_df["predicted_waittime"].mean())
                if "predicted_waittime" in opt_df.columns and "predicted_waittime" in miner_df.columns
                else 0.0,
                "throughput_delta": len(opt_df) - len(miner_df),
                "fill_delta": (
                    (calculate_block_size(opt_df) / max(1, block_size_limit)) * 100.0
                    - (calculate_block_size(miner_df) / max(1, block_size_limit)) * 100.0
                ),
                "throughput_density_delta": (
                    opt_summary["throughput_density"] - miner_summary["throughput_density"]
                ),
                "fee_density_delta": opt_summary["fee_density"] - miner_summary["fee_density"],
                "incentive_retention_pct": best_diag["incentive_retention_pct"] if best_diag else None,
                "fill_retention_pct": best_diag["fill_retention_pct"] if best_diag else None,
                "latency_gain_pct": best_diag["latency_gain_pct"] if best_diag else None,
                "replacement_gain_pct": best_diag["replacement_gain_pct"] if best_diag else None,
                "retained_tx_count": best_diag["retained_tx_count"] if best_diag else None,
                "removal_rate_used": best_diag["removal_rate_used"] if best_diag else None,
            }
        ]
    )
    st.success(
        f"Optimized miner block: {len(opt_df):,} txs "
        f"({len(miner_ids - opt_ids):,} removed, {len(opt_ids - miner_ids):,} added)."
    )


def _render_core_block_kpis(block_record: dict, label: str) -> None:
    """Six primary KPIs — identical layout for Miner, AI, and Optimized."""
    block_df = block_record["block_df"]
    summary = _summary_for_record(block_record, label.upper())
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Transactions", f"{summary['tx_count']:,}")
    c2.metric("Block size (bytes)", f"{summary['total_size']:,.0f}")
    c3.metric("Fill %", f"{summary['fill_pct']:.1f}%")
    c4.metric("Miner incentive", f"{summary['miner_incentive']:.2f}")
    c5.metric("Avg predicted wait", f"{_avg_pred_waittime(block_df):.1f}s")
    c6.metric("Efficiency score", f"{summary['efficiency_score_pct']:.1f}%")


def _render_optimized_block_kpis() -> None:
    cmp_df = st.session_state.get("miner_optimized_comparison")
    if not isinstance(cmp_df, pd.DataFrame) or cmp_df.empty:
        return
    row = cmp_df.iloc[0].to_dict()
    o1, o2, o3 = st.columns(3)
    o1.metric("Overlap %", f"{float(row.get('miner_optimized_overlap_pct', 0.0)):.1f}%")
    o2.metric("Incentive retention %", f"{float(row.get('incentive_retention_pct', 0.0)):.1f}%")
    o3.metric("Replacement gain %", f"{float(row.get('replacement_gain_pct', 0.0)):.1f}%")


def _render_single_block(block_record: Optional[dict], label: str) -> None:
    if block_record is None or block_record.get("block_df") is None:
        st.caption(f"{label}: not built yet.")
        return

    block_df = block_record["block_df"]
    if block_df.empty:
        st.caption(f"{label}: empty block.")
        return

    _render_core_block_kpis(block_record, label)
    if label.lower() == "optimized":
        _render_optimized_block_kpis()

    debug = bool(st.session_state.get("debug_mode"))
    st.markdown(f"**Transactions — {label} block** ({len(block_df):,} rows)")
    tx_cols = _tx_table_columns(block_df, debug=debug)
    display_df = block_df[tx_cols] if tx_cols else block_df
    if label.lower() == "miner" and "fee_rate" in display_df.columns:
        display_df = display_df.sort_values("fee_rate", ascending=False)
    elif "final_score" in display_df.columns:
        display_df = display_df.sort_values("final_score", ascending=False)
    elif "fee_rate" in display_df.columns:
        display_df = display_df.sort_values("fee_rate", ascending=False)
    st.dataframe(display_df, use_container_width=True, hide_index=True, height=420)


def _render_why_block_won(block_df: pd.DataFrame, label: str) -> None:
    st.markdown(f"**Why this {label} block won**")
    rows = []
    if "normalized_rank" in block_df.columns:
        rows.append(("Avg rank score", float(block_df["normalized_rank"].mean())))
    elif "rank_score" in block_df.columns:
        rows.append(("Avg rank score", float(block_df["rank_score"].mean())))
    if "normalized_fee" in block_df.columns:
        rows.append(("Avg fee score", float(block_df["normalized_fee"].mean())))
    elif "fee_rate" in block_df.columns:
        rows.append(("Avg fee score", float(block_df["fee_rate"].mean())))
    if "normalized_density" in block_df.columns:
        rows.append(("Avg density score", float(block_df["normalized_density"].mean())))
    elif "tx_density_score" in block_df.columns:
        rows.append(("Avg density score", float(block_df["tx_density_score"].mean())))
    if "normalized_latency" in block_df.columns:
        rows.append(("Avg latency score", float(1.0 - block_df["normalized_latency"].mean())))
    if "final_score" in block_df.columns:
        rows.append(("Avg final score", float(block_df["final_score"].mean())))
    if not rows:
        st.caption("Hybrid component columns not available for this block.")
        return
    st.dataframe(
        pd.DataFrame(rows, columns=["component", "average"]),
        use_container_width=True,
        hide_index=True,
    )


def _load_model_metadata() -> dict:
    if not TRAINING_REFERENCE_STATS_PATH.exists():
        return {}
    try:
        return json.loads(TRAINING_REFERENCE_STATS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _render_diagnostics_ai_gain_section() -> None:
    diag = st.session_state.get("ai_vs_miner_comparison")
    if not diag:
        st.caption("Build Miner and AI blocks to compute AI Gain % and AI Differentiation %.")
        return
    st.markdown("**AI vs Miner (research metrics)**")
    gain = diag.get("ai_gain_pct")
    diff = diag.get("ai_differentiation_pct")
    util = diag.get("ai_utility_pct")
    m1, m2, m3 = st.columns(3)
    if gain is not None:
        m1.metric("AI Gain %", f"{float(gain):+.2f}%")
    if diff is not None:
        m2.metric("AI Differentiation %", f"{float(diff):.1f}%")
    if util is not None:
        m3.metric("Utility Score (internal)", f"{float(util):.1f}%")

    rows = [
        ("Incentive change %", diag.get("incentive_change_pct", 0), True),
        ("Fee density change %", diag.get("fee_density_change_pct", 0), True),
        ("Latency change %", diag.get("latency_change_pct", 0), False),
        ("Efficiency change (pts)", diag.get("efficiency_change_pct", 0), True),
        ("Economic efficiency change (pts)", diag.get("economic_efficiency_change_pct", 0), True),
        ("Utility change (pts)", diag.get("utility_change_pct", 0), True),
    ]
    for label, val, hib in rows:
        st.text(f"{label}: {float(val):+.2f}")

    build_meta = st.session_state.get("ai_build_meta") or {}
    if build_meta.get("matched_miner_baseline"):
        st.info("No superior candidate block found under current constraints.")

    explain = st.session_state.get("ai_explainability")
    if explain:
        sel = explain.get("selected")
        if isinstance(sel, pd.DataFrame) and not sel.empty:
            st.markdown("**AI selected transactions**")
            st.dataframe(sel.head(25), use_container_width=True, hide_index=True)
        rej = explain.get("rejected_from_miner")
        if isinstance(rej, pd.DataFrame) and not rej.empty:
            st.markdown("**Rejected from miner block**")
            st.dataframe(rej.head(25), use_container_width=True, hide_index=True)


def _render_diagnostics_ranker_section() -> None:
    diag = st.session_state.get("ranker_diagnostic_report")
    if not diag:
        st.caption("Ranker diagnostics run after Miner + AI blocks are built.")
        return
    if diag.get("error"):
        st.warning(f"Ranker diagnostics unavailable: {diag['error']}")
        return
    st.markdown(diag.get("report_markdown", ""))
    corr = diag.get("correlations", {})
    if corr:
        st.dataframe(pd.DataFrame([corr]), use_container_width=True, hide_index=True)
    overlap = diag.get("overlap_pct", {})
    if overlap:
        st.dataframe(pd.DataFrame([overlap]), use_container_width=True, hide_index=True)
    if diag.get("ranker_primarily_fee_driven"):
        st.warning("Ranker behavior is still primarily fee-driven.")


def _render_diagnostics_feature_importance() -> None:
    meta = _load_model_metadata()
    imp = meta.get("feature_importance", {})
    top = imp.get("top_features", [])
    if top:
        st.dataframe(pd.DataFrame(top), use_container_width=True, hide_index=True)
        st.caption(
            f"Fee-derived: {imp.get('fee_derived_importance_pct', 0):.1f}% · "
            f"Non-fee: {imp.get('non_fee_importance_pct', 0):.1f}%"
        )
    diag = st.session_state.get("ranker_diagnostic_report") or {}
    live_imp = diag.get("feature_importance")
    if isinstance(live_imp, pd.DataFrame) and not live_imp.empty:
        st.markdown("**Live ranker importance (current model)**")
        st.dataframe(live_imp, use_container_width=True, hide_index=True)


def _render_diagnostics_advanced_optimizer() -> None:
    cmp_df = st.session_state.get("miner_optimized_comparison")
    if isinstance(cmp_df, pd.DataFrame) and not cmp_df.empty:
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)
    ai_rec = st.session_state.get("ai_block")
    if ai_rec and ai_rec.get("block_df") is not None and not ai_rec["block_df"].empty:
        _render_why_block_won(ai_rec["block_df"], "AI")
    opt_rec = st.session_state.optimized_block
    if opt_rec and opt_rec.get("block_df") is not None and not opt_rec["block_df"].empty:
        _render_why_block_won(opt_rec["block_df"], "Optimized")
    _render_blocks_overlap_summary()


def _render_section_diagnostics() -> None:
    with st.expander("5. Model & AI Diagnostics", expanded=False):
        st.markdown("Research-only diagnostics — not part of the primary workflow.")

        st.markdown("#### Ranker diagnostics")
        _render_diagnostics_ranker_section()

        st.markdown("#### Feature importance")
        _render_diagnostics_feature_importance()

        st.markdown("#### AI Gain % · AI Differentiation %")
        _render_diagnostics_ai_gain_section()

        st.markdown("#### Training metadata")
        meta = _load_model_metadata()
        if meta:
            st.json(
                {
                    k: meta[k]
                    for k in (
                        "training_timestamp_utc",
                        "data_source",
                        "dataset_rows_after_features",
                        "regressor_metrics",
                        "ranker_metrics",
                        "grouping_strategy",
                    )
                    if k in meta
                }
            )
        else:
            st.caption("No model_metadata.json found.")

        st.markdown("#### Drift diagnostics")
        _render_live_feature_diagnostics_panel()

        st.markdown("#### Model metadata (full)")
        if meta:
            st.json(meta)
        else:
            st.caption("Train models to generate saved_models/model_metadata.json")

        with st.expander("Advanced Optimization Diagnostics", expanded=False):
            _render_diagnostics_advanced_optimizer()


def _render_blocks_overlap_summary() -> None:
    """Show whether miner / AI / optimized blocks actually differ."""
    blocks = {
        "Miner": st.session_state.miner_block,
        "AI": st.session_state.ai_block,
        "Optimized": st.session_state.optimized_block,
    }
    built = {name: rec for name, rec in blocks.items() if rec and rec.get("block_df") is not None}
    if len(built) < 2:
        return

    rows = []
    names = list(built.keys())
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            df_a = built[name_a]["block_df"]
            df_b = built[name_b]["block_df"]
            rows.append(
                {
                    "comparison": f"{name_a} vs {name_b}",
                    "tx_overlap_pct": round(block_overlap_pct(df_a, df_b), 1),
                    f"{name_a}_tx": len(df_a),
                    f"{name_b}_tx": len(df_b),
                    "same_set": block_overlap_pct(df_a, df_b) >= 99.9,
                }
            )

    st.markdown("**Block difference check** — 100% overlap means identical transactions.")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if any(r["same_set"] for r in rows):
        st.warning(
            "Some blocks share the same transactions. Re-build after refresh: "
            "miner = fee order, AI = hybrid score on full pool, optimized = swap low-score txs out of **your** miner block."
        )


def _render_live_feature_diagnostics_panel() -> None:
    if not LIVE_FEATURE_DIAGNOSTICS:
        return
    payload = st.session_state.get("feature_diagnostics") or {}
    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not rows:
        return
    st.markdown("**Live feature diagnostics (drift check)**")
    diag_df = pd.DataFrame(rows)
    st.dataframe(diag_df, use_container_width=True, hide_index=True)
    if "drift_warn" in diag_df.columns and bool(diag_df["drift_warn"].any()):
        warned = ", ".join(diag_df.loc[diag_df["drift_warn"], "feature"].astype(str).tolist())
        st.warning(f"Feature drift warning: {warned}")


_init_session_state()
inject_dashboard_theme()
_render_dashboard_header()

st.sidebar.markdown("### Controls")
st.sidebar.toggle(
    "Live stream",
    key="live_streaming",
    help="When enabled, mempool refreshes continuously (independent of frozen snapshot).",
)
st.sidebar.toggle(
    "Debug Mode",
    key="debug_mode",
    help="Show engineering columns in transaction tables.",
)
st.sidebar.markdown("### Data source")
st.sidebar.caption("mempool.space live API")

if not _bootstrap_models():
    st.error("Saved models not found. Please train and save models first.")
    st.stop()

st.sidebar.button(
    "Refresh mempool",
    use_container_width=True,
    key="btn_refresh_mempool",
    on_click=_refresh_mempool,
)

st.sidebar.markdown("---")
st.sidebar.caption("XGB ranker · XGB regressor · hybrid calibrator")

_reset_stale_dataset_session()
_ensure_initial_mempool_seed()
_ensure_background_poller()
_render_live_mempool_module()
_render_snapshot_details_panel()
_render_block_builder_module()
_render_convergence_diagnostics_panel()
_render_comparison_module()
