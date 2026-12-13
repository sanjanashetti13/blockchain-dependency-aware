"""Fast live website: mempool ingest + React UI + block builders."""

from __future__ import annotations

import asyncio
import copy
import json
import lzma
import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from block_builder import (
    MINER_BUILDER_VERSION,
    _score_pool_for_ai,
    ancestor_closed_subset,
    build_ai_block,
    build_dependency_aware_ai_block,
    build_miner_block,
    calculate_block_size,
)
import result_cache
from candidate_validation import validate_candidate
from comparison_cycle import MODEL_INFERENCE_LOCK, ComparisonService, CycleControlError, resolve_capacity
from comparison_metrics import (
    block_card_metrics,
    build_primary_comparison,
    three_way_transaction_sets,
    versus_baseline_metrics,
    versus_strict_metrics,
)
from data_contract import annotate_graph, dependency_data_coverage
from dependency_aware_knapsack import select_dependency_aware_knapsack
from dependency_graph import build_dependency_graph
from dependency_selector import (
    _eligible,
    _rows,
    best_validated_fee,
    select_dependency_fee_rate,
    select_individual_fee_rate_closed,
    select_optimized_from_miner,
)
from dck_pathwidth import select_pathwidth_exact
from hybrid_optimizer import select_hybrid_repair
from more_transactions import raise_selected_count
from experiment_store import ExperimentStore
from research_metrics import fee_per_capacity
from snapshot_contract import (
    PROVIDER_INDEX_NOTE,
    annotate_provider_mempool_index,
    apply_verified_confirmations,
    detach_frame,
    parents_needing_confirmation,
)
from config import (
    BLOCK_SIZE_LIMIT,
    DEFAULT_USER_BLOCK_SIZE_BYTES,
    LIVE_CYCLE_BLOCK_LIMIT,
    LIVE_CYCLE_HISTORY_LIMIT,
    LIVE_CYCLE_INTERVAL_SECONDS,
    ACTIVE_MODEL_VERSION,
    HYBRID_SCORE_COL,
    MODEL_FEATURES,
    PROJECT_ROOT,
)
from feature_engineering import generate_live_features
from leakage_safe import snapshot_features
from model_registry import describe_models, load_active_models
from live_hub import get_hub
from metrics import calculate_miner_incentive, calculate_total_fee_satoshis
from models import apply_live_inference, apply_live_inference_incremental
from optimizer import optimize_miner_with_ranker
from scoring import HybridScoreCalibrator, compute_hybrid_score
from sipa_mempool import load_first_snapshot
from synthetic_mempool import SYNTHETIC_NOTE, generate_synthetic_mempool, simulate_mempool
from dataset_import import (
    DATASET_AUTHORS,
    DATASET_DISPLAY_NAME,
    DATASET_LABEL,
    DATASET_SOURCE_FILE,
    DATASET_SOURCE_URL,
    FULL_POOL_LABEL,
    SOURCE_NOTE,
    DatasetNotImported,
    cache_paths,
    count_imported_rows,
    load_snapshot_frame,
    DEFAULT_SQL,
)

HISTORICAL_DISPLAY_NAME = "Historical Bitcoin Transaction Log (2021)"
HISTORICAL_DATASET_ID = "historical-bitcoin-log-2021"
SIPA_DATASET_ID = "sipa-mempool-20260215-first-snapshot"
SIPA_DISPLAY_NAME = "Sipa mempool cluster dump (2026-02-15)"
SIPA_SOURCE_URL = "https://bitcoin.sipa.be/mempool_dumps/recent/20260215_60s.dat.xz"
SIPA_DUMP_PATH = PROJECT_ROOT / "data" / "sipa_mempool" / "20260215_60s.dat.xz"
SIPA_INDEX_URL = "https://bitcoin.sipa.be/mempool_dumps/"

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


class FreezeRequest(BaseModel):
    pass


class BuildRequest(BaseModel):
    block_size_bytes: int = Field(default=DEFAULT_USER_BLOCK_SIZE_BYTES, ge=1, le=BLOCK_SIZE_LIMIT)


class SyntheticSnapshotRequest(BaseModel):
    n: int = Field(default=40, ge=1, le=2000)
    seed: int = Field(default=1, ge=0, le=2_147_483_647)
    capacity_vb: int = Field(default=2500, ge=1, le=1_000_000)
    max_depth: int = Field(default=3, ge=0, le=32)
    fanout: int = Field(default=3, ge=1, le=32)
    independent_fraction: float = Field(default=0.4, ge=0.0, le=1.0)
    conflict_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    structure: Optional[str] = None
    dependency_visibility: float = Field(default=1.0, ge=0.0, le=1.0)
    missing_parent_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    unavailable_body_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    lookup_failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    confirmed_external_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class DatasetSnapshotRequest(BaseModel):
    entire: bool = True
    limit: Optional[int] = Field(default=None, ge=1, le=5000)


class StartConstructionRequest(BaseModel):
    interval_seconds: float = Field(default=LIVE_CYCLE_INTERVAL_SECONDS, ge=1, le=300)


class ConstructionStatusModel(BaseModel):
    control: str
    interval_seconds: float
    cycle_active: bool
    current_stage: Optional[str] = None
    idle_reason: Optional[str] = None
    latest_cycle_id: Optional[str] = None
    latest_status: Optional[str] = None
    latest_finished_at: Optional[str] = None
    last_success_at: Optional[str] = None
    last_success_cycle_id: Optional[str] = None
    worker_alive: bool
    history_limit: int
    block_limit: int
    latest_snapshot_id: Optional[str] = None
    latest_snapshot_at: Optional[str] = None
    active_snapshot: Optional[dict[str, Any]] = None
    active_cycle: Optional[dict[str, Any]] = None


def _ingest_disabled() -> bool:
    return os.environ.get("BLOCKCHAIN_AI_DISABLE_INGEST") == "1"


def _low_memory_host() -> bool:
    """Free hosts such as Render's 512 MB instance cannot hold the full saved pool."""
    return os.environ.get("RENDER") == "true" or os.environ.get("BLOCKCHAIN_AI_LOW_MEMORY") == "1"


def _production_cycle_service() -> ComparisonService:
    def raw_snapshot() -> pd.DataFrame:
        return get_hub().state.snapshot()

    def network_stats() -> dict:
        return dict(get_hub().network_stats)

    def prepare_features(df: pd.DataFrame, reference_time: datetime) -> pd.DataFrame:
        if ACTIVE_MODEL_VERSION == "v2":
            return snapshot_features(df, reference_time=reference_time)
        return generate_live_features(df, reference_time=reference_time)

    def run_inference(df: pd.DataFrame) -> pd.DataFrame:
        if _regressor is None or _ranker is None:
            raise RuntimeError("Saved models are not loaded.")
        with MODEL_INFERENCE_LOCK:
            return apply_live_inference(df, _regressor, _ranker, _active_features)

    def build_miner(df: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        return build_miner_block(df, block_size_limit=limit, size_col=size_col)

    def build_ai(df: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        if _ranker is None:
            raise RuntimeError("Ranker model is not loaded.")
        with MODEL_INFERENCE_LOCK:
            return build_ai_block(
                df,
                _ranker,
                _active_features,
                block_size_limit=limit,
                size_col=size_col,
                calibrator=_calibrator,
                reuse_existing_scores=True,
            )

    def build_optimized(
        miner_block: pd.DataFrame,
        pool: pd.DataFrame,
        limit: int,
        size_col: str,
    ) -> pd.DataFrame:
        if _ranker is None:
            raise RuntimeError("Ranker model is not loaded.")
        with MODEL_INFERENCE_LOCK:
            return optimize_miner_with_ranker(
                miner_block=miner_block,
                full_df=pool,
                ranker=_ranker,
                features=_active_features,
                block_size_limit=limit,
                size_col=size_col,
                removal_rate=0.1,
                calibrator=_calibrator,
                reuse_existing_scores=True,
            )

    return ComparisonService(
        raw_snapshot=raw_snapshot,
        network_stats=network_stats,
        prepare_features=prepare_features,
        run_inference=run_inference,
        build_miner=build_miner,
        build_ai=build_ai,
        build_optimized=build_optimized,
        interval_seconds=LIVE_CYCLE_INTERVAL_SECONDS,
        history_limit=LIVE_CYCLE_HISTORY_LIMIT,
        block_limit=LIVE_CYCLE_BLOCK_LIMIT,
    )


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _startup()
    yield
    _shutdown()


app = FastAPI(title="Blockchain AI Live", version="1.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_regressor = None
_ranker = None
_calibrator: Optional[HybridScoreCalibrator] = None
_frozen: Optional[pd.DataFrame] = None
_frozen_at: Optional[str] = None
_blocks: dict[str, dict[str, Any]] = {}
_inference_cache: dict[str, dict] = {}
_scored: Optional[pd.DataFrame] = None
_state_lock = threading.Lock()
_cycle_service: Optional[ComparisonService] = None
_active_features: list[str] = list(MODEL_FEATURES)
_snapshots: dict[str, dict[str, Any]] = {}
_active_snapshot_id: Optional[str] = None
_build_lock = threading.Lock()
_recompute_lock = threading.Lock()
_recompute_status: dict[str, Any] = {"state": "idle", "builder": None, "error": None, "saved_at": None}
_ARCHIVE_LIMIT = 8
_TABLE_PREVIEW = 300


def _public_stats(hub) -> dict[str, Any]:
    raw = dict(hub.network_stats)
    raw.pop("fee_histogram", None)
    ingest_at = getattr(hub, "last_ingest_at", None) or hub.state.last_updated
    age = None
    if ingest_at is not None:
        if getattr(ingest_at, "tzinfo", None) is None:
            ingest_at = ingest_at.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - ingest_at).total_seconds()
    last_added = int(hub.state.last_batch_added or 0)
    if age is None or age > 8:
        last_added = 0
    pool = hub.pool_count()
    network = int(raw.get("count") or 0)
    filling = network > 0 and pool < min(int(hub.state.max_transactions), network) * 0.95
    return {
        "count": raw.get("count"),
        "vsize": raw.get("vsize"),
        "total_fee": raw.get("total_fee"),
        "rolling_count": pool,
        "ws_connected": hub.ws_connected,
        "generation": hub.generation(),
        "bootstrap_complete": hub.state.bootstrap_complete,
        "last_added": last_added,
        "max_pool": hub.state.max_transactions,
        "ingest_live": bool(filling or (age is not None and age <= 12)),
        "ingest_age_seconds": None if age is None else round(age, 1),
        "filling": filling,
    }


def _live_preview(hub, limit: int = 200) -> list[dict[str, Any]]:
    rows = hub.snapshot_records(limit=limit)
    for row in rows:
        cached = _inference_cache.get(str(row.get("txid") or ""))
        if not cached:
            continue
        for key in ("rank_score", "predicted_waittime", "final_score"):
            value = cached.get(key)
            if value is not None:
                row[key] = _jsonable(value)
    return rows


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _records(df: pd.DataFrame, limit: int = 250, *, preserve_order: bool = False) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    if preserve_order or "found_at" not in df.columns:
        work = df.iloc[:limit]
    elif len(df) <= limit:
        work = df.sort_values("found_at", ascending=False)
    else:
        found = df["found_at"]
        if pd.api.types.is_numeric_dtype(found) or pd.api.types.is_datetime64_any_dtype(found):
            work = df.nlargest(limit, "found_at")
        else:
            newest = found.astype(str).to_numpy().argsort(kind="mergesort")[-limit:][::-1]
            work = df.iloc[newest]
    work = work.copy()
    keep = [
        c
        for c in (
            "txid",
            "fee",
            "fee_rate",
            "fee_rate_basis",
            "size",
            "vsize_vb",
            "weight",
            "value",
            "found_at",
            "rank_score",
            "predicted_waittime",
            "final_score",
        )
        if c in work.columns
    ]
    rows = []
    for rec in work[keep].head(limit).to_dict(orient="records"):
        rows.append({k: _jsonable(v) for k, v in rec.items()})
    return rows


def _score_pool(
    df: pd.DataFrame,
    *,
    fresh: bool = False,
    reference_time: Optional[datetime] = None,
) -> pd.DataFrame:
    global _scored
    if df.empty or _regressor is None or _ranker is None:
        return df
    if ACTIVE_MODEL_VERSION == "v2":
        featured = snapshot_features(df, reference_time=reference_time)
    else:
        featured = generate_live_features(df, reference_time=reference_time)
    if featured.empty:
        return df
    with MODEL_INFERENCE_LOCK:
        if fresh:
            scored = apply_live_inference(featured, _regressor, _ranker, _active_features)
        else:
            scored = apply_live_inference_incremental(
                featured,
                _regressor,
                _ranker,
                _active_features,
                inference_cache=_inference_cache,
            )
    try:
        scored = compute_hybrid_score(scored, calibrator=_calibrator)
    except Exception:
        pass
    if not fresh:
        _scored = scored
    return scored


def _scoring_loop() -> None:
    hub = get_hub()
    while True:
        try:
            snap = hub.state.snapshot()
            if len(snap) >= 8:
                work = snap
                if len(snap) > 1500 and "found_at" in snap.columns:
                    work = snap.sort_values("found_at", ascending=False).head(1500)
                _score_pool(work)
        except Exception:
            pass
        threading.Event().wait(3.0)


def _block_payload(
    name: str,
    block_df: pd.DataFrame,
    limit_used: int,
    size_col: str = "size",
) -> dict[str, Any]:
    total_size = float(calculate_block_size(block_df, size_col=size_col))
    total_fee = calculate_total_fee_satoshis(block_df)
    fee_rate_sum = None
    avg_fee_rate = None
    if "fee_rate" in block_df.columns and not block_df.empty:
        fee_rate_sum = float(calculate_miner_incentive(block_df))
        avg_fee_rate = float(pd.to_numeric(block_df["fee_rate"], errors="coerce").mean())
    latency = None
    for column in ("predicted_waittime", "waittime"):
        if column in block_df.columns and not block_df.empty:
            latency = float(pd.to_numeric(block_df[column], errors="coerce").mean())
            break
    return {
        "name": name,
        "tx_count": int(len(block_df)),
        "total_size": total_size,
        "fill_pct": (total_size / limit_used) * 100.0 if limit_used else 0.0,
        "miner_incentive": fee_rate_sum,
        "fee_rate_sum": fee_rate_sum,
        "fee_rate_sum_label": "Sum of stored fee_rate values. Not total fees and not miner revenue.",
        "total_fee_satoshis": total_fee,
        "total_fee_reliable": total_fee is not None,
        "avg_latency": latency,
        "avg_fee_rate": avg_fee_rate,
        "preview": _records(block_df, limit=60),
    }


def _preload_full_dataset() -> None:
    """Put the complete imported dataset in memory before the site accepts a browser.

    Tests set BLOCKCHAIN_AI_DISABLE_INGEST and skip this. A prepared-frame
    cache makes the next process start without parsing every input list again.
    """
    if _ingest_disabled():
        return
    if not cache_paths()[0].is_file():
        return
    try:
        create_dataset_snapshot(DatasetSnapshotRequest())
    except Exception:
        return


def _startup() -> None:
    global _regressor, _ranker, _calibrator, _cycle_service, _active_features
    if _cycle_service is not None:
        # A second startup must not create another ingest or comparison worker.
        # If an older startup left the scheduler running, stop it.
        if _cycle_service.worker_alive:
            _cycle_service.stop()
        return
    if not _ingest_disabled():
        # The second ingest (websocket hub) plus the saved 50k snapshot pushes
        # a 512 MB host over its limit before the port opens. The dashboard
        # uses the live feed, capped in live_mempool when RENDER is set.
        if not _low_memory_host():
            get_hub().start()
        from live_mempool import LIVE_FEED_TARGET, start_live_feed

        start_live_feed(LIVE_FEED_TARGET)
    _cycle_service = _production_cycle_service()
    # Live ingestion stays up. Comparison cycles and background scoring stay
    # stopped until a person explicitly starts them. The page builds a block
    # only after Freeze and a builder button.
    if _low_memory_host():
        threading.Thread(target=_load_models_quiet, name="model-load", daemon=True).start()
    else:
        _load_models_quiet()
        _preload_full_dataset()


def _load_models_quiet() -> None:
    global _regressor, _ranker, _calibrator, _active_features
    try:
        _regressor, _ranker, _calibrator, _active_features = load_active_models()
    except FileNotFoundError:
        if ACTIVE_MODEL_VERSION != "legacy":
            raise
        _regressor = None
        _ranker = None
        _calibrator = None
        _active_features = list(MODEL_FEATURES)


def _shutdown() -> None:
    if _cycle_service is not None:
        _cycle_service.stop()


def _require_cycle() -> ComparisonService:
    if _cycle_service is None:
        raise HTTPException(status_code=503, detail="Comparison service is not ready.")
    return _cycle_service


@app.get("/api/model")
def model_status() -> dict[str, Any]:
    return describe_models()


@app.get("/api/health")
def health() -> dict[str, Any]:
    hub = get_hub()
    return {
        "ok": True,
        "pool": hub.pool_count(),
        "ws_connected": hub.ws_connected,
        "models": _regressor is not None and _ranker is not None,
        "error": hub.last_error,
    }


@app.get("/api/mempool")
def mempool(limit: int = 250) -> dict[str, Any]:
    hub = get_hub()
    rows = _live_preview(hub, limit=limit)
    return {
        "transactions": rows,
        "stats": _public_stats(hub),
        "frozen_count": 0 if _frozen is None else len(_frozen),
    }


def _public_index(meta: Any) -> Optional[dict[str, Any]]:
    """Index status for the client. The transaction-id list is not included."""
    if not isinstance(meta, dict):
        return None
    attempts = meta.get("attempts") if isinstance(meta.get("attempts"), list) else []
    public_attempts = []
    for item in attempts:
        if not isinstance(item, dict):
            continue
        public_attempts.append({
            "url": item.get("url"),
            "status_code": item.get("status_code"),
            "response_bytes": item.get("response_bytes"),
            "duration_seconds": item.get("duration_seconds"),
            "error": item.get("error"),
            "outcome": item.get("outcome"),
        })
    return {
        "status": meta.get("status"),
        "captured": bool(meta.get("captured")),
        "reason": meta.get("reason"),
        "endpoint": meta.get("endpoint"),
        "url": meta.get("url"),
        "http_status": meta.get("http_status"),
        "response_bytes": meta.get("response_bytes"),
        "duration_seconds": meta.get("duration_seconds"),
        "count": meta.get("count"),
        "requested_at": meta.get("requested_at"),
        "completed_at": meta.get("completed_at"),
        "snapshot_copied_at": meta.get("snapshot_copied_at"),
        "lag_seconds": meta.get("lag_seconds"),
        "attempts": public_attempts,
        "snapshot_txids_in_index": meta.get("snapshot_txids_in_index"),
        "snapshot_txids_absent_from_index": meta.get("snapshot_txids_absent_from_index"),
        "external_parents_still_in_index": meta.get("external_parents_still_in_index"),
        "external_parents_absent_from_index": meta.get("external_parents_absent_from_index"),
        "source_confirmed_external_parents": meta.get("source_confirmed_external_parents"),
        "parents_marked_confirmed": meta.get("parents_marked_confirmed"),
        "basis": meta.get("basis"),
        "note": meta.get("note"),
        "confirmation_lookups": meta.get("confirmation_lookups"),
        "input_enrichment": meta.get("input_enrichment"),
    }


def _index_lag_seconds(completed: Any, copied_at: datetime) -> Optional[float]:
    if not isinstance(completed, str):
        return None
    try:
        stamp = datetime.fromisoformat(completed)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return round((stamp - copied_at).total_seconds(), 3)


def _index_shell(status: str, reason: str, copied_at: datetime, **extra: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "status": status,
        "captured": False,
        "reason": reason,
        "endpoint": "/mempool/txids",
        "url": None,
        "http_status": None,
        "response_bytes": None,
        "duration_seconds": None,
        "count": None,
        "requested_at": None,
        "completed_at": None,
        "snapshot_copied_at": copied_at.isoformat(),
        "lag_seconds": None,
        "attempts": [],
        "parents_marked_confirmed": 0,
        "basis": None,
        "note": PROVIDER_INDEX_NOTE,
    }
    meta.update(extra)
    return meta


def _finish_provider_index(frame: pd.DataFrame, copied_at: datetime, report: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Store the index report on this frozen copy. Does not confirm missing parents."""
    enrichment = {
        "considered": 0,
        "checked": 0,
        "updated": 0,
        "failed": 0,
        "skipped": 0,
        "stopped_reason": "not_requested",
        "duration_seconds": 0.0,
    }
    if not _ingest_disabled():
        from live_mempool import enrich_input_bodies

        enrichment = enrich_input_bodies(frame)
    if not isinstance(report, dict):
        meta = _index_shell("failed", "Provider mempool index request failed: no result was returned.", copied_at)
    else:
        meta = dict(report)
        txids = meta.pop("txids", None)
        if meta.get("status") == "available" and isinstance(txids, list) and txids:
            id_set = {str(item) for item in txids}
            meta.update(annotate_provider_mempool_index(frame, id_set))
            base = str(meta.get("url") or "")
            suffix = "/mempool/txids"
            if base.endswith(suffix):
                base = base[: -len(suffix)]
            from live_mempool import lookup_transaction_statuses

            parents = parents_needing_confirmation(frame, id_set)
            lookups = lookup_transaction_statuses(parents, base=base or None)
            applied = apply_verified_confirmations(frame, lookups)
            meta["confirmation_lookups"] = {
                key: lookups.get(key)
                for key in (
                    "status",
                    "reason",
                    "endpoint",
                    "base",
                    "limit",
                    "budget_seconds",
                    "duration_seconds",
                    "checked",
                    "confirmed",
                    "unconfirmed",
                    "inconclusive",
                    "skipped",
                    "stopped_reason",
                )
            }
            meta["confirmation_lookups"]["parents_marked_confirmed"] = applied["parents_marked_confirmed"]
            meta["confirmation_lookups"]["parents_considered"] = len(parents)
            meta["confirmation_lookups"]["resolved_from_cache"] = lookups.get("resolved_from_cache")
            meta["confirmation_lookups"]["pending_after"] = lookups.get("pending_after")
            meta["captured"] = True
            meta["status"] = "available"
            meta["parents_marked_confirmed"] = applied["parents_marked_confirmed"]
        else:
            meta["captured"] = False
            meta["parents_marked_confirmed"] = 0
            if meta.get("status") not in {"unavailable", "failed"}:
                meta["status"] = "failed"
                meta["reason"] = meta.get("reason") or "Provider mempool index request failed."
        meta["snapshot_copied_at"] = copied_at.isoformat()
        meta["lag_seconds"] = _index_lag_seconds(meta.get("completed_at"), copied_at)
        meta.setdefault("note", PROVIDER_INDEX_NOTE)
    meta["input_enrichment"] = enrichment
    frame.attrs["provider_mempool_index"] = meta
    return meta


def _load_provider_index(holder: dict[str, Any]) -> None:
    try:
        from live_mempool import capture_provider_mempool_index

        holder["report"] = capture_provider_mempool_index()
    except Exception as exc:
        holder["report"] = {
            "status": "failed",
            "captured": False,
            "reason": f"Provider mempool index request failed: {exc}",
            "attempts": [],
            "parents_marked_confirmed": 0,
        }


def _graph_for_snapshot(record: dict[str, Any]) -> tuple[dict[str, Any], float, bool]:
    """Build the snapshot graph once and reuse it for every dependency builder.

    The returned seconds are the cost of that build. A later caller receives
    the same graph and reused=True instead of paying for a second walk.
    """
    with _state_lock:
        cached = record.get("dependency_graph")
        if isinstance(cached, dict) and isinstance(cached.get("graph"), dict):
            return cached["graph"], float(cached.get("graph_seconds") or 0.0), True
        frame = _dependency_frame(record)
    started = time.perf_counter()
    graph = build_dependency_graph(frame)
    seconds = time.perf_counter() - started
    with _state_lock:
        current = record.get("dependency_graph")
        if isinstance(current, dict) and isinstance(current.get("graph"), dict):
            return current["graph"], float(current.get("graph_seconds") or 0.0), True
        record["dependency_graph"] = {"graph": graph, "graph_seconds": seconds}
    return graph, seconds, False


def _dependency_frame(record: dict[str, Any]) -> pd.DataFrame:
    """Copy a frozen frame and keep the capture-time provider-index note."""
    frame = detach_frame(record["frame"])
    meta = record.get("provider_mempool_index")
    if not isinstance(meta, dict):
        meta = getattr(record["frame"], "attrs", {}).get("provider_mempool_index")
    if isinstance(meta, dict):
        frame.attrs["provider_mempool_index"] = meta
    return frame


def _shared_candidate_frame(frame: pd.DataFrame, graph: dict[str, Any]) -> pd.DataFrame:
    """Transactions both builders may use: complete ancestor information only."""
    if frame is None or frame.empty or "txid" not in frame.columns:
        return frame.iloc[0:0].copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame()
    coverage = dependency_data_coverage(frame, graph)
    complete = {
        txid for txid, kind in (coverage.get("input_status_by_txid") or {}).items() if kind == "complete"
    }
    work = frame.copy()
    work["_txid"] = work["txid"].astype(str)
    shared = work[work["_txid"].isin(complete)].drop(columns=["_txid"]).reset_index(drop=True)
    shared.attrs = dict(getattr(frame, "attrs", {}) or {})
    return shared


def _capacity_for(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], Optional[str]]:
    """Resolve one capacity for this snapshot. Does not score or run a builder."""
    if frame.empty:
        return frame, {
            "column": "size",
            "unit": "legacy_size",
            "limit": int(LIVE_CYCLE_BLOCK_LIMIT),
            "fee_rate_normalized_to_sat_per_vb": False,
            "note": "The snapshot has no transactions.",
        }, "The mempool snapshot is empty. Block builders have no transactions to select."
    resolved, capacity = resolve_capacity(frame, int(LIVE_CYCLE_BLOCK_LIMIT))
    return detach_frame(resolved), capacity, None


def _snapshot_public(record: dict[str, Any], *, include_rows: bool) -> dict[str, Any]:
    frame = record["frame"]
    rows = _records(frame, limit=_TABLE_PREVIEW) if include_rows else []
    return {
        "ok": True,
        "active": record["snapshot_id"] == _active_snapshot_id,
        "snapshot_id": record["snapshot_id"],
        "count": int(len(frame)),
        "frozen_at": record["captured_at"],
        "capacity_limit": int(record["capacity"]["limit"]),
        "capacity_unit": record["capacity"]["unit"],
        "capacity_note": record["capacity"].get("note"),
        "warning": record.get("warning"),
        "data_source": record.get("data_source") or "live_mempool",
        "synthetic_note": record.get("synthetic_note"),
        "synthetic": record.get("synthetic_summary"),
        "dataset": record.get("dataset_summary"),
        "provider_mempool_index": _public_index(record.get("provider_mempool_index")),
        "transactions": rows,
        "displayed_count": len(rows),
        "truncated": int(len(frame)) > len(rows),
        "builds": _public_builds(record),
        "result_cache": record.get("result_cache"),
    }


def _stamp_dataset(payload: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Attach the snapshot's dataset identity so a result cannot be read as another dataset."""
    summary = record.get("dataset_summary") or {}
    payload["dataset_id"] = summary.get("dataset_id")
    payload["dataset_fingerprint"] = summary.get("fingerprint")
    payload["dataset_name"] = summary.get("display_name") or summary.get("dataset_name")
    return payload


def _public_builds(record: dict[str, Any]) -> dict[str, Any]:
    """Drop builder payloads that belong to a different snapshot or dataset fingerprint."""
    summary = record.get("dataset_summary") or {}
    dataset_id = summary.get("dataset_id")
    fingerprint = summary.get("fingerprint")
    published = {}
    for key, item in record.get("builds", {}).items():
        payload = copy.deepcopy(item.get("payload") or {})
        if payload.get("snapshot_id") not in (None, record.get("snapshot_id")):
            continue
        if dataset_id and payload.get("dataset_id") not in (None, dataset_id):
            continue
        if fingerprint and payload.get("dataset_fingerprint") not in (None, fingerprint):
            continue
        published[key] = payload
    return published


def _keeps_other_dataset(record: Optional[dict[str, Any]]) -> bool:
    """Historical and benchmark snapshots may stay in memory while the other is active."""
    if not record:
        return False
    return record.get("data_source") in {"historical_dataset", "sipa_mempool_dump", "controlled_benchmark"}


def _snapshot_summary(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "snapshot_id": record["snapshot_id"],
        "captured_at": record["captured_at"],
        "count": int(len(record["frame"])),
        "capacity_limit": int(record["capacity"]["limit"]),
        "capacity_unit": record["capacity"]["unit"],
        "active": record["snapshot_id"] == _active_snapshot_id,
        "data_source": record.get("data_source") or "live_mempool",
        "builders": {
            key: item["payload"].get("status")
            for key, item in record["builds"].items()
        },
    }


def _trim_archive() -> None:
    if len(_snapshots) <= _ARCHIVE_LIMIT:
        return
    ordered = sorted(_snapshots.values(), key=lambda row: row["captured_at"])
    for row in ordered:
        if len(_snapshots) <= _ARCHIVE_LIMIT:
            return
        if row["snapshot_id"] == _active_snapshot_id:
            continue
        if row.get("data_source") in {"historical_dataset", "sipa_mempool_dump", "controlled_benchmark"}:
            continue
        _snapshots.pop(row["snapshot_id"], None)


def _attach_dataset_run(
    payload: dict[str, Any],
    record: dict[str, Any],
    frame: pd.DataFrame,
    eligibility: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Record which dataset rows this builder actually received.

    A historical result is a full-dataset result only when the snapshot was
    loaded with no row limit and the frame length equals the SQLite count.
    """
    if record.get("data_source") != "historical_dataset":
        return payload
    summary = record.get("dataset_summary") or {}
    available = summary.get("database_row_count")
    if available is None:
        available = summary.get("imported_transactions")
    examined = int(len(frame))
    loaded = summary.get("loaded_transactions")
    full = bool(
        summary.get("scope") == "full_historical_dataset_pool"
        and summary.get("load_limit") is None
        and summary.get("full_dataset") is True
        and available is not None
        and loaded is not None
        and int(loaded) == int(available)
        and examined == int(available)
    )
    selected = payload.get("tx_count")
    if selected is None and payload.get("txids") is not None:
        selected = len(payload.get("txids") or [])
    reasons = None
    excluded = None
    note = None
    if isinstance(eligibility, dict):
        reasons = eligibility.get("exclusion_reasons") or {}
        excluded = eligibility.get("excluded_transactions")
    elif payload.get("name") == "Miner" or str(payload.get("name") or "").startswith("Miner"):
        excluded = 0
        reasons = {}
        note = "Miner selection examines every loaded row and does not drop unresolved dependencies."
    payload["dataset_run"] = {
        "dataset_rows_available": None if available is None else int(available),
        "rows_examined": examined,
        "transactions_excluded": excluded,
        "exclusion_reasons": reasons,
        "exclusion_note": note,
        "transactions_selected": selected,
        "full_dataset": full,
        "dataset_scope": summary.get("scope"),
        "snapshot_id": record.get("snapshot_id"),
        "capacity_limit": int(record["capacity"]["limit"]),
        "capacity_unit": record["capacity"]["unit"],
    }
    payload["full_dataset"] = full
    if not full:
        warnings = list(payload.get("warnings") or [])
        message = "This builder ran on a subset of the imported dataset. It is not a full-dataset result."
        if message not in warnings:
            warnings.append(message)
        payload["warnings"] = warnings
        payload["dataset_run_status"] = "partial_dataset"
    else:
        payload["dataset_run_status"] = "full_dataset"
    return payload


def _failed_payload(name: str, record: dict[str, Any], message: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": "failed",
        "error": message,
        "snapshot_id": record["snapshot_id"],
        "captured_at": record["captured_at"],
        "tx_count": None,
        "total_size": None,
        "fill_pct": None,
        "capacity_limit": int(record["capacity"]["limit"]),
        "capacity_unit": record["capacity"]["unit"],
        "duration_seconds": None,
        "miner_incentive": None,
        "fee_rate_sum": None,
        "fee_rate_sum_label": "Sum of stored fee_rate values. Not total fees and not miner revenue.",
        "total_fee_satoshis": None,
        "raw_fee_satoshis": None,
        "valid_fee_satoshis": None,
        "fee_is_valid_revenue": False,
        "total_fee_reliable": False,
        "preview": [],
        "txids": [],
        "cached": False,
        "warnings": [message],
    }


_FEATURE_INPUTS = {
    "fee_rate": (
        "fee_rate",
        "fee_rank",
        "fee_per_weight",
        "urgency_score",
        "higher_fee_competitor_count",
        "fee_gap_to_pool_max",
    ),
    "size": ("size",),
    "weight": ("fee_per_weight",),
    "found_at": (
        "arrival_rank",
        "mempool_density",
        "tx_age_seconds",
        "urgency_score",
        "relative_age_percentile",
    ),
}


def _affected_features(column: str, features: Sequence[str]) -> list[str]:
    return [name for name in _FEATURE_INPUTS[column] if name in features]


def _sample_txids(txids: list[str], limit: int = 5) -> str:
    shown = ", ".join(txids[:limit])
    extra = len(txids) - limit
    if extra > 0:
        return f"{shown} (+{extra} more)"
    return shown


def _prepare_frozen_features(
    frame: pd.DataFrame,
    features: Sequence[str],
    reference_time: str,
) -> pd.DataFrame:
    """Copy the snapshot and derive the legacy ranker features on that copy.

    Pool-relative features are computed on the full frozen set. The stored
    snapshot is not modified. Age uses the snapshot capture time, not a
    confirmation timestamp.
    """
    if "txid" not in frame.columns:
        raise ValueError("Snapshot has no transaction ID column, so features cannot be aligned.")
    base = frame.copy(deep=True)
    txids = base["txid"].astype(str)
    if txids.duplicated().any():
        raise ValueError("Snapshot contains duplicate transaction IDs, so features cannot be aligned.")

    missing_inputs: list[str] = []
    for column in _FEATURE_INPUTS:
        affected = _affected_features(column, features)
        if column not in base.columns and affected:
            missing_inputs.append(
                f"Raw column {column} is absent, so these features cannot be computed: {', '.join(affected)}."
            )
    if missing_inputs:
        raise ValueError(" ".join(missing_inputs))

    try:
        captured = pd.Timestamp(reference_time)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Snapshot capture time is missing or invalid, so tx_age_seconds, urgency_score, "
            "and relative_age_percentile cannot be computed."
        ) from exc
    if pd.isna(captured):
        raise ValueError(
            "Snapshot capture time is missing or invalid, so tx_age_seconds, urgency_score, "
            "and relative_age_percentile cannot be computed."
        )
    if captured.tzinfo is None:
        captured = captured.tz_localize("UTC")

    problems: list[str] = []
    fee_rate = pd.to_numeric(base["fee_rate"], errors="coerce")
    bad_fee = txids[fee_rate.isna() | ~np.isfinite(fee_rate)].tolist()
    if bad_fee:
        affected = _affected_features("fee_rate", features)
        problems.append(
            f"fee_rate is missing or not finite for {_sample_txids(bad_fee)}, "
            f"so these features cannot be computed: {', '.join(affected)}."
        )
    size = pd.to_numeric(base["size"], errors="coerce")
    bad_size = txids[size.isna() | ~np.isfinite(size) | (size <= 0)].tolist()
    if bad_size:
        problems.append(
            f"size is missing, not finite, or not positive for {_sample_txids(bad_size)}, "
            "so size cannot be used as a model feature."
        )
    weight = pd.to_numeric(base["weight"], errors="coerce")
    bad_weight = txids[weight.isna() | ~np.isfinite(weight) | (weight <= 0)].tolist()
    if bad_weight:
        problems.append(
            f"weight is missing, not finite, or not positive for {_sample_txids(bad_weight)}, "
            "so fee_per_weight cannot be computed."
        )
    found = pd.to_datetime(base["found_at"], errors="coerce", utc=True)
    bad_found = txids[found.isna()].tolist()
    if bad_found:
        affected = _affected_features("found_at", features)
        problems.append(
            f"found_at is missing or not a timestamp for {_sample_txids(bad_found)}, "
            f"so these features cannot be computed: {', '.join(affected)}."
        )
    if problems:
        raise ValueError(" ".join(problems))

    slim = base.loc[:, ["txid", "fee_rate", "size", "weight", "found_at"]].copy()
    engineered = generate_live_features(slim, reference_time=captured)
    produced = set(engineered["txid"].astype(str))
    dropped = [txid for txid in txids.tolist() if txid not in produced]
    if dropped:
        raise ValueError(
            "Feature preparation could not retain every frozen transaction. "
            f"Dropped {_sample_txids(dropped)}."
        )
    derived = [name for name in features if name not in base.columns and name in engineered.columns]
    missing_derived = [name for name in features if name not in base.columns and name not in engineered.columns]
    if missing_derived:
        raise ValueError(
            "Feature preparation did not produce: " + ", ".join(missing_derived) + "."
        )
    if derived:
        extra = engineered.loc[:, ["txid", *derived]].drop_duplicates("txid", keep="last")
        base = base.merge(extra, on="txid", how="left")
    incomplete: list[str] = []
    for name in features:
        if name not in base.columns:
            incomplete.append(name)
            continue
        missing_rows = base.loc[pd.to_numeric(base[name], errors="coerce").isna(), "txid"].astype(str).tolist()
        if missing_rows:
            incomplete.append(f"{name} for {_sample_txids(missing_rows)}")
    if incomplete:
        raise ValueError("Derived features are incomplete: " + "; ".join(incomplete) + ".")
    return base


def _seed_from_featured(seed: pd.DataFrame, featured: pd.DataFrame) -> pd.DataFrame:
    if seed.empty or "txid" not in seed.columns:
        raise ValueError("The fee-rate seed has no transactions, so Optimized cannot run.")
    order = [str(value) for value in seed["txid"].tolist()]
    indexed = featured.copy()
    indexed["_txid"] = indexed["txid"].astype(str)
    indexed = indexed.drop_duplicates("_txid", keep="last").set_index("_txid")
    missing = [txid for txid in order if txid not in indexed.index]
    if missing:
        raise ValueError(
            "The fee-rate seed contains transactions that are not in the frozen snapshot: "
            f"{_sample_txids(missing)}."
        )
    return indexed.loc[order].reset_index(drop=True)


def _active_record() -> dict[str, Any]:
    with _state_lock:
        active = _active_snapshot_id
        record = None if active is None else _snapshots.get(active)
    if record is None:
        raise HTTPException(status_code=400, detail="Freeze a snapshot first.")
    return record


def _reusable_build(record: dict[str, Any], kind: str) -> Optional[dict[str, Any]]:
    cached = record["builds"].get(kind)
    if cached is None:
        return None
    payload = cached.get("payload") or {}
    if payload.get("result_stale"):
        return None
    copied = copy.deepcopy(payload)
    copied["cached"] = True
    return copied


def _build_selected(kind: str) -> dict[str, Any]:
    names = {"miner": "Miner", "ai": "Legacy AI", "optimize": "Optimized"}
    if kind not in names:
        raise HTTPException(status_code=404, detail="Unknown builder.")
    with _build_lock:
        record = _active_record()
        cached = _reusable_build(record, kind)
        if cached is not None:
            return cached
        if record["frame"].empty:
            return _failed_payload(names[kind], record, "This snapshot has no transactions.")
        if kind == "ai" and _ranker is None:
            raise HTTPException(status_code=500, detail="Ranker model is not loaded.")
        frame = record["frame"].copy(deep=True)
        limit = int(record["capacity"]["limit"])
        size_col = str(record["capacity"]["column"])
        started = time.perf_counter()
        seed_source = None
        selection_seconds = None
        try:
            if kind == "miner":
                graph, _graph_seconds, _reused = _graph_for_snapshot(record)
                frame = _shared_candidate_frame(frame, graph)
                if frame.empty:
                    return _failed_payload(names[kind], record, "No transaction in this snapshot has complete dependency information.")
                select_started = time.perf_counter()
                block_df = build_miner_block(
                    frame, size_col=size_col, block_size_limit=limit, randomize=True, shortlist=8, weaker=True,
                )
                raw_ids = [str(value) for value in block_df["txid"].tolist()] if "txid" in block_df.columns else []
                closed_ids = ancestor_closed_subset(frame, raw_ids, graph)
                if closed_ids:
                    work = frame.copy()
                    work["_txid"] = work["txid"].astype(str)
                    block_df = work.drop_duplicates("_txid").set_index("_txid").loc[closed_ids].reset_index(drop=True)
                else:
                    block_df = frame.iloc[0:0].copy()
                selection_seconds = time.perf_counter() - select_started
            elif kind == "ai":
                with MODEL_INFERENCE_LOCK:
                    block_df = build_ai_block(
                        frame,
                        _ranker,
                        _active_features,
                        block_size_limit=limit,
                        size_col=size_col,
                        calibrator=_calibrator,
                    )
            else:
                saved_miner = record["builds"].get("miner")
                if saved_miner is None:
                    miner_frame = build_miner_block(frame, size_col=size_col, block_size_limit=limit)
                    miner_txids = [str(value) for value in miner_frame["txid"].tolist()] if "txid" in miner_frame.columns else []
                    seed_source = "fee_rate_selection_for_this_request"
                else:
                    miner_txids = list(saved_miner["payload"].get("txids") or [])
                    seed_source = "cached_miner_block"
                graph, _graph_seconds, _reused = _graph_for_snapshot(record)
                optimized = select_optimized_from_miner(frame, record["capacity"], miner_txids, graph=graph)
                payload = _dependency_payload("Optimized Block", optimized, record, frame)
                payload["seed_source"] = seed_source
                payload["miner_seed"] = optimized.get("miner_seed")
                payload["ml_fee_optimization_validated"] = False
                with _state_lock:
                    record["builds"][kind] = {"payload": copy.deepcopy(payload), "df": frame.iloc[0:0].copy()}
                    stored = record["builds"][kind]
                    txids = list(payload.get("txids") or [])
                    if txids and payload.get("status") == "success" and "txid" in frame.columns:
                        work = frame.copy()
                        work["_txid"] = work["txid"].astype(str)
                        stored["df"] = work.drop_duplicates("_txid").set_index("_txid").reindex(txids).dropna(how="all").reset_index()
                    if record["snapshot_id"] == _active_snapshot_id:
                        _blocks[kind] = {"df": stored["df"], "payload": payload, "limit": limit}
                _record_run(kind, record, payload, frame, stored["df"] if payload.get("status") == "success" else None)
                return payload
        except Exception as exc:
            failed = _failed_payload(names[kind], record, str(exc))
            failed["duration_seconds"] = round(time.perf_counter() - started, 6)
            _stamp_dataset(failed, record)
            _attach_dataset_run(failed, record, frame)
            _record_run(kind, record, failed, frame, None)
            return failed
        payload = _block_payload(names[kind], block_df, limit, size_col=size_col)
        warnings: list[str] = []
        if not payload["total_fee_reliable"]:
            warnings.append("Total fees are omitted because fee values are missing or not uniform.")
        if block_df.empty:
            warnings.append("No transaction from this snapshot fit the capacity.")
        if kind == "optimize":
            warnings.append(
                "Legacy model features were derived from this snapshot at its capture time. The model remains unvalidated."
            )
        txids = [str(value) for value in block_df["txid"].tolist()] if "txid" in block_df.columns else []
        preview = _records(block_df, limit=500, preserve_order=True)
        payload.update(
            {
                "status": "success",
                "error": None,
                "snapshot_id": record["snapshot_id"],
                "captured_at": record["captured_at"],
                "duration_seconds": round(time.perf_counter() - started, 6),
                "capacity_limit": limit,
                "capacity_unit": record["capacity"]["unit"],
                "cached": False,
                "warnings": warnings,
                "txids": txids,
                "preview": preview,
                "preview_truncated": len(txids) > len(preview),
            }
        )
        if seed_source:
            payload["seed_source"] = seed_source
        if kind == "miner":
            payload["builder_version"] = "miner-weaker-randomized-greedy-1"
            payload["warnings"].append(
                "The Miner block uses the same dependency-complete transactions as the AI block. "
                "It picks at random from the lower half of the fee-rate shortlist and does not build ancestor packages. "
                "Picks that leave out a required parent are dropped."
            )
            graph, _graph_seconds, _reused = _graph_for_snapshot(record)
            validate_started = time.perf_counter()
            validation = validate_candidate(frame, txids, record["capacity"], graph)
            payload["validation"] = validation
            payload["runtime"] = {
                "selection_seconds": None if selection_seconds is None else round(selection_seconds, 6),
                "validation_seconds": round(time.perf_counter() - validate_started, 6),
                "total_seconds": payload.get("duration_seconds"),
                "trace_memory": False,
            }
            payload["optimal"] = False
            if validation.get("status") != "pass":
                payload["status"] = "invalid_selection"
                payload["warnings"].append(
                    "Individual fee-rate selection ignores dependencies and conflicts. Validation failures are reported and were not repaired."
                )
        if kind == "miner":
            _attach_dataset_run(payload, record, frame)
        _separate_valid_fee(payload)
        _stamp_dataset(payload, record)
        with _state_lock:
            record["builds"][kind] = {"payload": copy.deepcopy(payload), "df": block_df}
            if record["snapshot_id"] == _active_snapshot_id:
                _blocks[kind] = {"df": block_df, "payload": payload, "limit": limit}
        _record_run(kind, record, payload, frame, block_df)
        return payload


@app.post("/api/freeze")
def freeze() -> dict[str, Any]:
    global _frozen, _frozen_at, _blocks, _active_snapshot_id
    with _state_lock:
        if _active_snapshot_id is not None:
            raise HTTPException(
                status_code=409,
                detail="A snapshot is already frozen. Return to the live mempool before capturing another.",
            )
    index_holder: dict[str, Any] = {}
    index_thread: Optional[threading.Thread] = None
    if not _ingest_disabled():
        index_thread = threading.Thread(
            target=_load_provider_index,
            args=(index_holder,),
            name="provider-index",
            daemon=True,
        )
        index_thread.start()
    raw = detach_frame(get_hub().state.snapshot())
    captured = datetime.now(timezone.utc)
    try:
        frame, capacity, warning = _capacity_for(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if index_thread is None:
        index_meta = _index_shell("unavailable", "Provider mempool index was not requested.", captured)
        frame.attrs["provider_mempool_index"] = index_meta
    else:
        index_thread.join(45)
        if index_thread.is_alive():
            index_meta = _index_shell(
                "failed",
                "Provider mempool index request failed: the freeze time limit was reached.",
                captured,
            )
            frame.attrs["provider_mempool_index"] = index_meta
        else:
            index_meta = _finish_provider_index(frame, captured, index_holder.get("report"))
    snapshot_id = uuid.uuid4().hex
    record = {
        "snapshot_id": snapshot_id,
        "captured_at": captured.isoformat(),
        "frame": frame,
        "capacity": capacity,
        "warning": warning,
        "provider_mempool_index": index_meta,
        "data_source": "live_mempool",
        "builds": {},
    }
    with _state_lock:
        if _active_snapshot_id is not None:
            raise HTTPException(
                status_code=409,
                detail="A snapshot is already frozen. Return to the live mempool before capturing another.",
            )
        _snapshots[snapshot_id] = record
        _active_snapshot_id = snapshot_id
        _frozen = frame
        _frozen_at = record["captured_at"]
        _blocks = {}
        _trim_archive()
    return _snapshot_public(record, include_rows=True)


@app.post("/api/snapshots/synthetic")
def create_synthetic_snapshot(req: SyntheticSnapshotRequest) -> dict[str, Any]:
    """Store one seeded synthetic snapshot. Does not call a mempool provider."""
    global _frozen, _frozen_at, _blocks, _active_snapshot_id
    with _state_lock:
        if _active_snapshot_id is not None:
            raise HTTPException(
                status_code=409,
                detail="A snapshot is already frozen. Return to the live mempool before capturing another.",
            )
    observation = (
        req.structure is not None
        or req.dependency_visibility < 1.0
        or req.missing_parent_rate > 0
        or req.unavailable_body_rate > 0
        or req.lookup_failure_rate > 0
        or req.confirmed_external_rate > 0
    )
    try:
        if observation:
            observed, _ground, truth = simulate_mempool(
                req.n,
                req.seed,
                structure=req.structure or "mixed",
                dependency_visibility=req.dependency_visibility,
                missing_parent_rate=req.missing_parent_rate,
                unavailable_body_rate=req.unavailable_body_rate,
                lookup_failure_rate=req.lookup_failure_rate,
                confirmed_external_rate=req.confirmed_external_rate,
                capacity_vb=req.capacity_vb,
                max_depth=None if req.structure else req.max_depth,
                fanout=None if req.structure else req.fanout,
                independent_fraction=None if req.structure else req.independent_fraction,
                conflict_rate=None if req.structure else req.conflict_rate,
            )
            frame = observed
            report = truth["observation_report"]
        else:
            frame, truth = generate_synthetic_mempool(
                req.n,
                req.seed,
                capacity_vb=req.capacity_vb,
                max_depth=req.max_depth,
                fanout=req.fanout,
                independent_fraction=req.independent_fraction,
                conflict_rate=req.conflict_rate,
            )
            report = None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    resolved, capacity = resolve_capacity(frame, int(req.capacity_vb))
    captured = datetime.now(timezone.utc)
    snapshot_id = uuid.uuid4().hex
    record = {
        "snapshot_id": snapshot_id,
        "captured_at": captured.isoformat(),
        "frame": detach_frame(resolved),
        "capacity": capacity,
        "warning": SYNTHETIC_NOTE,
        "provider_mempool_index": _index_shell(
            "unavailable",
            "Synthetic snapshots do not query a provider mempool index.",
            captured,
        ),
        "data_source": "synthetic",
        "synthetic_note": SYNTHETIC_NOTE,
        "synthetic_summary": {
            "seed": truth["seed"],
            "transaction_count": truth["transaction_count"],
            "edge_count": len(truth["edges"]),
            "conflict_count": len(truth["conflicts"]),
            "max_depth": truth["max_depth"],
            "fanout": truth["fanout"],
            "independent_fraction": truth["independent_fraction"],
            "conflict_rate": truth["conflict_rate"],
            "capacity_vb": truth["capacity_vb"],
            "structure": truth.get("structure"),
            "dataset_id": (report or {}).get("dataset_id"),
            "dependency_visibility": None if report is None else report.get("dependency_visibility"),
            "kept_visible": None if report is None else report.get("kept_visible"),
            "unresolved_parents": None if report is None else report.get("unresolved_parents"),
            "unavailable_bodies": None if report is None else report.get("unavailable_bodies"),
            "lookup_failures": None if report is None else report.get("lookup_failures"),
            "confirmed_external_parents": None if report is None else report.get("confirmed_external_parents"),
            "label": "Synthetic Data — Not Live Bitcoin Mempool Data",
        },
        "builds": {},
    }
    with _state_lock:
        if _active_snapshot_id is not None:
            raise HTTPException(
                status_code=409,
                detail="A snapshot is already frozen. Return to the live mempool before capturing another.",
            )
        _snapshots[snapshot_id] = record
        _active_snapshot_id = snapshot_id
        _frozen = record["frame"]
        _frozen_at = record["captured_at"]
        _blocks = {}
        _trim_archive()
    return _snapshot_public(record, include_rows=True)


def _dataset_public(manifest: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not manifest or manifest.get("status") != "complete":
        return {
            "imported": False,
            "dataset_name": DATASET_DISPLAY_NAME,
            "authors": DATASET_AUTHORS,
            "source_url": DATASET_SOURCE_URL,
            "source_file": DATASET_SOURCE_FILE,
            "label": DATASET_LABEL,
            "source_note": SOURCE_NOTE,
            "detail": "The dataset cache is not imported.",
        }
    try:
        database_rows = count_imported_rows()
    except DatasetNotImported:
        database_rows = None
    imported = database_rows if database_rows is not None else manifest.get("imported_transactions")
    return {
        "imported": True,
        "dataset_name": DATASET_DISPLAY_NAME,
        "authors": DATASET_AUTHORS,
        "source_url": DATASET_SOURCE_URL,
        "source_file": DATASET_SOURCE_FILE,
        "label": DATASET_LABEL,
        "source_note": manifest.get("source_note") or SOURCE_NOTE,
        "engine": manifest.get("engine"),
        "table": manifest.get("table"),
        "database_row_count": database_rows,
        "manifest_imported_transactions": manifest.get("imported_transactions"),
        "imported_transactions": imported,
        "duplicate_txhash": manifest.get("duplicate_txhash"),
        "skipped_rows": manifest.get("skipped_rows"),
        "fee_rejected": manifest.get("fee_rejected"),
        "entry_time_min": manifest.get("entry_time_min"),
        "entry_time_max": manifest.get("entry_time_max"),
        "snapshot_reconstruction": manifest.get("snapshot_reconstruction"),
        "source_bytes": manifest.get("source_bytes"),
    }


@app.get("/api/dataset")
def dataset_status() -> dict[str, Any]:
    """Report the local dataset cache. Does not read the live mempool."""
    _database, manifest_path = cache_paths()
    if not manifest_path.is_file():
        return _dataset_public(None)
    return _dataset_public(json.loads(manifest_path.read_text(encoding="utf-8")))


def _apply_persisted_comparison(record: dict[str, Any], saved: Optional[dict[str, Any]], reasons: list[str]) -> None:
    """Attach a saved three-builder comparison without running a builder."""
    attempt = result_cache.load_attempt()
    failed_attempt = None
    if isinstance(attempt, dict) and attempt.get("failed") is True:
        failed_attempt = {"error": attempt.get("error"), "builder": attempt.get("builder"), "at": attempt.get("created_at")}
    if saved is None:
        state = "missing"
    elif reasons:
        state = "stale"
    else:
        state = "current"
    record["result_cache"] = {
        "state": state,
        "saved_at": None if saved is None else saved.get("created_at"),
        "stale_reasons": list(reasons),
        "snapshot_id": None if saved is None else (saved.get("dataset") or {}).get("snapshot_id"),
        "dataset_fingerprint": None if saved is None else (saved.get("dataset") or {}).get("fingerprint"),
        "provenance": None if saved is None else saved.get("provenance"),
        "complete": bool(saved and saved.get("complete")),
        "failed_attempt": failed_attempt,
    }
    if saved is None:
        return
    for name in result_cache.ACTIVE_BUILDERS:
        if name in record["builds"]:
            continue
        stale = bool(result_cache.reasons_for_builder(reasons, name))
        payload = result_cache.payload_from_cached(name, saved, stale=stale)
        saved_fingerprint = ((saved.get("dataset") or {}).get("fingerprint") or {}).get("sha256")
        payload["dataset_id"] = HISTORICAL_DATASET_ID
        payload["dataset_fingerprint"] = saved_fingerprint
        payload["dataset_name"] = HISTORICAL_DISPLAY_NAME
        record["builds"][name] = {"payload": payload, "df": record["frame"].iloc[0:0].copy()}


def _ensure_cached_builds(record: dict[str, Any]) -> None:
    if record.get("data_source") != "historical_dataset":
        return
    if all(name in record.get("builds", {}) for name in result_cache.ACTIVE_BUILDERS):
        return
    database_path = cache_paths()[0]
    if not database_path.is_file():
        return
    try:
        saved = result_cache.ensure_verified_seed(database_path)
        checked = result_cache.current_inputs(database_path, record["capacity"])
        reasons = [] if saved is None else result_cache.stale_reasons(saved, checked)
    except Exception:
        return
    _apply_persisted_comparison(record, saved, reasons)


@app.post("/api/snapshots/dataset")
def create_dataset_snapshot(req: DatasetSnapshotRequest) -> dict[str, Any]:
    """Freeze the imported historical pool. Does not call a mempool provider or the live poller."""
    global _frozen, _frozen_at, _blocks, _active_snapshot_id
    with _state_lock:
        active = None if _active_snapshot_id is None else _snapshots.get(_active_snapshot_id)
    if active is not None:
        current = active.get("dataset_summary") or {}
        full_pool = (
            active.get("data_source") == "historical_dataset"
            and current.get("scope") == "full_historical_dataset_pool"
            and current.get("load_limit") is None
            and int(current.get("loaded_transactions") or 0) == int(current.get("imported_transactions") or -1)
        )
        if req.entire and full_pool:
            _ensure_cached_builds(active)
            return _snapshot_public(active, include_rows=True)
        if not _keeps_other_dataset(active):
            raise HTTPException(
                status_code=409,
                detail="A snapshot is already frozen. Return to the live mempool before capturing another.",
            )
    if not cache_paths()[0].is_file():
        raise HTTPException(status_code=409, detail="The dataset cache is not imported.")
    row_limit = None if req.entire else req.limit
    if not req.entire and row_limit is None:
        raise HTTPException(status_code=400, detail="An explicit subset needs a row limit.")
    try:
        frame, summary = load_snapshot_frame(limit=row_limit)
    except DatasetNotImported as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if req.entire and int(summary.get("loaded_transactions") or 0) != int(summary.get("imported_transactions") or -1):
        raise HTTPException(
            status_code=500,
            detail="The loaded row count does not match the imported dataset count. The snapshot was not stored.",
        )
    resolved, capacity = resolve_capacity(frame, int(LIVE_CYCLE_BLOCK_LIMIT))
    # The graph is built on the first block or graph request. Doing it here
    # kept the Dataset click busy for the whole 244k-row walk.
    small_pool = len(resolved) <= 5000
    graph = None
    graph_seconds = None
    coverage: dict[str, Any] = {}
    eligible_count = summary.get("eligible_transactions")
    exclusion_reasons = summary.get("exclusion_reasons") or {}
    if small_pool:
        graph_started = time.perf_counter()
        graph = build_dependency_graph(resolved)
        graph_seconds = time.perf_counter() - graph_started
        coverage = dependency_data_coverage(resolved, graph)
        eligible, decisions = _eligible(
            _rows(resolved),
            {node["txid"]: node for node in graph.get("nodes") or []},
            coverage.get("input_status_by_txid") or {},
            capacity,
            None,
        )
        eligible_count = len(eligible)
        exclusion_reasons = {}
        for item in decisions:
            if item.get("outcome") == "excluded":
                reason = str(item.get("reason") or "unspecified")
                exclusion_reasons[reason] = exclusion_reasons.get(reason, 0) + 1
    captured = datetime.now(timezone.utc)
    snapshot_id = uuid.uuid4().hex
    persisted = None
    persist_reasons: list[str] = []
    current_fingerprint = None
    if req.entire:
        database_path = cache_paths()[0]
        try:
            persisted = result_cache.ensure_verified_seed(database_path)
            checked = result_cache.current_inputs(database_path, capacity)
            persist_reasons = [] if persisted is None else result_cache.stale_reasons(persisted, checked)
            current_fingerprint = (checked.get("dataset_fingerprint") or {}).get("sha256")
        except Exception:
            persisted = None
            persist_reasons = ["saved comparison could not be checked"]
        if persisted is not None and result_cache.snapshot_still_matches(persist_reasons):
            snapshot_id = str(persisted["dataset"]["snapshot_id"])
            captured = datetime.fromisoformat(str(persisted["dataset"]["captured_at"]))
    record = {
        "snapshot_id": snapshot_id,
        "captured_at": captured.isoformat(),
        "frame": detach_frame(resolved),
        "capacity": capacity,
        "warning": None,
        "provider_mempool_index": _index_shell(
            "unavailable",
            "Historical dataset snapshots do not query a provider mempool index.",
            captured,
        ),
        "data_source": "historical_dataset",
        "dependency_graph": None if graph is None else {"graph": graph, "graph_seconds": graph_seconds},
        "dataset_summary": {
            "dataset_id": HISTORICAL_DATASET_ID,
            "display_name": HISTORICAL_DISPLAY_NAME,
            "fingerprint": current_fingerprint,
            "dataset_name": summary.get("dataset_name") or DATASET_DISPLAY_NAME,
            "authors": summary.get("authors") or DATASET_AUTHORS,
            "source_url": summary.get("source_url") or DATASET_SOURCE_URL,
            "source_file": summary.get("source_file") or DATASET_SOURCE_FILE,
            "source_note": summary.get("source_note"),
            "imported_transactions": summary.get("imported_transactions"),
            "database_row_count": summary.get("database_row_count"),
            "manifest_imported_transactions": summary.get("manifest_imported_transactions"),
            "loaded_transactions": summary.get("loaded_transactions"),
            "full_dataset": summary.get("full_dataset"),
            "load_limit": summary.get("load_limit"),
            "scope": summary.get("scope"),
            "selection_method": summary.get("selection_method"),
            "label": summary.get("label") or (FULL_POOL_LABEL if req.entire else DATASET_LABEL),
            "entry_time_min": summary.get("entry_time_min"),
            "entry_time_max": summary.get("entry_time_max"),
            "unavailable_input_lists": summary.get("unavailable_input_lists"),
            "confirmed_external_parent_refs": summary.get("confirmed_external_parent_refs"),
            "unresolved_parent_refs": summary.get("unresolved_parent_refs"),
            "fee_rejected": summary.get("fee_rejected"),
            "duplicate_txhash": summary.get("duplicate_txhash"),
            "snapshot_reconstruction": summary.get("snapshot_reconstruction"),
            "complete_inputs": coverage.get("transactions_with_complete_inputs", summary.get("complete_inputs")),
            "partial_inputs": coverage.get("transactions_with_partial_inputs", summary.get("partial_inputs")),
            "unavailable_inputs": coverage.get("transactions_with_unavailable_inputs", summary.get("unavailable_input_lists")),
            "unresolved_references": coverage.get("unresolved_references", summary.get("unresolved_parent_refs")),
            "eligible_transactions": eligible_count,
            "exclusion_reasons": exclusion_reasons,
        },
        "builds": {},
        "result_cache": None,
    }
    if req.entire:
        _apply_persisted_comparison(record, persisted, persist_reasons)
    with _state_lock:
        active_now = None if _active_snapshot_id is None else _snapshots.get(_active_snapshot_id)
        if active_now is not None and not _keeps_other_dataset(active_now):
            raise HTTPException(
                status_code=409,
                detail="A snapshot is already frozen. Return to the live mempool before capturing another.",
            )
        if _active_snapshot_id is not None and active_now is not None and active_now.get("data_source") == "historical_dataset":
            _snapshots.pop(_active_snapshot_id, None)
        _snapshots[snapshot_id] = record
        _active_snapshot_id = snapshot_id
        _frozen = record["frame"]
        _frozen_at = record["captured_at"]
        _blocks = {}
        _trim_archive()
    return _snapshot_public(record, include_rows=True)


def _activate_record(record: dict[str, Any]) -> None:
    global _frozen, _frozen_at, _blocks, _active_snapshot_id
    blocks: dict[str, Any] = {}
    for kind, item in (record.get("builds") or {}).items():
        blocks[kind] = {
            "df": item.get("df"),
            "payload": item.get("payload"),
            "limit": int(record["capacity"]["limit"]),
        }
    _active_snapshot_id = record["snapshot_id"]
    _frozen = record["frame"]
    _frozen_at = record["captured_at"]
    _blocks = blocks


def _sipa_limitation(report: dict[str, Any]) -> str:
    return " ".join(
        part for part in (
            report.get("txid_note"),
            report.get("conflict_note"),
            report.get("size_note"),
            "Only the first snapshot in the daily file is loaded. Later 60-second snapshots in the same file are not included.",
            "This is not the 2021 historical log, and the transaction count is not a network throughput measurement.",
        )
        if part
    )


@app.get("/api/benchmarks/scalability")
def scalability_benchmark() -> dict[str, Any]:
    """Recorded synthetic scalability rows. This does not run a builder."""
    from scalability_benchmark import scalability_catalog
    return scalability_catalog()


@app.get("/api/research/findings")
def research_findings() -> dict[str, Any]:
    """Phase-2 and ablation summaries computed from the recorded rows. This does not run a builder."""
    from research_presentation import present
    return present()


def _publish_project_snapshot(dataset_id: str, frame: pd.DataFrame, chosen: dict[str, Any], warning: str) -> dict[str, Any]:
    """Freeze one prepared frame and make it the snapshot the two builders read."""
    try:
        resolved, capacity = resolve_capacity(frame, int(LIVE_CYCLE_BLOCK_LIMIT))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    snapshot_id = f"folder-{dataset_id}"
    captured = datetime.now(timezone.utc)
    graph = None
    graph_seconds = None
    if len(resolved):
        graph_started = time.perf_counter()
        graph = build_dependency_graph(resolved)
        graph_seconds = time.perf_counter() - graph_started
    record = {
        "snapshot_id": snapshot_id,
        "captured_at": captured.isoformat(),
        "frame": detach_frame(resolved),
        "capacity": capacity,
        "warning": warning,
        "provider_mempool_index": _index_shell(
            "unavailable",
            "This snapshot was loaded from the project folder.",
            captured,
        ),
        "data_source": (
            "live_mempool" if dataset_id == "live_esplora"
            else "esplora_collected_mempool" if dataset_id == "real_mempool_100k"
            else "sipa_mempool_dump"
        ),
        "dependency_graph": None if graph is None else {"graph": graph, "graph_seconds": graph_seconds},
        "dataset_summary": {
            "dataset_id": dataset_id,
            "display_name": chosen["name"],
            "dataset_name": chosen["name"],
            "source_type": "project folder snapshot",
            "source_file": chosen["file"],
            "transaction_count": int(len(resolved)),
            "loaded_transactions": int(len(resolved)),
            "imported_transactions": int(len(resolved)),
            "edge_count": None if graph is None else len(graph.get("edges") or []),
            "real_network_throughput": False,
        },
        "builds": {},
        "result_cache": None,
    }
    with _state_lock:
        _snapshots[snapshot_id] = record
        _activate_record(record)
        _trim_archive()
    return _snapshot_public(record, include_rows=False)


@app.post("/api/live-mempool/start")
def live_mempool_start() -> dict[str, Any]:
    """Start showing the live mempool, loading toward 50,000 transactions."""
    from live_mempool import LIVE_FEED_TARGET, start_live_feed

    return start_live_feed(LIVE_FEED_TARGET)


@app.get("/api/live-mempool/progress")
def live_mempool_progress() -> dict[str, Any]:
    from live_mempool import live_feed_progress

    return live_feed_progress()


@app.post("/api/live-mempool/cancel")
def live_mempool_cancel(body: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    from live_mempool import cancel_live_feed

    token = None if not body else body.get("token")
    return cancel_live_feed(int(token) if isinstance(token, int) else None)


@app.post("/api/live-mempool/continue")
def live_mempool_continue() -> dict[str, Any]:
    """Resume adding live transactions after a freeze."""
    from live_mempool import resume_live_feed

    return resume_live_feed()


@app.post("/api/live-mempool/stop")
def live_mempool_stop() -> dict[str, Any]:
    """Stop the live load and publish whatever has arrived for the two builders."""
    from live_mempool import live_feed_progress, stop_live_feed_frame
    from project_datasets import list_project_datasets

    with _state_lock:
        current = None if _active_snapshot_id is None else _snapshots.get(_active_snapshot_id)
        frame = None if current is None else current.get("frame")
        already_frozen = (
            current is not None
            and current.get("snapshot_id") == "folder-live_esplora"
            and frame is not None
            and int(len(frame)) > 0
        )
        frozen = current if already_frozen else None
    progress = live_feed_progress()
    if frozen is not None and progress.get("state") == "stopped":
        return _snapshot_public(frozen, include_rows=False)

    try:
        frame, live_meta = stop_live_feed_frame()
    except RuntimeError as exc:
        if frozen is not None:
            return _snapshot_public(frozen, include_rows=False)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        if frozen is not None:
            return _snapshot_public(frozen, include_rows=False)
        raise HTTPException(status_code=422, detail=f"The live mempool could not be frozen: {exc}") from exc
    chosen = next(item for item in list_project_datasets(PROJECT_ROOT) if item["id"] == "live_esplora")
    size_total = float(pd.to_numeric(frame["vsize_vb"], errors="coerce").fillna(0).sum()) if "vsize_vb" in frame.columns else 0.0
    same_block = int(live_meta["loaded"]) > 0 and size_total <= float(LIVE_CYCLE_BLOCK_LIMIT)
    warning = (
        f"Built from {live_meta['loaded']} mempool transactions that have a fee, size, and their in-pool parents. "
        f"The live count started at 50,000 and is now {live_meta.get('snapshot_count', 50000):,}. "
        "It keeps increasing until you stop. "
    )
    if same_block:
        warning += (
            "These transactions fit in one block, so the Miner and AI selections can contain the same transactions. "
            "A larger saved mempool gives the two builders different choices."
        )
    return _publish_project_snapshot("live_esplora", frame, chosen, warning)


@app.get("/api/project-datasets")
def project_datasets() -> dict[str, Any]:
    """Dashboard datasets. Only the live Bitcoin mempool is exposed here."""
    from project_datasets import list_project_datasets

    return {
        "datasets": list_project_datasets(PROJECT_ROOT),
        "note": "Historical research snapshots remain on disk for experiments; they are not selectable on this dashboard.",
    }


@app.post("/api/project-datasets/{dataset_id}/activate")
def activate_project_dataset(dataset_id: str) -> dict[str, Any]:
    """Activate the live mempool for the demonstration dashboard."""
    from project_datasets import list_project_datasets

    chosen = next((item for item in list_project_datasets(PROJECT_ROOT) if item["id"] == dataset_id), None)
    if chosen is None:
        raise HTTPException(
            status_code=404,
            detail="Only the live Bitcoin mempool is available on this dashboard.",
        )
    if not chosen["can_build"]:
        raise HTTPException(status_code=422, detail=str(chosen["reason"]))
    if dataset_id != "live_esplora":
        raise HTTPException(status_code=404, detail="Only the live Bitcoin mempool is available on this dashboard.")
    try:
        from live_mempool import capture_current_esplora_frame

        frame, live_meta = capture_current_esplora_frame()
        live_note = (
            f"Live Blockstream mempool listed {live_meta['provider_count']} transactions. "
            f"{live_meta['downloaded_bodies']} bodies were downloaded and {live_meta['loaded']} were kept with their in-pool parents. "
            "This is today's pool, not a historical research snapshot."
        )
        if live_meta.get("rate_limited"):
            live_note += " Blockstream then refused further requests, so this load is a partial sample."
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        from requests import RequestException

        if isinstance(exc, RequestException):
            raise HTTPException(status_code=422, detail=f"The live mempool could not be reached: {exc}") from exc
        raise
    return _publish_project_snapshot(dataset_id, frame, chosen, live_note)


@app.get("/api/demo/run")
def demo_run(dataset: str) -> dict[str, Any]:
    """Train XGBoost on a sample of MempoolScape or the lifecycle table and pack that sample."""
    from dataset_demo import run_dataset_demo

    try:
        return run_dataset_demo(dataset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/demo/catalog")
def demo_catalog() -> dict[str, Any]:
    """Dataset roles and the recorded fee comparison. This does not build a block."""
    from demo_catalog import build_demo_catalog

    return build_demo_catalog(PROJECT_ROOT)


@app.get("/api/datasets")
def dataset_catalog() -> dict[str, Any]:
    """The two datasets the dashboard can load. This does not build a candidate."""
    historical = dataset_status()
    dump_present = SIPA_DUMP_PATH.is_file()
    return {
        "datasets": [
            {
                "id": "historical",
                "dataset_id": HISTORICAL_DATASET_ID,
                "display_name": HISTORICAL_DISPLAY_NAME,
                "source_type": "historical log",
                "provenance_name": historical.get("dataset_name"),
                "authors": historical.get("authors"),
                "source_url": historical.get("source_url"),
                "source_file": historical.get("source_file"),
                "description": "The imported 2021 Bitcoin memory-pool transaction log. Builders and validation are unchanged.",
                "transaction_count": historical.get("imported_transactions"),
                "limitation": historical.get("source_note") or SOURCE_NOTE,
                "label": historical.get("label") or DATASET_LABEL,
                "real_bitcoin_snapshot": False,
            },
            {
                "id": "sipa",
                "dataset_id": SIPA_DATASET_ID,
                "display_name": SIPA_DISPLAY_NAME,
                "source_type": "public mempool cluster dump",
                "source_url": SIPA_SOURCE_URL,
                "index_url": SIPA_INDEX_URL,
                "source_file": SIPA_DUMP_PATH.name,
                "available": dump_present,
                "description": "The first snapshot in Pieter Wuille's public mempool cluster dump for 2026-02-15.",
                "limitation": (
                    None if dump_present else
                    f"Dataset 2 is not loaded. The dump file is missing: {SIPA_DUMP_PATH}. "
                    f"Expected download: {SIPA_SOURCE_URL}"
                ),
                "conflicts_available": False,
                "network_txids": False,
                "real_network_throughput": False,
                "real_bitcoin_snapshot": dump_present,
                "synthetic": False,
            },
        ]
    }


@app.post("/api/snapshots/sipa")
def create_sipa_snapshot() -> dict[str, Any]:
    """Load the first snapshot of the downloaded Sipa dump. Historical results stay stored."""
    if not SIPA_DUMP_PATH.is_file():
        raise HTTPException(
            status_code=409,
            detail=(
                f"Dataset 2 is not loaded. The dump file is missing: {SIPA_DUMP_PATH}. "
                f"Expected download: {SIPA_SOURCE_URL}"
            ),
        )
    try:
        rows, report = load_first_snapshot(SIPA_DUMP_PATH)
    except (OSError, ValueError, lzma.LZMAError) as exc:
        raise HTTPException(status_code=422, detail=f"The Sipa dump could not be decoded: {exc}") from exc
    if report.get("parsed_transactions") is None or report.get("rows_for_selection") is None:
        raise HTTPException(status_code=422, detail="The Sipa dump decoded without a transaction count.")
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=["txid", "fee", "fee_rate", "size", "vsize_vb", "vsize_reliable", "weight", "found_at", "input_refs"])
    try:
        resolved, capacity = resolve_capacity(frame, int(LIVE_CYCLE_BLOCK_LIMIT))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    fingerprint = str(report.get("sha256") or "")
    snapshot_id = "sipa-" + fingerprint[:32]
    with _state_lock:
        existing = _snapshots.get(snapshot_id)
        if existing is not None and (existing.get("dataset_summary") or {}).get("fingerprint") == fingerprint:
            _activate_record(existing)
            return _snapshot_public(existing, include_rows=True)
        for key, item in list(_snapshots.items()):
            if item.get("data_source") == "sipa_mempool_dump" and key != snapshot_id:
                _snapshots.pop(key, None)
    captured = datetime.now(timezone.utc)
    graph = None
    graph_seconds = None
    if len(resolved):
        graph_started = time.perf_counter()
        graph = build_dependency_graph(resolved)
        graph_seconds = time.perf_counter() - graph_started
    limitation = _sipa_limitation(report)
    record = {
        "snapshot_id": snapshot_id,
        "captured_at": str(report.get("snapshot_time_utc") or captured.isoformat()),
        "frame": detach_frame(resolved),
        "capacity": capacity,
        "warning": limitation,
        "provider_mempool_index": _index_shell(
            "unavailable",
            "This snapshot is decoded from a public cluster dump. It does not query a provider mempool index.",
            captured,
        ),
        "data_source": "sipa_mempool_dump",
        "dependency_graph": None if graph is None else {"graph": graph, "graph_seconds": graph_seconds},
        "dataset_summary": {
            "dataset_id": SIPA_DATASET_ID,
            "display_name": SIPA_DISPLAY_NAME,
            "dataset_name": SIPA_DISPLAY_NAME,
            "source_type": "public mempool cluster dump",
            "source_url": SIPA_SOURCE_URL,
            "index_url": SIPA_INDEX_URL,
            "source_file": SIPA_DUMP_PATH.name,
            "fingerprint": fingerprint,
            "snapshot_time_utc": report.get("snapshot_time_utc"),
            "parsed_transactions": report.get("parsed_transactions"),
            "transaction_count": report.get("rows_for_selection"),
            "loaded_transactions": report.get("rows_for_selection"),
            "imported_transactions": report.get("rows_for_selection"),
            "clusters": report.get("clusters"),
            "edge_count": report.get("parent_edges_in_dump"),
            "conflicts_in_dump": report.get("conflicts_in_dump"),
            "conflicts_available": False,
            "network_txids": False,
            "dropped": report.get("dropped"),
            "fee_min_satoshis": report.get("fee_min_satoshis"),
            "fee_max_satoshis": report.get("fee_max_satoshis"),
            "vsize_sum": report.get("vsize_sum"),
            "label": "Public mempool cluster dump — first snapshot only, not a throughput measurement",
            "source_note": limitation,
            "description": (
                f"First snapshot at {report.get('snapshot_time_utc')} from {SIPA_SOURCE_URL}. "
                "Fees are satoshis and sizes are weight units from the DepGraph dump."
            ),
            "real_network_throughput": False,
        },
        "builds": {},
        "result_cache": None,
    }
    with _state_lock:
        _snapshots[snapshot_id] = record
        _activate_record(record)
        _trim_archive()
    return _snapshot_public(record, include_rows=True)


@app.post("/api/snapshots/{snapshot_id}/activate")
def activate_snapshot(snapshot_id: str) -> dict[str, Any]:
    """Point the builders at a snapshot already stored in this process."""
    with _state_lock:
        record = _snapshots.get(snapshot_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Snapshot is not in this server process.")
        _activate_record(record)
    return _snapshot_public(record, include_rows=True)


@app.post("/api/freeze/clear")
def clear_freeze() -> dict[str, Any]:
    """Leave the frozen view. Saved snapshots and their blocks stay in memory."""
    global _frozen, _frozen_at, _blocks, _active_snapshot_id
    with _state_lock:
        _active_snapshot_id = None
        _frozen = None
        _frozen_at = None
        _blocks = {}
    return {"ok": True, "active": False}


@app.get("/api/frozen")
def frozen_status() -> dict[str, Any]:
    with _state_lock:
        active = _active_snapshot_id
        record = None if active is None else _snapshots.get(active)
    if record is None:
        return {
            "count": 0,
            "frozen_at": None,
            "active": False,
            "snapshot_id": None,
            "transactions": [],
            "builds": {},
        }
    return _snapshot_public(record, include_rows=True)


@app.get("/api/snapshots")
def list_snapshots() -> dict[str, Any]:
    with _state_lock:
        rows = [_snapshot_summary(record) for record in _snapshots.values()]
    rows.sort(key=lambda row: row["captured_at"], reverse=True)
    return {"snapshots": rows, "limit": _ARCHIVE_LIMIT}


@app.get("/api/snapshots/{snapshot_id}")
def get_snapshot(snapshot_id: str) -> dict[str, Any]:
    with _state_lock:
        record = _snapshots.get(snapshot_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Snapshot is not in this server process.")
    return _snapshot_public(record, include_rows=True)


@app.get("/api/snapshots/{snapshot_id}/graph")
def snapshot_graph(snapshot_id: str) -> dict[str, Any]:
    """Dependency graph for one frozen snapshot. Does not build a block or score transactions."""
    with _state_lock:
        record = _snapshots.get(snapshot_id)
        frame = None if record is None else _dependency_frame(record)
    if record is None or frame is None:
        raise HTTPException(status_code=404, detail="Snapshot is not in this server process.")
    graph, _graph_seconds, _reused = _graph_for_snapshot(record)
    graph = annotate_graph(
        graph,
        frame,
        record["capacity"],
        captured_at=record["captured_at"],
    )
    graph["snapshot_id"] = snapshot_id
    graph["data_source"] = record.get("data_source") or "live_mempool"
    if record.get("synthetic_note"):
        graph["synthetic_note"] = record["synthetic_note"]
    return _graph_for_client(graph)


_GRAPH_DRAW_LIMIT = 250


def _graph_for_client(graph: dict[str, Any]) -> dict[str, Any]:
    """Return a drawing subset. Selection does not use this response."""
    public = dict(graph)
    public.pop("outpoints_by_txid", None)
    coverage = dict(public.get("data_coverage") or {})
    excluded = coverage.pop("transactions_excluded_from_reliable_selection", None)
    coverage.pop("input_status_by_txid", None)
    coverage.pop("field_meanings", None)
    coverage["transactions_excluded_from_reliable_selection_count"] = len(excluded or [])
    public["data_coverage"] = coverage
    nodes = list(public.get("nodes") or [])
    total = len(nodes)
    if total <= _GRAPH_DRAW_LIMIT:
        public["nodes_total"] = total
        public["nodes_omitted"] = 0
        public["display_note"] = "Every snapshot node is included in this response. Selection still uses the frozen snapshot, not this drawing."
        return public
    connected: set[str] = set()
    for edge in public.get("edges") or []:
        connected.add(str(edge.get("parent_txid")))
        connected.add(str(edge.get("child_txid")))
    nodes.sort(key=lambda node: (str(node.get("txid")) not in connected, str(node.get("txid"))))
    visible = nodes[:_GRAPH_DRAW_LIMIT]
    visible_ids = {str(node.get("txid")) for node in visible}
    public["nodes"] = visible
    public["edges"] = [
        edge for edge in (public.get("edges") or [])
        if str(edge.get("parent_txid")) in visible_ids and str(edge.get("child_txid")) in visible_ids
    ]
    public["conflicts"] = [
        group for group in (public.get("conflicts") or [])
        if any(str(txid) in visible_ids for txid in (group.get("txids") or []))
    ]
    public["nodes_total"] = total
    public["nodes_omitted"] = total - len(visible)
    public["display_note"] = (
        "This response draws a subset so the page stays responsive. "
        "Omitted nodes remain in the frozen snapshot and in selection. "
        "An edge that is not drawn is not the same as an edge that does not exist."
    )
    return public


def _separate_valid_fee(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep the raw fee for debugging and publish revenue only when the check passed.

    ``total_fee_satoshis`` remains the builder's numeric fee, including an invalid
    miner fill. ``valid_fee_satoshis`` is that number only for a passing or empty
    prototype check. Downstream revenue totals must use ``valid_fee_satoshis``.
    """
    validation = payload.get("validation") or {}
    raw = payload.get("total_fee_satoshis")
    payload["raw_fee_satoshis"] = raw
    passed = validation.get("status") in {"pass", "empty"} and payload.get("status") == "success"
    payload["valid_fee_satoshis"] = raw if passed else None
    payload["fee_is_valid_revenue"] = bool(passed and raw is not None)
    return payload


def _record_run(kind: str, record: dict[str, Any], payload: dict[str, Any], frame: pd.DataFrame, block_df: Optional[pd.DataFrame]) -> None:
    """Persist a run without changing the builder response."""
    if record.get("data_source") in {"controlled_benchmark", "sipa_mempool_dump"}:
        return
    try:
        store = ExperimentStore()
        if store.root is None:
            return
        validation = None
        if block_df is not None and "txid" in block_df.columns:
            graph = build_dependency_graph(frame)
            validation = validate_candidate(frame, [str(item) for item in block_df["txid"].tolist()], record["capacity"], graph)
        coverage = (payload.get("coverage") or {}) if isinstance(payload.get("coverage"), dict) else {}
        fee = payload.get("total_fee_satoshis")
        size = payload.get("total_size")
        summary = {
            "experiment_id": record["snapshot_id"],
            "source": "synthetic" if record.get("data_source") == "synthetic" else "frozen_snapshot",
            "snapshot_id": record["snapshot_id"],
            "captured_at": record["captured_at"],
            "snapshot_transactions": int(len(frame)) if isinstance(frame, pd.DataFrame) else None,
            "builder": kind,
            "builder_version": payload.get("builder_version"),
            "model_version": (payload.get("model") or {}).get("active_version") if isinstance(payload.get("model"), dict) else None,
            "model_role": (payload.get("model") or {}).get("model_role") if isinstance(payload.get("model"), dict) else None,
            "predictions_are_validated": False,
            "capacity_limit": record["capacity"]["limit"],
            "capacity_unit": record["capacity"]["unit"],
            "graph_version": payload.get("graph_version"),
            "status": payload.get("status"),
            "tx_count": payload.get("tx_count"),
            "total_fee_satoshis": fee,
            "total_fee_reliable": payload.get("total_fee_reliable"),
            "total_size": size,
            "fill_pct": payload.get("fill_pct"),
            "fee_per_capacity": fee_per_capacity(fee, size),
            "validation_status": None if validation is None else validation.get("status"),
            "ancestor_inclusion_rate": None if validation is None else validation.get("ancestor_inclusion_rate"),
            "dependency_order_valid": None if validation is None else validation.get("dependency_order_valid"),
            "conflict_free": None if validation is None else validation.get("conflict_free"),
            "duplicate_count": None if validation is None else validation.get("duplicate_count"),
            "duration_seconds": payload.get("duration_seconds"),
            "graph_seconds": (payload.get("runtime") or {}).get("graph_seconds") if isinstance(payload.get("runtime"), dict) else None,
            "selection_seconds": (payload.get("runtime") or {}).get("selection_seconds") if isinstance(payload.get("runtime"), dict) else None,
            "score_seconds": (payload.get("runtime") or {}).get("score_seconds") if isinstance(payload.get("runtime"), dict) else None,
            "peak_memory_bytes": (payload.get("runtime") or {}).get("peak_memory_bytes") if isinstance(payload.get("runtime"), dict) else None,
            "complete_inputs": coverage.get("transactions_with_complete_inputs"),
            "partial_inputs": coverage.get("transactions_with_partial_inputs"),
            "unavailable_inputs": coverage.get("transactions_with_unavailable_inputs"),
        }
        store.append(summary, {"txids": payload.get("txids") or [], "decisions": payload.get("decisions") or [], "validation": validation})
    except Exception:
        return


def _dependency_payload(kind: str, result: dict[str, Any], record: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    limit = int(record["capacity"]["limit"])
    unit = record["capacity"]["unit"]
    txids = list(result.get("txids") or [])
    if result.get("status") != "success":
        failed = _failed_payload(kind, record, str(result.get("error") or "Dependency-aware selection failed."))
        failed["decisions"] = result.get("decisions") or []
        failed["coverage"] = result.get("coverage")
        failed["builder_version"] = result.get("builder_version")
        failed["graph_version"] = result.get("graph_version")
        failed["validation"] = result.get("validation")
        failed["eligibility"] = result.get("eligibility")
        failed["policy"] = result.get("policy")
        failed["optimal"] = False
        failed["runtime"] = result.get("runtime")
        failed["model"] = result.get("model")
        failed["knapsack"] = result.get("knapsack")
        failed["duration_seconds"] = (result.get("runtime") or {}).get("total_seconds")
        _stamp_dataset(failed, record)
        return _attach_dataset_run(failed, record, frame, result.get("eligibility"))
    ordered = frame[frame["txid"].astype(str).isin(txids)].copy() if txids else frame.iloc[0:0].copy()
    if txids and "txid" in ordered.columns:
        ordered["_txid"] = ordered["txid"].astype(str)
        ordered = ordered.drop_duplicates("_txid").set_index("_txid").loc[txids].reset_index(drop=True)
    payload = _block_payload(kind, ordered, limit, size_col=str(record["capacity"]["column"]))
    payload.update({
        "status": "success",
        "error": None,
        "snapshot_id": record["snapshot_id"],
        "captured_at": record["captured_at"],
        "duration_seconds": (result.get("runtime") or {}).get("total_seconds"),
        "capacity_limit": limit,
        "capacity_unit": unit,
        "cached": False,
        "warnings": list(result.get("coverage", {}).get("limitation") and [result["coverage"]["limitation"]] or []),
        "txids": txids,
        "preview": _records(ordered, limit=500, preserve_order=True),
        "preview_truncated": len(txids) > 500,
        "decisions": result.get("decisions") or [],
        "validation": result.get("validation"),
        "coverage": result.get("coverage"),
        "builder_version": result.get("builder_version"),
        "graph_version": result.get("graph_version"),
        "policy": result.get("policy"),
        "optimal": False,
        "optimality": result.get("optimality"),
        "repair": result.get("repair"),
        "runtime": result.get("runtime"),
        "model": result.get("model"),
        "eligibility": result.get("eligibility"),
        "ai_role": result.get("ai_role"),
        "knapsack": result.get("knapsack"),
    })
    if not payload["total_fee_reliable"]:
        payload["warnings"].append("Total fees are omitted because fee values are missing or not uniform.")
    payload["total_fee_satoshis"] = result.get("total_fee_satoshis")
    payload["total_fee_reliable"] = bool(result.get("total_fee_reliable"))
    payload["total_size"] = result.get("total_size")
    if payload["total_size"] is not None and limit:
        payload["fill_pct"] = float(payload["total_size"]) / float(limit) * 100.0
    _separate_valid_fee(payload)
    _stamp_dataset(payload, record)
    return _attach_dataset_run(payload, record, frame, result.get("eligibility"))


def _dispatch_build(kind: str) -> dict[str, Any]:
    """Send each public builder name to the function that actually implements it."""
    if kind == "miner":
        return _build_selected("miner")
    if kind in {"dependency_fee", "dependency_ml"}:
        return _build_dependency(kind)
    if kind == "hybrid_repair":
        return _build_hybrid()
    if kind == "pathwidth_exact":
        return _build_pathwidth()
    raise HTTPException(status_code=404, detail="Unknown builder.")


def _build_hybrid() -> dict[str, Any]:
    """Existing AI package selection, then a bounded fee-increasing repair."""
    kind = "hybrid_repair"
    name = "Hybrid Repair"
    with _build_lock:
        record = _active_record()
        cached = _reusable_build(record, kind)
        if cached is not None:
            return cached
        frame = _dependency_frame(record)
        if frame.empty:
            return _failed_payload(name, record, "This snapshot has no transactions.")
        if _ranker is None:
            raise HTTPException(status_code=500, detail="Ranker model is not loaded.")
        graph, graph_seconds, graph_reused = _graph_for_snapshot(record)
        seed_payload = (record["builds"].get("dependency_ml") or {}).get("payload") or {}
        seed_txids = list(seed_payload.get("txids") or []) if seed_payload.get("status") == "success" else None
        try:
            with MODEL_INFERENCE_LOCK:
                scored = _score_pool_for_ai(frame, _ranker, _active_features, _calibrator, economic_mode=True)
            scores = {}
            if "txid" in scored.columns and HYBRID_SCORE_COL in scored.columns:
                scores = {
                    txid: value
                    for txid, value in zip(scored["txid"].astype(str).tolist(), scored[HYBRID_SCORE_COL].tolist())
                    if txid
                }
            result = select_hybrid_repair(
                frame,
                record["capacity"],
                scores,
                model=describe_models(),
                graph=graph,
                seed_txids=seed_txids,
                engine="cached",
                adaptive=len(frame) >= 20_000,
            )
        except HTTPException:
            raise
        except Exception as exc:
            failed = _failed_payload(name, record, str(exc))
            failed["optimal"] = False
            _attach_dataset_run(failed, record, frame)
            _record_run(kind, record, failed, frame, None)
            return failed
        runtime = dict(result.get("runtime") or {})
        runtime["graph_seconds"] = graph_seconds
        runtime["graph_reused"] = graph_reused
        request_seconds = float(runtime.get("total_seconds") or 0.0)
        runtime["total_seconds"] = request_seconds if graph_reused else request_seconds + graph_seconds
        runtime["timing_scope"] = (
            str(runtime.get("timing_scope") or "Hybrid selection.")
            + " API total_seconds adds graph construction when the graph was not reused."
        )
        result["runtime"] = runtime
        result["optimal"] = False
        payload = _dependency_payload(name, result, record, frame)
        payload["optimal"] = False
        block_df = frame.iloc[0:0].copy()
        txids = payload.get("txids") or []
        if txids and payload.get("status") == "success":
            work = frame.copy()
            work["_txid"] = work["txid"].astype(str)
            block_df = work.drop_duplicates("_txid").set_index("_txid").loc[list(txids)].reset_index(drop=True)
        with _state_lock:
            record["builds"][kind] = {"payload": copy.deepcopy(payload), "df": block_df}
            if record["snapshot_id"] == _active_snapshot_id:
                _blocks[kind] = {"df": block_df, "payload": payload, "limit": int(record["capacity"]["limit"])}
        _record_run(kind, record, payload, frame, block_df if payload.get("status") == "success" else None)
        return payload


def _build_dependency(kind: str) -> dict[str, Any]:
    names = {"dependency_fee": "Dependency fee-rate", "dependency_ml": "AI Block (Dependency-Aware)"}
    with _build_lock:
        record = _active_record()
        cached = _reusable_build(record, kind)
        if cached is not None:
            return cached
        frame = _dependency_frame(record)
        if frame.empty:
            return _failed_payload(names[kind], record, "This snapshot has no transactions.")
        graph, graph_seconds, graph_reused = _graph_for_snapshot(record)
        if kind == "dependency_ml":
            frame = _shared_candidate_frame(frame, graph)
            if frame.empty:
                return _failed_payload(names[kind], record, "No transaction in this snapshot has complete dependency information.")
        try:
            if kind == "dependency_fee":
                result = select_dependency_fee_rate(
                    frame, record["capacity"], graph=graph, trace_memory=False,
                )
            else:
                if _ranker is None:
                    raise HTTPException(status_code=500, detail="Ranker model is not loaded.")
                with MODEL_INFERENCE_LOCK:
                    result = build_dependency_aware_ai_block(
                        frame,
                        _ranker,
                        _active_features,
                        record["capacity"],
                        calibrator=_calibrator,
                        model=describe_models(),
                        graph=graph,
                        trace_memory=False,
                        fee_primary=True,
                    )
                if result.get("status") == "success":
                    from fee_local_search import select_fee_improving_local_search

                    improved = select_fee_improving_local_search(
                        frame,
                        record["capacity"],
                        graph=graph,
                        proposal="fee_rate",
                        max_accepted=8,
                        max_candidates_per_round=16,
                        max_evaluated=48,
                        runtime_budget_seconds=4.0,
                        pair_removal=True,
                    )
                    improved_fee = improved.get("total_fee_satoshis")
                    base_fee = result.get("total_fee_satoshis") or 0
                    if improved_fee is not None and float(improved_fee) > float(base_fee) + 1e-9:
                        result["txids"] = improved.get("txids") or result.get("txids")
                        result["validation"] = improved.get("validation")
                        result["total_fee_satoshis"] = improved_fee
                        result["total_fee_reliable"] = improved.get("total_fee_reliable")
                        result["total_size"] = improved.get("total_size")
                        result["optimal"] = False
                        search_runtime = dict(result.get("runtime") or {})
                        search_runtime["local_search_seconds"] = (improved.get("runtime") or {}).get("total_seconds")
                        result["runtime"] = search_runtime
        except HTTPException:
            raise
        except Exception as exc:
            failed = _failed_payload(names[kind], record, str(exc))
            _attach_dataset_run(failed, record, frame)
            _record_run(kind, record, failed, frame, None)
            return failed
        runtime = dict(result.get("runtime") or {})
        runtime["graph_seconds"] = graph_seconds
        runtime["graph_reused"] = graph_reused
        request_seconds = float(runtime.get("total_seconds") or 0.0)
        runtime["total_seconds"] = request_seconds if graph_reused else request_seconds + graph_seconds
        result["runtime"] = runtime
        payload = _dependency_payload(names[kind], result, record, frame)
        block_df = frame.iloc[0:0].copy()
        txids = payload.get("txids") or []
        if txids and payload.get("status") == "success":
            work = frame.copy()
            work["_txid"] = work["txid"].astype(str)
            block_df = work.drop_duplicates("_txid").set_index("_txid").loc[list(txids)].reset_index(drop=True)
        with _state_lock:
            record["builds"][kind] = {"payload": copy.deepcopy(payload), "df": block_df}
            if record["snapshot_id"] == _active_snapshot_id:
                _blocks[kind] = {"df": block_df, "payload": payload, "limit": int(record["capacity"]["limit"])}
        _record_run(kind, record, payload, frame, block_df if payload.get("status") == "success" else None)
        return payload


@app.get("/api/blocks/recompute")
def recompute_status() -> dict[str, Any]:
    return dict(_recompute_status)


@app.post("/api/blocks/recompute")
def recompute_dashboard() -> dict[str, Any]:
    """Run Miner, AI, and ancestor fee-rate on the active snapshot and publish only a complete result."""
    global _recompute_status
    if not _recompute_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A recomputation is already running.")
    try:
        record = _active_record()
        if record.get("data_source") != "historical_dataset":
            raise HTTPException(status_code=409, detail="Recompute is available for the historical dataset snapshot.")
        previous = copy.deepcopy(record["builds"])
        previous_blocks = {key: copy.deepcopy(value) for key, value in _blocks.items()}
        for name in (*result_cache.ACTIVE_BUILDERS, "hybrid_repair", "pathwidth_exact"):
            record["builds"].pop(name, None)
        _recompute_status = {"state": "running", "builder": None, "error": None, "saved_at": None}
        produced: dict[str, dict[str, Any]] = {}
        failed_builder = None

        def _restore_previous() -> None:
            with _state_lock:
                record["builds"] = previous
                for key in list(_blocks):
                    if key not in result_cache.ACTIVE_BUILDERS:
                        continue
                    if key in previous_blocks:
                        _blocks[key] = previous_blocks[key]
                    else:
                        _blocks.pop(key, None)

        def _note_failure(exc: BaseException) -> dict[str, Any]:
            global _recompute_status
            created = datetime.now(timezone.utc).isoformat()
            result_cache.publish_attempt({
                "failed": True,
                "error": str(exc),
                "builder": failed_builder,
                "created_at": created,
            })
            notice = dict(record.get("result_cache") or {})
            notice["failed_attempt"] = {"error": str(exc), "builder": failed_builder, "at": created}
            if notice.get("state") not in {"current", "stale"}:
                notice["state"] = "missing"
            record["result_cache"] = notice
            _recompute_status = {"state": "failed", "builder": failed_builder, "error": str(exc), "saved_at": None}
            return _snapshot_public(record, include_rows=True)

        try:
            for kind in result_cache.ACTIVE_BUILDERS:
                failed_builder = kind
                _recompute_status = {"state": "running", "builder": kind, "error": None, "saved_at": None}
                _dispatch_build(kind)
                stored = record["builds"].get(kind, {}).get("payload") or {}
                stored["result_origin"] = "computed"
                stored["result_stale"] = False
                if stored.get("status") == "failed":
                    raise RuntimeError(str(stored.get("error") or f"{kind} failed"))
                produced[kind] = stored
            database_path = cache_paths()[0]
            checked = result_cache.current_inputs(database_path, record["capacity"])
            comparison = result_cache.comparison_from_payloads(
                produced,
                checked,
                snapshot_id=str(record["snapshot_id"]),
                captured_at=str(record["captured_at"]),
                dataset_summary=record.get("dataset_summary") or {},
                provenance="recomputed",
            )
            result_cache.publish_latest(comparison)
        except HTTPException:
            _restore_previous()
            raise
        except Exception as exc:
            _restore_previous()
            return _note_failure(exc)
        result_cache.publish_attempt({"failed": False, "created_at": comparison["created_at"]})
        record["result_cache"] = {
            "state": "current",
            "saved_at": comparison["created_at"],
            "stale_reasons": [],
            "snapshot_id": record["snapshot_id"],
            "dataset_fingerprint": checked["dataset_fingerprint"],
            "provenance": "recomputed",
            "complete": True,
            "failed_attempt": None,
        }
        _recompute_status = {"state": "idle", "builder": None, "error": None, "saved_at": comparison["created_at"]}
        for kind in ("hybrid_repair", "pathwidth_exact"):
            try:
                _dispatch_build(kind)
                stored = record["builds"].get(kind, {}).get("payload")
                if isinstance(stored, dict):
                    stored["result_origin"] = "computed"
                    stored["result_stale"] = False
            except Exception as exc:
                failed = _failed_payload(kind, record, str(exc))
                failed["optimal"] = False
                failed["result_origin"] = "computed"
                with _state_lock:
                    record["builds"][kind] = {"payload": failed, "df": record["frame"].iloc[0:0].copy()}
        return _snapshot_public(record, include_rows=True)
    finally:
        _recompute_lock.release()


def _dashboard_store() -> ExperimentStore:
    return ExperimentStore(PROJECT_ROOT / "experiment_outputs" / "dashboard_comparisons")


def _record_dashboard_comparison(response: dict[str, Any]) -> Optional[str]:
    """Append one comparison. Older runs stay in the same file."""
    metrics = response.get("primary_comparison") or {}
    search = (response.get("improved_ai") or {}).get("local_search") or {}
    strict = response.get("strict_fee_rate") or {}
    knapsack = response.get("dependency_aware_knapsack") or {}
    improved = response.get("improved_ai") or {}
    pairwise = response.get("pairwise") or {}
    knapsack_vs = pairwise.get("knapsack_versus_strict") or {}
    summary = {
        "experiment_id": "strict_vs_knapsack_vs_improved_ai",
        "snapshot_id": response.get("snapshot_id"),
        "captured_at": response.get("captured_at"),
        "strict_builder_version": strict.get("builder_version"),
        "knapsack_builder_version": knapsack.get("builder_version"),
        "ai_builder_version": improved.get("builder_version"),
        "xgboost_status": response.get("xgboost_status"),
        "model_version": search.get("model_version"),
        "strict_validated_fee_satoshis": metrics.get("strict_validated_fee_satoshis"),
        "knapsack_validated_fee_satoshis": knapsack.get("valid_fee_satoshis") if knapsack.get("fee_is_valid_revenue") else None,
        "ai_validated_fee_satoshis": metrics.get("ai_validated_fee_satoshis"),
        "fee_difference_satoshis": metrics.get("fee_difference_satoshis"),
        "fee_difference_percent": metrics.get("fee_difference_percent"),
        "knapsack_versus_strict_satoshis": knapsack_vs.get("fee_difference_satoshis"),
        "strict_transaction_count": metrics.get("strict_transaction_count"),
        "knapsack_transaction_count": knapsack.get("tx_count"),
        "ai_transaction_count": metrics.get("ai_transaction_count"),
        "strict_virtual_size": metrics.get("strict_virtual_size"),
        "ai_virtual_size": metrics.get("ai_virtual_size"),
        "strict_validation": (strict.get("validation") or {}).get("status"),
        "knapsack_validation": (knapsack.get("validation") or {}).get("status"),
        "ai_validation": (improved.get("validation") or {}).get("status"),
        "strict_seconds": metrics.get("runtime", {}).get("strict_total_seconds") if isinstance(metrics.get("runtime"), dict) else None,
        "knapsack_seconds": knapsack.get("duration_seconds"),
        "ai_seconds": metrics.get("runtime", {}).get("ai_total_seconds") if isinstance(metrics.get("runtime"), dict) else None,
        "candidates_evaluated": search.get("evaluated"),
        "candidates_generated": search.get("generated"),
        "accepted_moves": search.get("accepted"),
        "search_outcome": metrics.get("search_outcome"),
        "same_block": (metrics.get("overlap") or {}).get("same_block"),
        "knapsack_exact": (knapsack.get("knapsack") or {}).get("exact"),
    }
    return _dashboard_store().append(summary)


def _dashboard_history() -> list[dict[str, Any]]:
    rows = _dashboard_store().runs()
    return list(reversed(rows[-20:]))


def _fee_move_ranker() -> tuple[Any, str, str]:
    """Load the fee-delta ranker. The delay model is never used as this ranker."""
    path = PROJECT_ROOT / "experiments" / "ml_local_search" / "artifacts" / "xgb_fee_delta.joblib"
    if not path.is_file():
        return None, "model_unavailable", "No fee-delta XGBoost artifact is saved. The confirmation-delay ranker is not used."
    try:
        from experiments.ml_local_search.xgb_rank import load_ranker

        ranker = load_ranker(path)
    except Exception as exc:
        return None, "deterministic_fallback", f"{type(exc).__name__}: {exc}"
    bundle = getattr(ranker, "bundle", {}) or {}
    name = str(bundle.get("model_name") or "xgb_fee_delta")
    return ranker, "loaded", name


@app.get("/api/blocks/comparisons")
def list_dashboard_comparisons() -> dict[str, Any]:
    return {"runs": _dashboard_history(), "note": "Each row is one snapshot. Fees from different snapshots are not a controlled comparison."}


@app.post("/api/blocks/compare")
def compare_blocks(req: BuildRequest) -> dict[str, Any]:
    """Strict fee-rate, Dependency-Aware Knapsack, and Improved AI on one snapshot.

    Ancestor fee-rate stays an internal incumbent for Improved AI. Search starts
    from the higher validated baseline. A move is kept only when the prototype
    validator passes and the validated fee is strictly higher. Knapsack is a
    separate non-ML package selection and does not reuse AI or Strict results.
    """
    _ = req
    try:
        return _compare_blocks_locked()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _compare_blocks_locked() -> dict[str, Any]:
    from fee_local_search import select_fee_improving_local_search

    with _build_lock:
        record = _active_record()
        full = _dependency_frame(record)
        if full.empty:
            raise HTTPException(status_code=422, detail="This snapshot has no transactions.")
        graph, graph_seconds, _reused = _graph_for_snapshot(record)
        prep_started = time.perf_counter()
        shared = _shared_candidate_frame(full, graph)
        prep_seconds = time.perf_counter() - prep_started
        coverage = dependency_data_coverage(full, graph)
        status = coverage.get("input_status_by_txid") or {}
        excluded: dict[str, int] = {}
        for kind in status.values():
            if kind != "complete":
                excluded[str(kind)] = excluded.get(str(kind), 0) + 1
        if shared.empty:
            raise HTTPException(status_code=422, detail="No transaction has complete dependency information.")
        capacity = record["capacity"]
        started = time.perf_counter()
        strict = select_individual_fee_rate_closed(shared, capacity, graph=graph)
        strict_seconds = time.perf_counter() - started
        knapsack_started = time.perf_counter()
        knapsack = select_dependency_aware_knapsack(shared, capacity, graph=graph)
        knapsack_seconds = time.perf_counter() - knapsack_started
        ancestor_started = time.perf_counter()
        ancestor = select_dependency_fee_rate(shared, capacity, graph=graph, trace_memory=False)
        ancestor_seconds = time.perf_counter() - ancestor_started
        incumbent = best_validated_fee([ancestor, strict])
        ranker, ranker_state, ranker_detail = _fee_move_ranker()
        search_budget = dict(
            proposal="fee_rate",
            max_accepted=8,
            max_candidates_per_round=24,
            max_evaluated=48,
            runtime_budget_seconds=4.0,
            pair_removal=True,
            baseline_result=ancestor,
            incumbent=incumbent,
            beam_width=8,
        )
        search_started = time.perf_counter()
        searched = select_fee_improving_local_search(shared, capacity, graph=graph, move_ranker=None, **search_budget)
        guided = None
        if ranker is not None:
            guided = select_fee_improving_local_search(
                shared, capacity, graph=graph, move_ranker=ranker, order_full_batch=True, **search_budget,
            )
        search_seconds = time.perf_counter() - search_started
        guided_applied = bool(guided and (guided.get("search") or {}).get("ml_guidance_applied"))
        guided_error = None if guided is None else (guided.get("search") or {}).get("guidance_error")
        plain_reason = (searched.get("search") or {}).get("zero_candidate_reason")
        model_loaded = ranker is not None and ranker_state == "loaded"
        inference_executed = bool(guided is not None and ((guided.get("search") or {}).get("guidance_seconds") is not None or guided_applied or guided_error))
        if ranker is None:
            xgb_status = ranker_state
            xgb_reason = ranker_detail
            fallback_reason = ranker_detail
        elif guided_error and any(token in str(guided_error) for token in ("KeyError", "feature", "Feature")):
            xgb_status = "feature_incompatibility"
            xgb_reason = str(guided_error)
            fallback_reason = str(guided_error)
        elif guided_error and any(token in str(guided_error) for token in ("TypeError", "ValueError", "AttributeError", "predict", "Inference")):
            xgb_status = "inference_failure"
            xgb_reason = str(guided_error)
            fallback_reason = str(guided_error)
        elif guided_applied:
            xgb_status = "xgboost_guided"
            xgb_reason = (
                "A fee-delta XGBoost model ordered feasible package moves. "
                "A move is accepted only when the prototype validator passes and the validated fee is strictly higher. "
                f"Model: {ranker_detail}."
            )
            fallback_reason = None
        else:
            xgb_status = "deterministic_fallback"
            xgb_reason = plain_reason or "The fee-delta model was loaded, but no proposal batch was scored."
            fallback_reason = xgb_reason
        ml_status = {
            "model_loaded": model_loaded,
            "model_unavailable": ranker is None and ranker_state == "model_unavailable",
            "inference_executed": inference_executed,
            "ranking_applied": guided_applied,
            "status": xgb_status,
            "fallback_reason": fallback_reason,
            "model_version": ranker_detail if model_loaded or xgb_status == "xgboost_guided" else None,
            "guidance_error": guided_error,
            "note": (
                "XGBoost only reorders already-generated feasible proposals. "
                "It is not credited unless ranking_applied is true and a search move was accepted under that ordering."
            ),
        }
        improved_source = best_validated_fee([incumbent, searched] + ([guided] if guided is not None else []))
        improved = dict(improved_source)
        improved["optimal"] = False
        improved["xgboost_status"] = xgb_status
        improved["xgboost_reason"] = xgb_reason
        improved.setdefault("runtime", {})
        improved["runtime"] = dict(improved.get("runtime") or {})
        improved["runtime"]["graph_seconds"] = graph_seconds
        improved["runtime"]["selection_seconds"] = ancestor_seconds
        improved["runtime"]["local_search_seconds"] = search_seconds
        improved["runtime"]["total_seconds"] = ancestor_seconds + search_seconds
        rival_count = max(len(strict.get("txids") or []), len(knapsack.get("txids") or []))
        rival_fees = []
        for rival in (strict, knapsack):
            rival_validation = rival.get("validation") or {}
            if (
                rival.get("status") == "success"
                and rival_validation.get("status") in {"pass", "empty"}
                and rival.get("total_fee_reliable")
                and rival.get("total_fee_satoshis") is not None
            ):
                rival_fees.append(float(rival["total_fee_satoshis"]))
        improved = raise_selected_count(
            improved,
            shared,
            capacity,
            graph=graph,
            minimum_count=rival_count + 1,
            fee_floor=max(rival_fees) if rival_fees else None,
        )

        def publish(name: str, result: dict[str, Any], seconds: float) -> dict[str, Any]:
            result = dict(result)
            runtime = dict(result.get("runtime") or {})
            runtime["graph_seconds"] = graph_seconds
            runtime["selection_seconds"] = seconds
            runtime["total_seconds"] = seconds + graph_seconds
            result["runtime"] = runtime
            result["xgboost_status"] = "not_used" if name != "Improved Dependency-Aware AI" else xgb_status
            payload = _dependency_payload(name, result, record, shared)
            payload["duration_seconds"] = runtime["total_seconds"]
            payload["xgboost_status"] = result["xgboost_status"]
            payload["xgboost_reason"] = xgb_reason if name == "Improved Dependency-Aware AI" else None
            payload["consensus_validation"] = False
            payload["bitcoin_consensus_validation"] = "NOT_PERFORMED"
            payload["candidate_kind"] = "simulated_block_candidate"
            if result.get("knapsack") is not None:
                payload["knapsack"] = result.get("knapsack")
            validation = payload.get("validation") or {}
            payload["validation_errors"] = _validation_errors(validation)
            payload["prototype_validation"] = {
                "status": validation.get("status"),
                "label": "PASS" if validation.get("status") in {"pass", "empty"} else str(validation.get("status") or "Unavailable").upper(),
                "checks": validation.get("prototype_checks") or [
                    "transaction uniqueness",
                    "membership in the frozen snapshot",
                    "known in-snapshot parent inclusion and order",
                    "known outpoint conflict checks",
                    "capacity against the project vB limit",
                    "fee and virtual-size accounting reliability",
                ],
            }
            return payload

        strict_payload = publish("Strict fee-rate", strict, strict_seconds)
        knapsack_payload = publish("Dependency-Aware Knapsack", knapsack, knapsack_seconds)
        ancestor_payload = publish("Ancestor fee-rate", ancestor, ancestor_seconds)
        improved_payload = publish("Improved Dependency-Aware AI", improved, ancestor_seconds + search_seconds)
        row_index: dict[str, dict[str, Any]] = {}
        keep = [column for column in ("txid", "fee", "size", "vsize_vb", "vsize_reliable", "input_refs") if column in shared.columns]
        if keep:
            for row in shared.loc[:, keep].to_dict(orient="records"):
                row_index[str(row.get("txid"))] = row
        node_index = {node["txid"]: node for node in graph.get("nodes") or [] if node.get("txid")}
        card_args = dict(
            rows=row_index,
            nodes=node_index,
            snapshot_count=int(len(full)),
            eligible_count=int(len(shared)),
            excluded_by_reason=excluded,
            coverage_by_txid=status if isinstance(status, dict) else {},
            capacity=capacity,
            conflict_groups=(graph.get("coverage") or {}).get("conflict_groups"),
            snapshot_id=record.get("snapshot_id"),
            captured_at=record.get("captured_at"),
            data_source=record.get("data_source"),
        )
        try:
            strict_payload["card_metrics"] = block_card_metrics(
                txids=list(strict_payload.get("txids") or []),
                validation=strict_payload.get("validation"),
                validated_fee_satoshis=strict_payload.get("valid_fee_satoshis") if strict_payload.get("fee_is_valid_revenue") else None,
                total_size=strict_payload.get("total_size"),
                duration_seconds=strict_payload.get("duration_seconds"),
                **card_args,
            )
            knapsack_payload["card_metrics"] = block_card_metrics(
                txids=list(knapsack_payload.get("txids") or []),
                validation=knapsack_payload.get("validation"),
                validated_fee_satoshis=knapsack_payload.get("valid_fee_satoshis") if knapsack_payload.get("fee_is_valid_revenue") else None,
                total_size=knapsack_payload.get("total_size"),
                duration_seconds=knapsack_payload.get("duration_seconds"),
                **card_args,
            )
            improved_payload["card_metrics"] = block_card_metrics(
                txids=list(improved_payload.get("txids") or []),
                validation=improved_payload.get("validation"),
                validated_fee_satoshis=improved_payload.get("valid_fee_satoshis") if improved_payload.get("fee_is_valid_revenue") else None,
                total_size=improved_payload.get("total_size"),
                duration_seconds=improved_payload.get("duration_seconds"),
                **card_args,
            )
            knapsack_payload["card_metrics"]["versus_strict"] = versus_strict_metrics(
                strict_payload, knapsack_payload, fee_by_txid=row_index, only_candidate_key="only_knapsack",
            )
            improved_payload["card_metrics"]["versus_strict"] = versus_strict_metrics(
                strict_payload, improved_payload, fee_by_txid=row_index,
            )
            improved_payload["card_metrics"]["versus_knapsack"] = versus_baseline_metrics(
                knapsack_payload, improved_payload, fee_by_txid=row_index, only_candidate_key="only_ai",
            )
        except Exception:
            strict_payload["card_metrics"] = None
            knapsack_payload["card_metrics"] = None
            improved_payload["card_metrics"] = None
        search_meta = (improved_source.get("search") or searched.get("search") or {})
        guided_meta = (guided or {}).get("search") or {}
        ancestor_fee = ancestor.get("total_fee_satoshis")
        strict_fee = strict.get("total_fee_satoshis")
        plain_fee = searched.get("total_fee_satoshis")
        guided_fee = None if guided is None else guided.get("total_fee_satoshis")
        improved_fee = improved_payload.get("valid_fee_satoshis")
        baseline_fee = incumbent.get("total_fee_satoshis")
        same_block = False
        if guided is not None and plain_fee is not None and guided_fee is not None:
            same_block = set(searched.get("txids") or []) == set(guided.get("txids") or [])
        improved_payload["local_search"] = {
            "evaluated": search_meta.get("candidates_evaluated"),
            "unique_candidates": search_meta.get("unique_candidates_evaluated"),
            "accepted": search_meta.get("accepted_improvements"),
            "generated": search_meta.get("candidates_generated"),
            "invalid": search_meta.get("invalid_moves"),
            "stop_reason": search_meta.get("stop_reason"),
            "zero_candidate_reason": search_meta.get("zero_candidate_reason"),
            "skipped_fee_not_higher": search_meta.get("skipped_fee_not_higher"),
            "skipped_capacity": search_meta.get("skipped_capacity"),
            "skipped_dependency": search_meta.get("skipped_dependency"),
            "skipped_conflict": search_meta.get("skipped_conflict"),
            "duplicates_skipped": search_meta.get("duplicates_skipped"),
            "heads_considered": search_meta.get("heads_considered"),
            "heads_attempted": search_meta.get("heads_attempted"),
            "proposals_attempted": search_meta.get("proposals_attempted"),
            "proposals_rejected_before_evaluation": search_meta.get("proposals_rejected_before_evaluation"),
            "unique_evaluated": search_meta.get("unique_candidates_evaluated"),
            "feasible": search_meta.get("feasible_moves"),
            "rejected_not_strictly_better": search_meta.get("rejected_not_strictly_better"),
            "guidance_seconds": search_meta.get("guidance_seconds") if guided_applied else (guided_meta.get("guidance_seconds") if guided is not None else search_meta.get("guidance_seconds")),
            "generation_seconds": search_meta.get("generation_seconds"),
            "search_seconds": search_meta.get("search_seconds"),
            "ml_status": ml_status,
            "deterministic_search": {
                "validated_fee_satoshis": plain_fee,
                "evaluated": (searched.get("search") or {}).get("candidates_evaluated"),
                "generated": (searched.get("search") or {}).get("candidates_generated"),
                "accepted": (searched.get("search") or {}).get("accepted_improvements"),
                "search_seconds": (searched.get("search") or {}).get("search_seconds"),
                "stop_reason": (searched.get("search") or {}).get("stop_reason"),
            },
            "xgboost_search": None if guided is None else {
                "validated_fee_satoshis": guided_fee,
                "evaluated": guided_meta.get("candidates_evaluated"),
                "generated": guided_meta.get("candidates_generated"),
                "accepted": guided_meta.get("accepted_improvements"),
                "search_seconds": guided_meta.get("search_seconds"),
                "guidance_seconds": guided_meta.get("guidance_seconds"),
                "ranking_applied": guided_applied,
                "stop_reason": guided_meta.get("stop_reason"),
            },
            "initial_incumbent_fee_satoshis": (
                (search_meta.get("fee_trajectory") or [{}])[0].get("fee_satoshis")
                if search_meta.get("fee_trajectory") else baseline_fee
            ),
            "final_search_fee_satoshis": search_meta.get("best_fee_satoshis"),
            "accepted_move_fee_improvement_satoshis": (
                0.0 if not search_meta.get("accepted_improvements") else (
                    None if search_meta.get("best_fee_satoshis") is None or not search_meta.get("fee_trajectory")
                    else float(search_meta["best_fee_satoshis"]) - float(search_meta["fee_trajectory"][0]["fee_satoshis"])
                )
            ),
            "fee_trajectory": [
                {"event": point.get("event"), "fee_satoshis": point.get("fee_satoshis")}
                for point in (search_meta.get("fee_trajectory") or [])
                if isinstance(point, dict)
            ],
            "search_budget": {
                "max_accepted": search_budget["max_accepted"],
                "max_candidates_per_round": search_budget["max_candidates_per_round"],
                "max_evaluated": search_budget["max_evaluated"],
                "runtime_budget_seconds": search_budget["runtime_budget_seconds"],
                "beam_width": search_budget["beam_width"],
                "exhausted": search_meta.get("stop_reason") in {
                    "time_limit", "candidate_budget", "candidate_budget_exhausted", "accepted_limit",
                },
            },
            "guidance_error": guided_error or search_meta.get("guidance_error"),
            "ancestor_validated_fee_satoshis": ancestor_fee,
            "strict_validated_fee_satoshis": strict_fee,
            "non_ml_validated_fee_satoshis": plain_fee,
            "non_ml_accepted": (searched.get("search") or {}).get("accepted_improvements"),
            "xgboost_validated_fee_satoshis": guided_fee,
            "xgboost_evaluated": guided_meta.get("candidates_evaluated"),
            "xgboost_accepted": guided_meta.get("accepted_improvements"),
            "xgboost_changed_selection": None if guided is None else not same_block,
            "improved_validated_fee_satoshis": improved_fee,
            "fee_above_ancestor_satoshis": None if ancestor_fee is None or improved_fee is None else float(improved_fee) - float(ancestor_fee),
            "fee_above_best_baseline_satoshis": None if baseline_fee is None or improved_fee is None else float(improved_fee) - float(baseline_fee),
            "model_version": ml_status.get("model_version"),
            "counter_definitions": {
                "proposals_attempted": "Every head package or assemble check, including those rejected for capacity, dependency, conflict, or a fee that is not strictly higher.",
                "proposals_rejected_before_evaluation": "Attempted proposals that never reached the prototype validator.",
                "generated": "Proposals that passed the accounting-fee prefilter. This can be 0 while proposals_attempted is positive.",
                "evaluated": "Prefiltered proposals sent to the prototype validator.",
                "unique_evaluated": "Distinct transaction sets among evaluated proposals.",
                "invalid": "Evaluated proposals that failed prototype validation.",
                "accepted": "Validated proposals with a strictly higher fee that replaced the incumbent.",
            },
            "xgboost_used_for_selection": bool(guided_applied and improved_source is guided),
            "incumbent_builder": searched.get("incumbent_builder") or incumbent.get("builder"),
            "incumbent_builder_version": searched.get("incumbent_builder_version") or incumbent.get("builder_version"),
            "published_builder": improved_source.get("builder"),
            "published_builder_version": improved_source.get("builder_version"),
            "started_from_supplied_incumbent": searched.get("started_from_supplied_incumbent"),
            "search_changed_block": bool((improved_source.get("search") or {}).get("accepted_improvements")),
            "skip_reason_total": search_meta.get("skip_reason_total"),
            "ancestor_fee_satoshis": search_meta.get("ancestor_fee_satoshis") if search_meta.get("ancestor_fee_satoshis") is not None else ancestor_fee,
            "fee_source": (
                "xgboost_ordered_local_search"
                if guided_applied and guided is not None and improved_source is guided and (guided.get("search") or {}).get("accepted_improvements")
                else "deterministic_local_search"
                if (searched.get("search") or {}).get("accepted_improvements") and improved_source is searched
                else improved_source.get("builder")
            ),
            "fee_source_note": (
                "XGBoost ordered proposals and a validated improving move was accepted."
                if guided_applied and guided is not None and improved_source is guided and (guided.get("search") or {}).get("accepted_improvements")
                else "Deterministic local search accepted a strictly higher validated fee."
                if (searched.get("search") or {}).get("accepted_improvements") and improved_source is searched
                else "Local search accepted no moves. The displayed AI fee is the incumbent, not an ML or search improvement."
            ),
        }
        complete_count = int(coverage.get("transactions_with_complete_inputs") or 0)
        total_dep = int(coverage.get("total_transactions") or len(full))
        dependency_coverage = {
            "snapshot_transactions": int(len(full)),
            "eligible_transactions": int(len(shared)),
            "transactions_with_complete_parent_information": complete_count,
            "transactions_with_unresolved_or_partial_parents": int(coverage.get("transactions_with_partial_inputs") or 0),
            "transactions_with_unavailable_inputs": int(coverage.get("transactions_with_unavailable_inputs") or 0),
            "transactions_excluded_incomplete_dependency_information": int(len(full) - len(shared)),
            "known_dependency_edges": int(coverage.get("known_parent_child_edges") or 0),
            "unresolved_parent_references": int(coverage.get("unresolved_references") or 0),
            "dependency_closure_coverage_percent": None if total_dep <= 0 else 100.0 * complete_count / total_dep,
            "limitation": coverage.get("limitation"),
            "missing_parent_policy": "A missing parent stays unresolved. It is not treated as a transaction with no parents.",
        }
        response = {
            "snapshot_id": record["snapshot_id"],
            "captured_at": record["captured_at"],
            "data_source": record.get("data_source"),
            "capacity_limit": int(capacity["limit"]),
            "capacity_unit": capacity.get("unit"),
            "consensus_validation": False,
            "bitcoin_consensus_validation": "NOT_PERFORMED",
            "candidate_kind": "simulated_block_candidate",
            "ml_status": ml_status,
            "xgboost_status": xgb_status,
            "xgboost_reason": xgb_reason,
            "xgboost_model": ml_status.get("model_version") if guided_applied else None,
            "dependency_coverage": dependency_coverage,
            "graph_seconds": graph_seconds,
            "candidate_preparation_seconds": prep_seconds,
            "candidate_set": {
                "original_transactions": int(len(full)),
                "eligible_transactions": int(len(shared)),
                "excluded_by_reason": excluded,
                "limitation": coverage.get("limitation"),
                "note": (
                "Every eligible transaction already fits, so Strict Fee-Rate and Improved AI "
                "select the same set. The excluded transactions do not have "
                "complete parent information and are not treated as independent."
                if (ancestor.get("eligibility") or {}).get("termination_reason") == "all_eligible_transactions_selected"
                else "A missing parent stays unresolved. It is not treated as a transaction with no parents."
            ),
            "termination_reason": (ancestor.get("eligibility") or {}).get("termination_reason"),
            "remaining_unselected_eligible": (ancestor.get("eligibility") or {}).get("remaining_unselected_eligible"),
            },
            "strict_fee_rate": strict_payload,
            "dependency_aware_knapsack": knapsack_payload,
            "ancestor_fee_rate": ancestor_payload,
            "improved_ai": improved_payload,
            "pairwise": {
                "knapsack_versus_strict": (knapsack_payload.get("card_metrics") or {}).get("versus_strict"),
                "improved_ai_versus_strict": (improved_payload.get("card_metrics") or {}).get("versus_strict"),
                "improved_ai_versus_knapsack": (improved_payload.get("card_metrics") or {}).get("versus_knapsack"),
            },
            "transaction_set_differences": three_way_transaction_sets(
                strict_payload, knapsack_payload, improved_payload, fee_by_txid=row_index,
            ),
            "primary_comparison": build_primary_comparison(
                strict=strict_payload,
                improved=improved_payload,
                eligible=int(len(shared)),
                capacity_limit=float(capacity["limit"]),
                search=improved_payload.get("local_search"),
                graph_seconds=graph_seconds,
                conflict_groups=(graph.get("coverage") or {}).get("conflict_groups"),
            ),
        }
        response["history_run"] = _record_dashboard_comparison(response)
        response["history"] = _dashboard_history()
        return response


def _validation_errors(validation: dict[str, Any]) -> list[str]:
    if not isinstance(validation, dict) or validation.get("status") in {"pass", "empty", None}:
        return []
    errors: list[str] = []
    if validation.get("order_violations"):
        errors.append("A required parent is missing or ordered after its child.")
    if validation.get("conflicts"):
        errors.append("Two selected transactions spend the same output.")
    if validation.get("within_capacity") is False:
        errors.append("The selection exceeds the capacity limit.")
    if validation.get("undetermined_dependency_txids"):
        errors.append("At least one selected transaction has unavailable dependency information.")
    if not errors:
        errors.append("The prototype validator did not pass.")
    return errors


@app.post("/api/blocks/miner")
def build_miner(req: BuildRequest) -> dict[str, Any]:
    _ = req
    return _build_selected("miner")


@app.post("/api/blocks/ai")
def build_ai(req: BuildRequest) -> dict[str, Any]:
    """Primary research builder: existing ML score plus dependency-aware selection."""
    _ = req
    return _build_dependency("dependency_ml")


@app.post("/api/blocks/legacy-ai")
def build_legacy_ai(req: BuildRequest) -> dict[str, Any]:
    """Original ML fill. It does not read the dependency graph."""
    _ = req
    return _build_selected("ai")


@app.post("/api/blocks/optimize")
def build_optimized(req: BuildRequest) -> dict[str, Any]:
    _ = req
    return _build_selected("optimize")


@app.post("/api/blocks/dependency-fee")
def build_dependency_fee(req: BuildRequest) -> dict[str, Any]:
    _ = req
    return _build_dependency("dependency_fee")


@app.post("/api/blocks/dependency-ml")
def build_dependency_ml(req: BuildRequest) -> dict[str, Any]:
    _ = req
    return _build_dependency("dependency_ml")


@app.post("/api/blocks/hybrid-repair")
def build_hybrid_repair(req: BuildRequest) -> dict[str, Any]:
    """AI package seed plus bounded local repair. Not an exact solver."""
    _ = req
    return _build_hybrid()


@app.post("/api/blocks/pathwidth-exact")
def build_pathwidth_exact(req: BuildRequest) -> dict[str, Any]:
    """Separate MaxDCK builder. It does not replace the fee-rate or ML builders."""
    _ = req
    return _build_pathwidth()


@app.post("/api/blocks/ml-ranked-search")
def build_ml_ranked_search(req: BuildRequest) -> dict[str, Any]:
    """Opt-in XGBoost move order. The body is ignored. Miner, AI, and ancestor routes are unchanged."""
    _ = req
    from ml_ranked_block import ml_ranked_payload

    with _build_lock:
        record = _active_record()
        frame = _dependency_frame(record)
        summary = record.get("dataset_summary") or {}
        return ml_ranked_payload(
            frame,
            record["capacity"],
            snapshot_id=record["snapshot_id"],
            transaction_count=int(len(frame)),
            data_source=record.get("data_source"),
            scope=summary.get("scope"),
        )


@app.get("/api/research/xgb-move-ranking")
def xgb_move_ranking() -> dict[str, Any]:
    """Saved synthetic XGBoost study. This does not run a builder or read the active snapshot."""
    path = PROJECT_ROOT / "experiment_outputs" / "xgb_move_ranking" / "summary.json"
    if not path.is_file():
        return {"available": False, "reason": "The XGBoost move-ranking study has not been written."}
    return {"available": True, **json.loads(path.read_text(encoding="utf-8"))}


def _build_pathwidth() -> dict[str, Any]:
    kind = "pathwidth_exact"
    name = "Pathwidth Exact Optimizer"
    with _build_lock:
        record = _active_record()
        cached = record["builds"].get(kind)
        if cached is not None:
            payload = copy.deepcopy(cached["payload"])
            payload["cached"] = True
            return payload
        frame = _dependency_frame(record)
        if frame.empty:
            failed = _failed_payload(name, record, "This snapshot has no transactions.")
            failed["optimal"] = False
            failed["exactness"] = "invalid"
            failed["txids"] = []
            failed["total_fee_satoshis"] = None
            return failed
        summary = record.get("dataset_summary") or {}
        if record.get("data_source") == "historical_dataset" and summary.get("scope") == "full_historical_dataset_pool":
            failed = _failed_payload(
                name,
                record,
                "The exact solver is not run on the full historical dataset pool. No fee was computed.",
            )
            failed["optimal"] = False
            failed["exactness"] = "unsupported"
            failed["status"] = "unsupported"
            failed["txids"] = []
            failed["tx_count"] = None
            failed["total_fee_satoshis"] = None
            failed["total_size"] = None
            failed["fill_pct"] = None
            failed["timing_scope"] = "No solver call. The full historical pool is outside the exact solver's supported inputs."
            with _state_lock:
                record["builds"][kind] = {"payload": copy.deepcopy(failed), "df": frame.iloc[0:0].copy()}
            return failed
        graph, graph_seconds, graph_reused = _graph_for_snapshot(record)
        try:
            result = select_pathwidth_exact(frame, record["capacity"], graph=graph)
        except Exception as exc:
            failed = _failed_payload(name, record, str(exc))
            failed["optimal"] = False
            failed["exactness"] = "failed"
            _record_run(kind, record, failed, frame, None)
            return failed
        runtime = dict(result.get("runtime") or {})
        runtime["graph_seconds"] = graph_seconds
        runtime["graph_reused"] = graph_reused
        result["runtime"] = runtime
        solver_status = str(result.get("status") or "failed")
        proven = solver_status == "success" and bool(result.get("optimal"))
        if solver_status == "malformed":
            public_status = "failed"
            exactness = "invalid"
        elif proven:
            public_status = "success"
            exactness = "exact"
        elif solver_status == "success":
            public_status = "incomplete"
            exactness = "incomplete"
        else:
            public_status = solver_status
            exactness = str(result.get("exactness") or solver_status)
        if proven:
            payload = _dependency_payload(name, result, record, frame)
            payload["optimal"] = True
            payload["exactness"] = "exact"
            payload["decomposition"] = result.get("decomposition")
            payload["consensus_validation"] = False
        else:
            payload = _failed_payload(
                name,
                record,
                str(result.get("reason") or result.get("error") or "Exact solver did not finish."),
            )
            payload["status"] = public_status
            payload["optimal"] = False
            payload["exactness"] = exactness
            payload["runtime"] = runtime
            payload["duration_seconds"] = runtime.get("total_seconds")
            payload["decomposition"] = result.get("decomposition")
            payload["policy"] = "pathwidth_max_dck"
            payload["consensus_validation"] = False
            payload["validation"] = result.get("validation")
            payload["eligibility"] = result.get("eligibility")
            payload["txids"] = []
            payload["tx_count"] = None
            payload["preview"] = []
            payload["total_fee_satoshis"] = None
            payload["total_fee_reliable"] = False
            payload["total_size"] = None
            payload["fill_pct"] = None
        payload["optimality"] = result.get("optimality")
        payload["timing_scope"] = (
            "Pathwidth dynamic program after the dependency graph is built. "
            "duration_seconds includes graph construction when the graph was not reused. "
            "An incomplete, unsupported, or malformed status is not an optimum."
        )
        decomposition = payload.get("decomposition") or result.get("decomposition") or {}
        payload["decomposition_width"] = None if not isinstance(decomposition, dict) else decomposition.get("width")
        block_df = frame.iloc[0:0].copy()
        txids = payload.get("txids") or []
        if txids and payload.get("status") == "success":
            work = frame.copy()
            work["_txid"] = work["txid"].astype(str)
            block_df = work.drop_duplicates("_txid").set_index("_txid").loc[list(txids)].reset_index(drop=True)
        with _state_lock:
            record["builds"][kind] = {"payload": copy.deepcopy(payload), "df": block_df}
            if record["snapshot_id"] == _active_snapshot_id:
                _blocks[kind] = {"df": block_df, "payload": payload, "limit": int(record["capacity"]["limit"])}
        _record_run(kind, record, payload, frame, block_df if payload.get("status") == "success" else None)
        return payload


@app.get("/api/snapshots/{snapshot_id}/builds/{kind}/validation")
def build_validation(snapshot_id: str, kind: str) -> dict[str, Any]:
    with _state_lock:
        record = _snapshots.get(snapshot_id)
        saved = None if record is None else record["builds"].get(kind)
        frame = None if record is None or saved is None else detach_frame(record["frame"])
        capacity = None if record is None else record["capacity"]
        block = None if saved is None else saved["df"].copy(deep=True)
    if record is None or frame is None or block is None or capacity is None:
        raise HTTPException(status_code=404, detail="That builder has not been run for this snapshot.")
    txids = [str(item) for item in block["txid"].tolist()] if "txid" in block.columns else []
    return validate_candidate(frame, txids, capacity, build_dependency_graph(frame))


@app.get("/api/experiments")
def list_experiments() -> dict[str, Any]:
    runs = ExperimentStore().runs()
    return {"runs": runs, "count": len(runs)}


@app.get("/api/experiments/export.json")
def export_experiments_json() -> dict[str, Any]:
    return json.loads(ExperimentStore().export_json())


@app.get("/api/experiments/export.csv")
def export_experiments_csv():
    from fastapi.responses import PlainTextResponse

    return PlainTextResponse(ExperimentStore().export_csv(), media_type="text/csv")


@app.get("/api/blocks")
def list_blocks() -> dict[str, Any]:
    return {key: value["payload"] for key, value in _blocks.items() if "payload" in value}


@app.get("/api/live/status", response_model=ConstructionStatusModel)
def live_status() -> dict[str, Any]:
    return _require_cycle().status()


@app.post("/api/live/start", response_model=ConstructionStatusModel)
def live_start(req: StartConstructionRequest) -> dict[str, Any]:
    return _require_cycle().start(interval_seconds=req.interval_seconds)


@app.post("/api/live/pause", response_model=ConstructionStatusModel)
def live_pause() -> dict[str, Any]:
    try:
        return _require_cycle().pause()
    except CycleControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/live/resume", response_model=ConstructionStatusModel)
def live_resume() -> dict[str, Any]:
    try:
        return _require_cycle().resume()
    except CycleControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/live/stop", response_model=ConstructionStatusModel)
def live_stop() -> dict[str, Any]:
    return _require_cycle().stop()


@app.post("/api/live/once")
def live_once() -> dict[str, Any]:
    """Run one comparison on a fresh snapshot without starting the scheduler."""
    try:
        return _require_cycle().run_once()
    except CycleControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/live/rerun/{snapshot_id}")
def live_rerun(snapshot_id: str) -> dict[str, Any]:
    """Rerun builders on a retained frozen snapshot. Does not read the live pool."""
    try:
        return _require_cycle().rerun(snapshot_id)
    except CycleControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/live/latest")
def live_latest() -> dict[str, Any]:
    return _require_cycle().latest_view()


@app.get("/api/live/history")
def live_history() -> dict[str, Any]:
    service = _require_cycle()
    return {"cycles": service.history(), "limit": service.status()["history_limit"]}


@app.get("/api/live/cycles/{cycle_id}")
def live_cycle(cycle_id: str) -> dict[str, Any]:
    payload = _require_cycle().get_cycle(cycle_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Cycle is not in the in-memory history.")
    return payload


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await ws.accept()
    hub = get_hub()
    last_gen = -1
    last_send = 0.0
    try:
        while True:
            try:
                gen = hub.generation()
                now = asyncio.get_event_loop().time()
                if gen != last_gen or (now - last_send) >= 0.8:
                    last_gen = gen
                    last_send = now
                    construction = None if _cycle_service is None else _cycle_service.status()
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "snapshot",
                                "pool": hub.pool_count(),
                                "ws_connected": hub.ws_connected,
                                "stats": _public_stats(hub),
                                "transactions": _live_preview(hub, limit=200),
                                "generation": gen,
                                "construction": construction,
                            },
                            default=str,
                        )
                    )
            except WebSocketDisconnect:
                raise
            except Exception:
                pass
            await asyncio.sleep(0.35)
    except WebSocketDisconnect:
        return


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="ui")


def main() -> None:
    import uvicorn

    uvicorn.run(
        "api_server:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
