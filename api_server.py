"""Fast live website: mempool ingest + React UI + block builders."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from block_builder import build_ai_block, build_miner_block, calculate_block_size
from config import (
    BLOCK_SIZE_LIMIT,
    DEFAULT_USER_BLOCK_SIZE_BYTES,
    HYBRID_EFFICIENCY_WEIGHT,
    HYBRID_FEE_WEIGHT,
    HYBRID_LATENCY_WEIGHT,
    HYBRID_RANK_WEIGHT,
    MODEL_FEATURES,
    PROJECT_ROOT,
)
from feature_engineering import generate_live_features
from live_hub import get_hub
from live_pipeline import load_inference_models
from metrics import summarize_block
from models import apply_live_inference_incremental
from optimizer import optimize_miner_with_ranker
from scoring import HybridScoreCalibrator, compute_hybrid_score

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


class FreezeRequest(BaseModel):
    pass


class BuildRequest(BaseModel):
    block_size_bytes: int = Field(default=DEFAULT_USER_BLOCK_SIZE_BYTES, ge=1, le=BLOCK_SIZE_LIMIT)


app = FastAPI(title="Blockchain AI Live", version="1.0.0")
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


def _records(df: pd.DataFrame, limit: int = 250) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    work = df.copy()
    if "found_at" in work.columns:
        work = work.sort_values("found_at", ascending=False)
    keep = [
        c
        for c in (
            "txid",
            "fee",
            "fee_rate",
            "size",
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


def _score_pool(df: pd.DataFrame) -> pd.DataFrame:
    global _scored
    if df.empty or _regressor is None or _ranker is None:
        return df
    featured = generate_live_features(df)
    if featured.empty:
        return df
    scored = apply_live_inference_incremental(
        featured,
        _regressor,
        _ranker,
        MODEL_FEATURES,
        inference_cache=_inference_cache,
    )
    try:
        scored = compute_hybrid_score(scored, calibrator=_calibrator)
    except Exception:
        pass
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


def _block_payload(name: str, block_df: pd.DataFrame, limit_used: int) -> dict[str, Any]:
    summary = summarize_block(
        block_df,
        block_name=name,
        score_col="rank_score" if "rank_score" in block_df.columns else "score",
    )
    total_size = float(calculate_block_size(block_df))
    return {
        "name": name,
        "tx_count": int(len(block_df)),
        "total_size": total_size,
        "fill_pct": (total_size / limit_used) * 100.0 if limit_used else 0.0,
        "miner_incentive": float(summary.get("miner_incentive") or 0.0),
        "avg_latency": float(summary.get("latency") or 0.0),
        "avg_fee_rate": float(summary.get("avg_fee_rate") or 0.0),
        "preview": _records(block_df, limit=60),
    }


@app.on_event("startup")
def _startup() -> None:
    global _regressor, _ranker, _calibrator
    hub = get_hub()
    hub.start()
    try:
        _regressor, _ranker = load_inference_models()
        _calibrator = HybridScoreCalibrator.load_or_none()
    except FileNotFoundError:
        _regressor = None
        _ranker = None
    threading.Thread(target=_scoring_loop, name="mempool-score", daemon=True).start()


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


@app.post("/api/freeze")
def freeze() -> dict[str, Any]:
    global _frozen, _frozen_at, _blocks
    hub = get_hub()
    snap = hub.state.snapshot()
    if snap.empty:
        raise HTTPException(status_code=400, detail="Mempool is still empty — wait a moment.")
    scored = _score_pool(snap)
    with _state_lock:
        _frozen = scored.copy(deep=True) if not scored.empty else snap.copy(deep=True)
        _frozen_at = datetime.now(timezone.utc).isoformat()
        _blocks = {}
    return {"ok": True, "count": int(len(_frozen)), "frozen_at": _frozen_at}


@app.post("/api/freeze/clear")
def clear_freeze() -> dict[str, Any]:
    global _frozen, _frozen_at, _blocks
    with _state_lock:
        _frozen = None
        _frozen_at = None
        _blocks = {}
    return {"ok": True}


@app.get("/api/frozen")
def frozen_status() -> dict[str, Any]:
    return {
        "count": 0 if _frozen is None else int(len(_frozen)),
        "frozen_at": _frozen_at,
    }


def _require_frozen() -> pd.DataFrame:
    if _frozen is None or _frozen.empty:
        raise HTTPException(status_code=400, detail="Freeze a snapshot first.")
    return _frozen


@app.post("/api/blocks/miner")
def build_miner(req: BuildRequest) -> dict[str, Any]:
    pool = _require_frozen()
    limit = int(req.block_size_bytes)
    block_df = build_miner_block(pool, block_size_limit=limit)
    payload = _block_payload("Miner", block_df, limit)
    with _state_lock:
        _blocks["miner"] = {"df": block_df, "payload": payload, "limit": limit}
        _blocks.pop("optimized", None)
    return payload


@app.post("/api/blocks/ai")
def build_ai(req: BuildRequest) -> dict[str, Any]:
    if _ranker is None:
        raise HTTPException(status_code=500, detail="Ranker model is not loaded.")
    pool = _require_frozen()
    limit = int(req.block_size_bytes)
    block_df = build_ai_block(
        pool,
        _ranker,
        MODEL_FEATURES,
        block_size_limit=limit,
        rank_weight=HYBRID_RANK_WEIGHT,
        fee_weight=HYBRID_FEE_WEIGHT,
        efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
        latency_weight=HYBRID_LATENCY_WEIGHT,
        calibrator=_calibrator,
    )
    payload = _block_payload("AI", block_df, limit)
    with _state_lock:
        _blocks["ai"] = {"df": block_df, "payload": payload, "limit": limit}
    return payload


@app.post("/api/blocks/optimize")
def build_optimized(req: BuildRequest) -> dict[str, Any]:
    if _ranker is None:
        raise HTTPException(status_code=500, detail="Ranker model is not loaded.")
    pool = _require_frozen()
    miner = _blocks.get("miner")
    if not miner:
        raise HTTPException(status_code=400, detail="Build the miner block first.")
    limit = int(miner.get("limit") or req.block_size_bytes)
    try:
        block_df = optimize_miner_with_ranker(
            miner_block=miner["df"],
            full_df=pool,
            ranker=_ranker,
            features=MODEL_FEATURES,
            block_size_limit=limit,
            removal_rate=0.1,
            rank_weight=HYBRID_RANK_WEIGHT,
            fee_weight=HYBRID_FEE_WEIGHT,
            efficiency_weight=HYBRID_EFFICIENCY_WEIGHT,
            latency_weight=HYBRID_LATENCY_WEIGHT,
            calibrator=_calibrator,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = _block_payload("Optimized", block_df, limit)
    with _state_lock:
        _blocks["optimized"] = {"df": block_df, "payload": payload, "limit": limit}
    return payload


@app.get("/api/blocks")
def list_blocks() -> dict[str, Any]:
    return {key: value["payload"] for key, value in _blocks.items() if "payload" in value}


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
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "snapshot",
                                "pool": hub.pool_count(),
                                "ws_connected": hub.ws_connected,
                                "stats": _public_stats(hub),
                                "transactions": _live_preview(hub, limit=200),
                                "generation": gen,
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
