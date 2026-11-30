"""Process-wide live mempool ingest: WebSocket stream + parallel REST bootstrap."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

from config import (
    LIVE_HUB_BOOTSTRAP_BATCH,
    LIVE_HUB_BOOTSTRAP_WORKERS,
    LIVE_HUB_TARGET_POOL,
    LIVE_INITIAL_POOL_TARGET,
    LIVE_MAX_ROLLING_TRANSACTIONS,
    MEMPOOL_WS_URLS,
    MIN_REALISTIC_POOL_SIZE,
)
from live_mempool import (
    RollingMempoolState,
    _fetch_transactions_parallel,
    _get_mempool_txid_list,
    fetch_blockchain_info_unconfirmed,
    fetch_mempool_stats,
    fetch_recent_transaction_rows,
    normalize_live_transactions,
    row_from_api_tx,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class LiveMempoolHub:
    """
    Shared rolling mempool filled from mempool.space.

    WebSocket (`track-mempool`) adds new txs as they appear.
    A bootstrap thread walks `/mempool/txids` in parallel so the local
    pool reaches hundreds of transactions in seconds instead of minutes.
    REST `/mempool/recent` is a fallback if the socket is down.
    """

    def __init__(self) -> None:
        self.state = RollingMempoolState(max_transactions=LIVE_MAX_ROLLING_TRANSACTIONS)
        self.network_stats: dict[str, Any] = {}
        self.ws_connected = False
        self.last_error: Optional[str] = None
        self.started = False
        self._lock = threading.Lock()
        self._generation = 0
        self._threads: list[threading.Thread] = []
        self._ws_index = 0
        self.last_ingest_at: Optional[datetime] = None

    def start(self) -> None:
        with self._lock:
            if self.started:
                return
            self.started = True
        workers = [
            ("mempool-bootstrap", self._bootstrap_loop),
            ("mempool-ws", self._websocket_loop),
            ("mempool-rest", self._rest_fallback_loop),
            ("mempool-stats", self._stats_loop),
        ]
        for name, target in workers:
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def snapshot_records(self, limit: int = 250) -> list[dict[str, Any]]:
        df = self.state.snapshot()
        if df.empty:
            return []
        work = df.copy()
        if "found_at" in work.columns:
            work = work.sort_values("found_at", ascending=False)
        preview = work.head(int(limit))
        return _records_for_json(preview)

    def pool_count(self) -> int:
        return self.state.transaction_count()

    def generation(self) -> int:
        return self._generation

    def ingest_items(self, items: list[dict]) -> int:
        now = _utc_now()
        rows = []
        for item in items:
            if not isinstance(item, dict):
                continue
            row = row_from_api_tx(item, now=now)
            if row:
                rows.append(row)
        if not rows:
            return 0
        added = self.state.upsert_batch(normalize_live_transactions(rows))
        if added:
            self._generation += 1
            self.last_ingest_at = _utc_now()
        return added

    def _bootstrap_loop(self) -> None:
        target = min(
            int(self.state.max_transactions),
            max(int(LIVE_HUB_TARGET_POOL), int(LIVE_INITIAL_POOL_TARGET), MIN_REALISTIC_POOL_SIZE),
        )
        batch = max(40, int(LIVE_HUB_BOOTSTRAP_BATCH))
        workers = max(4, int(LIVE_HUB_BOOTSTRAP_WORKERS))
        time.sleep(0.4)
        while True:
            try:
                count = self.state.transaction_count()
                if count >= target:
                    self.state.bootstrap_complete = True
                    repair_ids = self.state.txids_with_unsettled_inputs(15)
                    if repair_ids:
                        repaired = _fetch_transactions_parallel(repair_ids, max_workers=min(workers, 8))
                        now = _utc_now()
                        for row in repaired:
                            row.setdefault("found_at", now)
                        if repaired:
                            self.state.upsert_batch(normalize_live_transactions(repaired))
                            self.last_ingest_at = now
                    time.sleep(4.0)
                    continue
                known = self.state.txids_with_settled_inputs()
                try:
                    txids = _get_mempool_txid_list(self.state)
                except Exception as exc:
                    self.last_error = str(exc)
                    time.sleep(2.0)
                    continue
                pending: list[str] = []
                start = min(self.state.txid_cursor, len(txids)) if txids else 0
                for index in range(len(txids)):
                    txid = txids[(start + index) % len(txids)]
                    if txid in known:
                        continue
                    pending.append(txid)
                    if len(pending) >= batch:
                        self.state.txid_cursor = (start + index + 1) % len(txids)
                        break
                if not pending:
                    self.state.bootstrap_complete = True
                    time.sleep(2.0)
                    continue
                rows = _fetch_transactions_parallel(pending, max_workers=workers)
                now = _utc_now()
                for row in rows:
                    row.setdefault("found_at", now)
                added = self.state.upsert_batch(normalize_live_transactions(rows))
                self.last_ingest_at = now
                if added:
                    self._generation += 1
                    self.last_error = None
                elif not rows:
                    time.sleep(0.15)
                if self.state.transaction_count() >= LIVE_INITIAL_POOL_TARGET:
                    self.state.bootstrap_complete = True
            except Exception as exc:
                self.last_error = str(exc)
                time.sleep(1.5)

    def _websocket_loop(self) -> None:
        while True:
            try:
                self._run_websocket()
            except Exception as exc:
                self.ws_connected = False
                self.last_error = str(exc)
            time.sleep(0.8)

    def _run_websocket(self) -> None:
        try:
            import websocket
        except ImportError as exc:
            raise RuntimeError("websocket-client is required for live ingest") from exc

        urls = [str(u) for u in MEMPOOL_WS_URLS if u]
        if not urls:
            urls = ["wss://mempool.space/api/v1/ws"]
        ws_url = urls[self._ws_index % len(urls)]
        self._ws_index += 1

        def on_open(ws) -> None:
            self.ws_connected = True
            self.last_error = None
            ws.send(json.dumps({"action": "want", "data": ["stats", "blocks"]}))
            ws.send(json.dumps({"track-mempool": True}))

        def on_message(_ws, message: str) -> None:
            try:
                payload = json.loads(message)
            except json.JSONDecodeError:
                return
            self._handle_ws_payload(payload)

        def on_error(_ws, error) -> None:
            self.ws_connected = False
            msg = str(error)
            if "10060" not in msg:
                self.last_error = msg

        def on_close(_ws, _code, _msg) -> None:
            self.ws_connected = False

        app = websocket.WebSocketApp(
            ws_url,
            header=[
                "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) blockchain-ai",
                "Origin: https://mempool.space",
            ],
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )
        app.run_forever(ping_interval=20, ping_timeout=10)

    def _handle_ws_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        items: list[dict] = []
        for key in ("transactions", "added"):
            recent = payload.get(key)
            if isinstance(recent, list):
                items.extend(x for x in recent if isinstance(x, dict))
        delta = payload.get("mempool-transactions")
        if isinstance(delta, str):
            try:
                delta = json.loads(delta)
            except json.JSONDecodeError:
                delta = None
        if isinstance(delta, dict):
            added = delta.get("added") or []
            if isinstance(added, list):
                items.extend(x for x in added if isinstance(x, dict))
        if items:
            self.ingest_items(items)
        info = payload.get("mempoolInfo") or payload.get("mempool-info")
        if isinstance(info, dict):
            self.network_stats.update(
                {
                    "count": info.get("size", self.network_stats.get("count")),
                    "vsize": info.get("bytes", self.network_stats.get("vsize")),
                    "total_fee": info.get("total_fee", self.network_stats.get("total_fee")),
                }
            )

    def _rest_fallback_loop(self) -> None:
        """Pull recent txs from Esplora and blockchain.info. Never walks /txids."""
        while True:
            rows: list[dict] = []
            try:
                rows.extend(fetch_blockchain_info_unconfirmed())
            except Exception as exc:
                self.last_error = str(exc)
            try:
                rows.extend(fetch_recent_transaction_rows())
            except Exception as exc:
                if not rows:
                    self.last_error = str(exc)
            if rows:
                added = self.state.upsert_batch(normalize_live_transactions(rows))
                if added:
                    self._generation += 1
                    self.last_ingest_at = _utc_now()
                    self.last_error = None
            time.sleep(2.0)

    def _stats_loop(self) -> None:
        while True:
            try:
                stats = fetch_mempool_stats()
                if isinstance(stats, dict):
                    stats.pop("fee_histogram", None)
                    self.network_stats.update(stats)
            except Exception as exc:
                if not self.ws_connected:
                    self.last_error = str(exc)
            time.sleep(10.0)


def _records_for_json(df: pd.DataFrame) -> list[dict[str, Any]]:
    keep = [
        c
        for c in (
            "txid",
            "fee",
            "fee_rate",
            "fee_rate_basis",
            "size",
            "vsize",
            "vsize_vb",
            "weight",
            "value",
            "found_at",
            "rank_score",
            "predicted_waittime",
            "final_score",
        )
        if c in df.columns
    ]
    rows: list[dict[str, Any]] = []
    for rec in df[keep].to_dict(orient="records"):
        out: dict[str, Any] = {}
        for key, value in rec.items():
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float) and value != value:
                value = None
            if hasattr(value, "isoformat"):
                value = value.isoformat()
            out[key] = value
        rows.append(out)
    return rows


_HUB: Optional[LiveMempoolHub] = None
_HUB_LOCK = threading.Lock()


def get_hub() -> LiveMempoolHub:
    global _HUB
    with _HUB_LOCK:
        if _HUB is None:
            _HUB = LiveMempoolHub()
        return _HUB
