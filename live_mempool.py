"""Live Bitcoin mempool ingestion via mempool.space REST API."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Generator, Iterable, Optional, Set
from urllib.parse import urlencode, urlparse

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from config import (
    LIVE_BOOTSTRAP_EXTRA_POLLS,
    LIVE_BOOTSTRAP_PARALLEL_WORKERS,
    LIVE_BOOTSTRAP_POLL_LIMIT,
    LIVE_BOOTSTRAP_TX_ENRICH_CAP,
    LIVE_ENRICH_TRANSACTIONS,
    LIVE_INITIAL_POOL_TARGET,
    LIVE_MAX_ROLLING_TRANSACTIONS,
    LIVE_ONGOING_TX_ENRICH_CAP,
    LIVE_POLL_INTERVAL_SECONDS,
    LIVE_RECENT_TX_LIMIT,
    LIVE_TICK_POLL_LIMIT,
    LIVE_TX_ENRICH_CAP,
    LIVE_TXID_CACHE_SECONDS,
    MEMPOOL_API_BASE,
    MEMPOOL_API_FALLBACKS,
    MIN_REALISTIC_POOL_SIZE,
)

LIVE_MEMPOOL_STATS_CACHE_SECONDS = 2
_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
_http_session = requests.Session()
_http_session.headers.update(_HTTP_HEADERS)
_adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=0)
_http_session.mount("https://", _adapter)
_http_session.mount("http://", _adapter)
_host_lock = threading.Lock()
_host_block_until: dict[str, float] = {}
_host_use_curl: dict[str, bool] = {}
_preferred_base: Optional[str] = None
_txid_refresh_lock = threading.Lock()
_TX_FETCH_POOL = ThreadPoolExecutor(max_workers=8)


def _api_bases() -> list[str]:
    bases: list[str] = []
    for raw in (MEMPOOL_API_BASE, *MEMPOOL_API_FALLBACKS):
        base = str(raw).rstrip("/")
        if base and base not in bases:
            bases.append(base)
    preferred = _preferred_base
    if preferred and preferred in bases:
        return [preferred, *[b for b in bases if b != preferred]]
    return bases


def _curl_binary() -> Optional[str]:
    return shutil.which("curl.exe") or shutil.which("curl")


def _curl_get_json(url: str, params: Optional[object] = None, timeout: int = 20) -> object:
    """GET JSON via system curl (Windows Schannel), used when Python OpenSSL is blocked."""
    curl = _curl_binary()
    if not curl:
        raise requests.exceptions.SSLError("curl is not available as an SSL fallback")

    full_url = url
    if params:
        qs = urlencode(params, doseq=True)
        sep = "&" if "?" in url else "?"
        full_url = f"{url}{sep}{qs}"

    connect = max(2, min(3, int(timeout)))
    cmd = [
        curl,
        "-sS",
        "--fail",
        "--compressed",
        "--max-time",
        str(int(timeout)),
        "--connect-timeout",
        str(connect),
        "-H",
        f"Accept: {_HTTP_HEADERS['Accept']}",
        "-H",
        f"User-Agent: {_HTTP_HEADERS['User-Agent']}",
        full_url,
    ]
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout + 5,
        creationflags=flags,
    )
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "").strip()[:400]
        raise requests.exceptions.RequestException(
            f"curl failed ({completed.returncode}): {err or full_url}"
        )
    return json.loads(completed.stdout)


def _requests_get_json(url: str, params: Optional[object] = None, timeout: int = 20) -> object:
    response = _http_session.get(url, params=params, timeout=(2.5, timeout))
    response.raise_for_status()
    return response.json()


def _host_from_url(url: str) -> str:
    return urlparse(url).netloc.lower()


def _host_available(url: str) -> bool:
    host = _host_from_url(url)
    with _host_lock:
        return time.time() >= _host_block_until.get(host, 0.0)


def _mark_host_down(url: str, seconds: float = 20.0) -> None:
    host = _host_from_url(url)
    with _host_lock:
        _host_block_until[host] = time.time() + seconds


def _mark_host_ok(url: str) -> None:
    host = _host_from_url(url)
    with _host_lock:
        _host_block_until.pop(host, None)


def _is_rate_limited(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code == 429
    text = str(exc)
    return "429" in text or "Too Many Requests" in text


def _is_not_found(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in (400, 404, 410)
    text = str(exc).lower()
    return "404" in text or "http error 404" in text or "the requested url returned error: 404" in text


def _is_connect_failure(exc: BaseException) -> bool:
    if isinstance(exc, (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError, subprocess.TimeoutExpired, OSError)):
        return True
    text = str(exc).lower()
    return "timed out" in text or "10060" in text or "connection" in text


def _remember_base(url: str) -> None:
    global _preferred_base
    for raw in (MEMPOOL_API_BASE, *MEMPOOL_API_FALLBACKS):
        base = str(raw).rstrip("/")
        if base and url.startswith(base):
            with _host_lock:
                _preferred_base = base
            return


def _http_get_json(url: str, params: Optional[object] = None, timeout: int = 12) -> object:
    """
    Fetch JSON from a mempool/Esplora API.

    Tries Python requests first (keep-alive). Falls back to system curl on
    TLS/Cloudflare failures. Hosts that time out are skipped for a short time
    so one dead mirror cannot stall ingest. HTTP 404 does not mark a host down.
    """
    host = _host_from_url(url)
    with _host_lock:
        prefer_curl = _host_use_curl.get(host, False)

    order = ("curl", "requests") if prefer_curl else ("requests", "curl")
    last_exc: Optional[BaseException] = None
    for kind in order:
        try:
            if kind == "requests":
                payload = _requests_get_json(url, params=params, timeout=timeout)
            else:
                payload = _curl_get_json(url, params=params, timeout=timeout)
                with _host_lock:
                    _host_use_curl[host] = True
            _mark_host_ok(url)
            _remember_base(url)
            return payload
        except requests.exceptions.SSLError as exc:
            last_exc = exc
            with _host_lock:
                _host_use_curl[host] = True
            continue
        except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError) as exc:
            last_exc = exc
            break
        except (
            requests.RequestException,
            json.JSONDecodeError,
            subprocess.TimeoutExpired,
            OSError,
        ) as exc:
            last_exc = exc
            if _is_not_found(exc) or _is_rate_limited(exc):
                if _is_rate_limited(exc):
                    _mark_host_down(url, 90.0)
                raise
            if _is_connect_failure(exc):
                break
            continue
    if last_exc and _is_connect_failure(last_exc):
        _mark_host_down(url, 12.0)
    raise requests.exceptions.RequestException(str(last_exc) if last_exc else url)


def _get_json(path: str, params: Optional[object] = None, timeout: int = 12) -> object:
    errors: list[str] = []
    for base in _api_bases():
        url = f"{base}{path}"
        if not _host_available(url):
            continue
        try:
            return _http_get_json(url, params=params, timeout=timeout)
        except (
            requests.RequestException,
            json.JSONDecodeError,
            subprocess.TimeoutExpired,
            OSError,
        ) as exc:
            if _is_not_found(exc):
                raise
            errors.append(f"{url}: {exc}")
    joined = " | ".join(errors) if errors else "no reachable mempool API hosts"
    raise requests.exceptions.RequestException(joined)


class RollingMempoolState:
    """
    Maintain a rolling in-memory mempool snapshot keyed by txid.

    Accumulates across polls (upsert + dedupe); does not replace the pool each poll.
    """

    def __init__(self, max_transactions: int = LIVE_MAX_ROLLING_TRANSACTIONS) -> None:
        self.max_transactions = max_transactions
        self._lock = threading.RLock()
        self._transactions: dict[str, dict] = {}
        self.last_updated: Optional[datetime] = None
        self.poll_count = 0
        self.txid_cursor: int = 0
        self._txid_cache: list[str] = []
        self._txid_cache_ts: float = 0.0
        self.last_batch_added: int = 0
        self.last_ingest_stats: dict = {}
        self.inference_cache: dict[str, dict] = {}
        self.bootstrap_complete: bool = False
        self._txid_refreshing: bool = False
        self._mempool_stats_cache: Optional[dict] = None
        self._mempool_stats_cache_ts: float = 0.0

    def known_txids(self) -> Set[str]:
        with self._lock:
            return set(self._transactions.keys())

    def upsert_batch(self, batch_df: pd.DataFrame) -> int:
        """Insert or update transactions; returns count of newly added txids."""
        with self._lock:
            pool_before = len(self._transactions)
            stats = {
                "pool_size_before": pool_before,
                "newly_added_txs": 0,
                "duplicates_updated": 0,
                "duplicate_txs_skipped": 0,
                "dropped_txs": 0,
                "rolling_limit": self.max_transactions,
                "current_pool_size": pool_before,
                "monotonic_ok": True,
            }
            if batch_df.empty:
                self.last_batch_added = 0
                self.last_ingest_stats = stats
                return 0

            for row in batch_df.to_dict(orient="records"):
                txid = row.get("txid")
                if not txid:
                    continue
                key = str(txid)
                if key in self._transactions:
                    existing = self._transactions[key]
                    if existing == row:
                        stats["duplicate_txs_skipped"] += 1
                    else:
                        stats["duplicates_updated"] += 1
                    self._transactions[key] = row
                else:
                    stats["newly_added_txs"] += 1
                    self._transactions[key] = row

            dropped = 0
            if len(self._transactions) > self.max_transactions:
                before_trim = len(self._transactions)
                sorted_txs = sorted(
                    self._transactions.values(),
                    key=lambda tx: pd.to_datetime(tx.get("found_at"), errors="coerce"),
                    reverse=True,
                )
                self._transactions = {
                    str(tx["txid"]): tx for tx in sorted_txs[: self.max_transactions]
                }
                dropped = before_trim - len(self._transactions)
                stats["dropped_txs"] = dropped

            pool_after = len(self._transactions)
            stats["current_pool_size"] = pool_after
            stats["monotonic_ok"] = pool_after >= pool_before or dropped > 0

            self.last_batch_added = stats["newly_added_txs"]
            self.last_ingest_stats = stats
            self.last_updated = datetime.now(timezone.utc)
            self.poll_count += 1
            return self.last_batch_added

    def snapshot(self) -> pd.DataFrame:
        """Return current rolling mempool as DataFrame."""
        with self._lock:
            if not self._transactions:
                return pd.DataFrame()
            return pd.DataFrame(list(self._transactions.values())).reset_index(drop=True)

    def transaction_count(self) -> int:
        with self._lock:
            return len(self._transactions)

    def bulk_load_dataframe(self, df: pd.DataFrame) -> int:
        """Replace rolling pool from a pre-built DataFrame (startup seed)."""
        with self._lock:
            if df.empty:
                self._transactions = {}
                self.last_batch_added = 0
                return 0

            work = df.copy()
            if "txid" not in work.columns:
                work["txid"] = [f"seed_{i:08d}" for i in range(len(work))]

            records = work.to_dict(orient="records")
            self._transactions = {str(row["txid"]): row for row in records if row.get("txid")}

            if len(self._transactions) > self.max_transactions:
                sorted_txs = sorted(
                    self._transactions.values(),
                    key=lambda tx: pd.to_datetime(tx.get("found_at"), errors="coerce"),
                    reverse=True,
                )
                self._transactions = {
                    str(tx["txid"]): tx for tx in sorted_txs[: self.max_transactions]
                }

            self.last_batch_added = len(self._transactions)
            self.last_updated = datetime.now(timezone.utc)
            self.bootstrap_complete = True
            self.poll_count += 1
            return len(self._transactions)


def fetch_mempool_stats() -> dict:
    """Fetch aggregate mempool backlog statistics."""
    stats = _get_json("/mempool", timeout=8)
    return {
        "count": stats.get("count", 0),
        "vsize": stats.get("vsize", 0),
        "total_fee": stats.get("total_fee", 0),
        "fee_histogram": stats.get("fee_histogram", []),
    }


def fetch_recent_transaction_rows() -> list[dict]:
    """Last mempool txs from /mempool/recent — never walks /txids."""
    payload = _get_json("/mempool/recent", timeout=8)
    now = datetime.now(timezone.utc)
    rows: list[dict] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                row = row_from_api_tx(item, now=now)
                if row:
                    rows.append(row)
    return rows


def fetch_blockchain_info_unconfirmed() -> list[dict]:
    """Bulk unconfirmed txs — independent of mempool.space / Blockstream Esplora."""
    payload = _http_get_json(
        "https://blockchain.info/unconfirmed-transactions?format=json",
        timeout=20,
    )
    txs = payload.get("txs") if isinstance(payload, dict) else None
    if not isinstance(txs, list):
        return []
    now = datetime.now(timezone.utc)
    rows: list[dict] = []
    for item in txs:
        if not isinstance(item, dict):
            continue
        txid = item.get("hash")
        if not txid:
            continue
        fee = float(item.get("fee") or 0)
        size = float(item.get("size") or 0) or 1.0
        weight = item.get("weight") or int(size * 4)
        stamp = now
        raw_ts = item.get("time")
        if raw_ts:
            try:
                stamp = datetime.fromtimestamp(int(raw_ts), tz=timezone.utc)
            except (TypeError, ValueError, OSError):
                pass
        rows.append(
            {
                "txid": str(txid),
                "fee": fee,
                "fee_rate": fee / size,
                "size": size,
                "vsize": size,
                "weight": weight,
                "value": 0,
                "found_at": stamp,
            }
        )
    return rows


def _refresh_txid_cache(state: RollingMempoolState) -> None:
    try:
        payload = _get_json("/mempool/txids", timeout=12)
        if isinstance(payload, list) and payload:
            with state._lock:
                state._txid_cache = [str(t) for t in payload]
                state._txid_cache_ts = time.time()
    except requests.RequestException:
        return
    finally:
        state._txid_refreshing = False


def _get_mempool_txid_list(state: RollingMempoolState) -> list[str]:
    """Return cached mempool txids; refresh in the background so ingest never blocks."""
    now = time.time()
    cache = state._txid_cache
    if cache:
        stale = (now - state._txid_cache_ts) >= LIVE_TXID_CACHE_SECONDS
        if stale:
            with _txid_refresh_lock:
                if not state._txid_refreshing:
                    state._txid_refreshing = True
                    threading.Thread(target=_refresh_txid_cache, args=(state,), daemon=True).start()
        return cache

    payload = _get_json("/mempool/txids", timeout=12)
    if isinstance(payload, list) and payload:
        state._txid_cache = [str(t) for t in payload]
        state._txid_cache_ts = now
        state.txid_cursor = 0
    return state._txid_cache


def _fetch_transaction_times(txids: Iterable[str]) -> dict[str, datetime]:
    """Map txids to first-seen mempool timestamps."""
    txid_list = list(txids)
    if not txid_list:
        return {}

    params = [("txId[]", txid) for txid in txid_list]
    timestamps = _get_json("/v1/transaction-times", params=params, timeout=20)
    if not isinstance(timestamps, list):
        return {}

    found_at_map: dict[str, datetime] = {}
    for txid, ts in zip(txid_list, timestamps):
        if ts and ts > 0:
            found_at_map[txid] = datetime.fromtimestamp(ts, tz=timezone.utc)
    return found_at_map


def _enrich_transaction(txid: str, summary: dict) -> dict:
    """Fetch full transaction details when weight/size are missing."""
    details = _get_json(f"/tx/{txid}", timeout=6)
    fee = details.get("fee", summary.get("fee", 0))
    vsize = summary.get("vsize") or details.get("vsize") or details.get("size", 0)
    weight = details.get("weight") or (vsize * 4 if vsize else 0)
    size = details.get("size") or vsize

    fee_rate = fee / vsize if vsize else 0.0
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee_rate,
        "size": size,
        "vsize": vsize,
        "weight": weight,
        "value": summary.get("value", 0),
    }


def row_from_api_tx(item: dict, *, now: Optional[datetime] = None) -> Optional[dict]:
    """Normalize a mempool.space REST/WebSocket transaction object into a pool row."""
    row = _row_from_recent_item(item, enrich=False)
    if not row:
        return None
    stamp = now or datetime.now(timezone.utc)
    raw_ts = item.get("firstSeen") or item.get("firstSeenTime") or item.get("time")
    if raw_ts:
        try:
            stamp = datetime.fromtimestamp(int(raw_ts), tz=timezone.utc)
        except (TypeError, ValueError, OSError):
            pass
    row["found_at"] = stamp
    return row


def _row_from_recent_item(item: dict, enrich: bool) -> Optional[dict]:
    txid = item.get("txid")
    if not txid:
        return None

    if enrich and LIVE_ENRICH_TRANSACTIONS:
        try:
            return _enrich_transaction(txid, item)
        except requests.RequestException:
            pass

    fee = item.get("fee", 0)
    vsize = item.get("vsize", 0) or item.get("size", 0)
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / vsize if vsize else 0.0,
        "size": vsize,
        "vsize": vsize,
        "weight": item.get("weight") or (vsize * 4 if vsize else 0),
        "value": item.get("value", 0),
    }


def _fetch_transactions_parallel(txids: list[str], *, max_workers: int) -> list[dict]:
    """Fetch /tx details concurrently for bootstrap throughput."""
    if not txids:
        return []

    rows: list[dict] = []

    def _one(txid: str) -> Optional[dict]:
        try:
            return _enrich_transaction(txid, {})
        except requests.RequestException:
            return None

    futures = [_TX_FETCH_POOL.submit(_one, txid) for txid in txids]
    for fut in as_completed(futures):
        row = fut.result()
        if row:
            rows.append(row)
    return rows


def _fetch_supplemental_transactions(
    needed: int,
    known_txids: Set[str],
    state: RollingMempoolState,
    *,
    enrich_cap: Optional[int] = None,
    parallel: bool = False,
) -> list[dict]:
    """
    Walk cached network txid list to ingest tx not yet in the local rolling pool.

    Caps per-poll /tx enrichment calls to avoid API spam.
    """
    if needed <= 0:
        return []

    txid_list = _get_mempool_txid_list(state)
    if not txid_list:
        return []

    cap = enrich_cap if enrich_cap is not None else LIVE_TX_ENRICH_CAP
    pending_txids: list[str] = []
    scanned = 0
    max_scan = min(len(txid_list), max(needed * 40, cap * 4))

    while len(pending_txids) < cap and scanned < max_scan and state.txid_cursor < len(txid_list):
        txid = txid_list[state.txid_cursor]
        state.txid_cursor += 1
        scanned += 1
        if txid in known_txids:
            continue
        known_txids.add(txid)
        pending_txids.append(txid)
        if len(pending_txids) >= needed:
            break

    if not pending_txids:
        return []

    fetch_ids = pending_txids[:cap]
    if parallel and len(fetch_ids) > 4:
        return _fetch_transactions_parallel(
            fetch_ids,
            max_workers=LIVE_BOOTSTRAP_PARALLEL_WORKERS,
        )

    raw_rows: list[dict] = []
    for txid in fetch_ids:
        try:
            raw_rows.append(_enrich_transaction(txid, {}))
        except requests.RequestException:
            continue
    return raw_rows


def fetch_live_mempool_transactions(
    limit: int = LIVE_RECENT_TX_LIMIT,
    enrich: bool = LIVE_ENRICH_TRANSACTIONS,
    known_txids: Optional[Set[str]] = None,
    state: Optional[RollingMempoolState] = None,
    *,
    enrich_cap: Optional[int] = None,
    parallel_supplemental: bool = False,
) -> pd.DataFrame:
    """
    Fetch pending transactions for this poll cycle.

    Combines /mempool/recent with supplemental txid walk so each poll can add
    up to `limit` newly discovered transactions (deduped against known_txids).
    """
    known = set(known_txids or [])
    raw_rows: list[dict] = []

    recent = _get_json("/mempool/recent")
    enrich_used = 0
    if isinstance(recent, list):
        for item in recent:
            if len(raw_rows) >= limit:
                break
            txid = item.get("txid")
            if not txid or txid in known:
                continue
            # Cap expensive per-tx enrichment calls to keep each poll responsive.
            can_enrich = enrich and enrich_used < LIVE_TX_ENRICH_CAP
            row = _row_from_recent_item(item, enrich=can_enrich)
            if row:
                raw_rows.append(row)
                known.add(str(txid))
                if can_enrich:
                    enrich_used += 1

    # Walk /mempool/txids during bootstrap and continuously afterward.
    bootstrap_fill = (
        state is not None
        and not state.bootstrap_complete
        and state.transaction_count() < LIVE_INITIAL_POOL_TARGET
    )
    ongoing_fill = state is not None and state.bootstrap_complete
    supplemental_cap = enrich_cap
    if supplemental_cap is None:
        supplemental_cap = (
            LIVE_BOOTSTRAP_TX_ENRICH_CAP if bootstrap_fill else LIVE_ONGOING_TX_ENRICH_CAP
        )
    if (
        supplemental_cap > 0
        and state is not None
        and len(raw_rows) < limit
        and (LIVE_ENRICH_TRANSACTIONS or bootstrap_fill or ongoing_fill)
    ):
        supplemental = _fetch_supplemental_transactions(
            limit - len(raw_rows),
            known,
            state,
            enrich_cap=supplemental_cap,
            parallel=bootstrap_fill or parallel_supplemental,
        )
        raw_rows.extend(supplemental)

    if not raw_rows:
        return pd.DataFrame()

    now = datetime.now(timezone.utc)
    # Batch timestamp lookup only when the poll is small (keeps 1s polls responsive).
    if len(raw_rows) <= 40:
        try:
            found_at_map = _fetch_transaction_times(row["txid"] for row in raw_rows)
        except requests.RequestException:
            found_at_map = {}
    else:
        found_at_map = {}

    for row in raw_rows:
        row["found_at"] = found_at_map.get(row["txid"], now)

    return normalize_live_transactions(raw_rows)


def normalize_live_transactions(raw_rows: list[dict]) -> pd.DataFrame:
    """
    Normalize live API payloads into schema compatible with feature engineering.

    Output columns align with offline pipeline expectations (minus mined_at).
    """
    if not raw_rows:
        return pd.DataFrame()

    df = pd.DataFrame(raw_rows)
    df["txid"] = df["txid"].astype(str)
    df["fee_rate"] = pd.to_numeric(df.get("fee_rate"), errors="coerce")
    df["size"] = pd.to_numeric(df.get("size", df.get("vsize")), errors="coerce")
    df["weight"] = pd.to_numeric(df.get("weight"), errors="coerce")
    df["found_at"] = pd.to_datetime(df.get("found_at"), errors="coerce", utc=True)

    missing_weight = df["weight"].isna() | (df["weight"] <= 0)
    df.loc[missing_weight, "weight"] = df.loc[missing_weight, "size"] * 4

    df = df.dropna(subset=["fee_rate", "size", "weight", "found_at"])
    df = df[df["size"] > 0]
    df = df[df["fee_rate"] >= 0]

    return df.reset_index(drop=True)


def get_live_mempool_snapshot(
    state: Optional[RollingMempoolState] = None,
    limit: int = LIVE_RECENT_TX_LIMIT,
    *,
    bootstrap_mode: bool = False,
    fast_tick: bool = False,
) -> tuple[pd.DataFrame, dict, RollingMempoolState]:
    """
    Poll mempool, upsert into rolling state, return accumulated snapshot + stats.

    The rolling pool grows each poll until LIVE_MAX_ROLLING_TRANSACTIONS is reached.
    """
    if state is None:
        state = RollingMempoolState()

    if fast_tick:
        known = state.known_txids()
        batch = fetch_live_mempool_transactions(
            limit=min(limit, LIVE_TICK_POLL_LIMIT),
            enrich=False,
            known_txids=known,
            state=state,
            enrich_cap=0,
            parallel_supplemental=False,
        )
        total_added = state.upsert_batch(batch)
        stats = dict(state._mempool_stats_cache or {"count": 0, "vsize": 0, "total_fee": 0})
        stats["rolling_count"] = state.transaction_count()
        stats["batch_added"] = total_added
        stats["last_updated"] = state.last_updated
        if state.last_ingest_stats:
            stats.update(state.last_ingest_stats)
        return state.snapshot(), stats, state

    poll_limit = limit
    if bootstrap_mode:
        poll_limit = max(limit, LIVE_BOOTSTRAP_POLL_LIMIT)

    passes = 1
    if bootstrap_mode:
        passes = 1 + LIVE_BOOTSTRAP_EXTRA_POLLS

    total_added = 0
    for _ in range(passes):
        known = state.known_txids()
        in_bootstrap = (
            not state.bootstrap_complete
            and state.transaction_count() < LIVE_INITIAL_POOL_TARGET
        )
        # Fast start: recent endpoint only until we have a baseline pool.
        if state.transaction_count() == 0:
            enrich_cap = 0
            parallel = False
        elif bootstrap_mode:
            enrich_cap = LIVE_BOOTSTRAP_TX_ENRICH_CAP
            parallel = True
        elif in_bootstrap:
            enrich_cap = min(LIVE_ONGOING_TX_ENRICH_CAP, 25)
            parallel = False
        else:
            enrich_cap = LIVE_ONGOING_TX_ENRICH_CAP
            parallel = False
        batch = fetch_live_mempool_transactions(
            limit=poll_limit,
            known_txids=known,
            state=state,
            enrich_cap=enrich_cap,
            parallel_supplemental=parallel,
        )
        total_added += state.upsert_batch(batch)
        if state.transaction_count() >= LIVE_INITIAL_POOL_TARGET:
            state.bootstrap_complete = True
            break
        if batch.empty:
            break

    if state.transaction_count() >= LIVE_INITIAL_POOL_TARGET:
        state.bootstrap_complete = True

    now_ts = time.time()
    if (
        state._mempool_stats_cache is not None
        and (now_ts - state._mempool_stats_cache_ts) < LIVE_MEMPOOL_STATS_CACHE_SECONDS
    ):
        stats = dict(state._mempool_stats_cache)
    else:
        stats = fetch_mempool_stats()
        state._mempool_stats_cache = dict(stats)
        state._mempool_stats_cache_ts = now_ts
    stats["rolling_count"] = state.transaction_count()
    stats["batch_added"] = total_added
    stats["last_updated"] = state.last_updated
    if state.last_ingest_stats:
        stats.update(state.last_ingest_stats)

    return state.snapshot(), stats, state


def bootstrap_live_pool(
    state: Optional[RollingMempoolState] = None,
    *,
    target_size: int = MIN_REALISTIC_POOL_SIZE,
    max_rounds: int = 8,
) -> tuple[pd.DataFrame, dict, RollingMempoolState]:
    """Aggressively fill the rolling pool from mempool.space before block building."""
    rolling = state or RollingMempoolState()
    stats: dict = {}
    snapshot = pd.DataFrame()
    for _ in range(max_rounds):
        snapshot, stats, rolling = get_live_mempool_snapshot(
            state=rolling,
            limit=LIVE_BOOTSTRAP_POLL_LIMIT,
            bootstrap_mode=True,
        )
        if rolling.transaction_count() >= target_size:
            break
        if int(stats.get("batch_added", 0)) == 0:
            break
    rolling.bootstrap_complete = rolling.transaction_count() >= LIVE_INITIAL_POOL_TARGET
    return snapshot, stats, rolling


def stream_transaction_batches(
    poll_interval: float = LIVE_POLL_INTERVAL_SECONDS,
    limit: int = LIVE_RECENT_TX_LIMIT,
    max_batches: Optional[int] = None,
    state: Optional[RollingMempoolState] = None,
) -> Generator[tuple[pd.DataFrame, dict, RollingMempoolState], None, None]:
    """
    Lightweight polling stream that yields rolling mempool snapshots.

    Intended for notebooks, services, and future websocket adapters.
    """
    rolling_state = state or RollingMempoolState()
    batches_yielded = 0

    while True:
        snapshot, stats, rolling_state = get_live_mempool_snapshot(
            state=rolling_state,
            limit=limit,
        )
        yield snapshot, stats, rolling_state

        batches_yielded += 1
        if max_batches is not None and batches_yielded >= max_batches:
            break

        time.sleep(poll_interval)
