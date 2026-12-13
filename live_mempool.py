"""Live Bitcoin mempool ingestion via mempool.space REST API."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable, Generator, Iterable, Optional, Sequence, Set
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
    CONFIRMATION_LOOKUP_BUDGET_SECONDS,
    CONFIRMATION_LOOKUP_LIMIT,
    CONFIRMATION_LOOKUP_WORKERS,
    INPUT_ENRICH_BUDGET_SECONDS,
    INPUT_ENRICH_LIMIT,
    INPUT_ENRICH_WORKERS,
    PARENT_STATUS_CACHE_PATH,
    PARENT_STATUS_CONFIRMED_TTL_SECONDS,
    PARENT_STATUS_UNCONFIRMED_TTL_SECONDS,
    LIVE_TXID_CACHE_SECONDS,
    MEMPOOL_API_BASE,
    MEMPOOL_API_FALLBACKS,
    MIN_REALISTIC_POOL_SIZE,
)
from snapshot_contract import (
    PROVIDER_INDEX_NOTE,
    identified_input_count,
    input_refs_from_source,
    inputs_settled,
    txs_needing_input_bodies,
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


def _known_input_refs(row: dict) -> Optional[list]:
    """Return input refs only when this row actually carries a list.

    A missing key or a null cell means the source did not provide inputs.
    It is not an empty input list and must not overwrite a known list.
    """
    refs = row.get("input_refs")
    if isinstance(refs, list):
        return refs
    return None


def _retain_known_input_refs(existing: dict, incoming: dict) -> dict:
    """Use the incoming row, but do not replace a better input list.

    A missing incoming list keeps the stored list. A list that identifies
    fewer parents, such as a blockchain.info record whose prev_out has no
    transaction id, also keeps the stored list.
    """
    existing_refs = _known_input_refs(existing)
    incoming_refs = _known_input_refs(incoming)
    if existing_refs is None:
        return incoming
    if incoming_refs is None or identified_input_count(existing_refs) > identified_input_count(incoming_refs):
        retained = dict(incoming)
        retained["input_refs"] = existing_refs
        return retained
    return incoming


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

    def txids_with_settled_inputs(self) -> Set[str]:
        """Transaction ids whose stored inputs already identify every parent."""
        with self._lock:
            return {
                txid
                for txid, row in self._transactions.items()
                if inputs_settled(row.get("input_refs"))
            }

    def txids_with_unsettled_inputs(self, limit: int) -> list[str]:
        """Ids that still need a fuller input record, capped to respect API limits."""
        found: list[str] = []
        with self._lock:
            for txid, row in self._transactions.items():
                if inputs_settled(row.get("input_refs")):
                    continue
                found.append(txid)
                if len(found) >= limit:
                    break
        return found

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
                    elif existing.get("vsize_reliable") and not row.get("vsize_reliable"):
                        # Keep a measured virtual size. A later feed that only has
                        # serialized size must not overwrite it.
                        stats["duplicates_updated"] += 1
                        stats["kept_reliable_vsize"] = int(stats.get("kept_reliable_vsize", 0)) + 1
                        incoming_refs = _known_input_refs(row)
                        existing_refs = _known_input_refs(existing)
                        if incoming_refs is not None and identified_input_count(incoming_refs) > identified_input_count(existing_refs):
                            existing["input_refs"] = incoming_refs
                        elif existing_refs is None and incoming_refs is not None:
                            existing["input_refs"] = incoming_refs
                    else:
                        stats["duplicates_updated"] += 1
                        self._transactions[key] = _retain_known_input_refs(existing, row)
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


def row_from_blockchain_info_item(item: dict, *, now: Optional[datetime] = None) -> Optional[dict]:
    """Normalize one blockchain.info unconfirmed transaction. Does not fetch the network."""
    txid = item.get("hash") or item.get("txid")
    if not txid:
        return None
    fee = float(item.get("fee") or 0)
    size = float(item.get("size") or 0) or 1.0
    annotation = _vsize_annotation(api_vsize=None, api_weight=item.get("weight"))
    # Stored fee_rate below is fee/serialized size, even when weight yields a vsize.
    annotation["fee_rate_basis"] = "sat_per_serialized_byte"
    if annotation["vsize_reliable"] and annotation.get("vsize_vb"):
        weight = _positive_float(item.get("weight"))
    else:
        weight = int(size * 4)
    stamp = now or datetime.now(timezone.utc)
    raw_ts = item.get("time")
    if raw_ts:
        try:
            stamp = datetime.fromtimestamp(int(raw_ts), tz=timezone.utc)
        except (TypeError, ValueError, OSError):
            pass
    row = {
        "txid": str(txid),
        "fee": fee,
        "fee_rate": fee / size,
        "size": size,
        "vsize": size,
        "weight": weight,
        "value": 0,
        "found_at": stamp,
        **annotation,
    }
    refs = input_refs_from_source(item)
    if refs is not None:
        row["input_refs"] = refs
    return row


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
        row = row_from_blockchain_info_item(item, now=now)
        if row:
            rows.append(row)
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


def _fetch_mempool_txids(url: str, timeout: float) -> dict[str, Any]:
    """GET one mempool-index URL and keep the status, size, and parsed body.

    This path does not consult the ingest host cooldown. A 429 is returned to
    the caller instead of being turned into an empty id list.
    """
    started = time.perf_counter()
    try:
        response = _http_session.get(url, timeout=(min(5.0, timeout), timeout))
    except requests.exceptions.SSLError:
        return _fetch_mempool_txids_curl(url, timeout, started)
    except Exception as exc:
        return {
            "url": url,
            "status_code": None,
            "response_bytes": None,
            "payload": None,
            "error": f"{type(exc).__name__}: {exc}",
            "duration_seconds": round(time.perf_counter() - started, 3),
        }
    raw = response.content or b""
    payload = None
    error = None
    try:
        payload = response.json()
    except Exception as exc:
        error = f"Response was not JSON: {exc}"
    if response.status_code != 200 and error is None:
        message = ""
        if isinstance(payload, dict):
            message = str(payload.get("message") or payload.get("error") or "")
        error = f"HTTP {response.status_code}" + (f": {message}" if message else "")
    return {
        "url": url,
        "status_code": int(response.status_code),
        "response_bytes": len(raw),
        "payload": payload,
        "error": error,
        "duration_seconds": round(time.perf_counter() - started, 3),
    }


def _fetch_mempool_txids_curl(url: str, timeout: float, started: float) -> dict[str, Any]:
    curl = _curl_binary()
    if not curl:
        return {
            "url": url,
            "status_code": None,
            "response_bytes": None,
            "payload": None,
            "error": "SSL failed and curl is not available",
            "duration_seconds": round(time.perf_counter() - started, 3),
        }
    connect = max(2, min(5, int(timeout)))
    cmd = [
        curl,
        "-sS",
        "--compressed",
        "--max-time",
        str(max(1, int(timeout))),
        "--connect-timeout",
        str(connect),
        "-w",
        "%{http_code}",
        "-H",
        f"Accept: {_HTTP_HEADERS['Accept']}",
        "-H",
        f"User-Agent: {_HTTP_HEADERS['User-Agent']}",
        url,
    ]
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 5,
            creationflags=flags,
        )
    except Exception as exc:
        return {
            "url": url,
            "status_code": None,
            "response_bytes": None,
            "payload": None,
            "error": f"{type(exc).__name__}: {exc}",
            "duration_seconds": round(time.perf_counter() - started, 3),
        }
    text = completed.stdout or ""
    status = int(text[-3:]) if len(text) >= 3 and text[-3:].isdigit() else None
    body = text[:-3] if status is not None else text
    payload = None
    error = None
    if completed.returncode != 0 and status is None:
        error = (completed.stderr or f"curl failed ({completed.returncode})")[:300]
    else:
        try:
            payload = json.loads(body) if body else None
        except json.JSONDecodeError as exc:
            error = f"Response was not JSON: {exc}"
    if status != 200 and error is None:
        error = f"HTTP {status}"
    return {
        "url": url,
        "status_code": status,
        "response_bytes": len(body.encode("utf-8")),
        "payload": payload,
        "error": error,
        "duration_seconds": round(time.perf_counter() - started, 3),
    }


def _classify_index_payload(attempt: dict[str, Any]) -> tuple[Optional[list[str]], str]:
    """Return (ids, outcome). outcome is available, empty, or failed."""
    status = attempt.get("status_code")
    payload = attempt.get("payload")
    if status != 200:
        return None, "failed"
    if not isinstance(payload, list):
        return None, "failed"
    ids: list[str] = []
    for item in payload:
        if not isinstance(item, str) or not item.strip():
            return None, "failed"
        ids.append(item.strip())
    if not ids:
        return None, "empty"
    return ids, "available"


def capture_provider_mempool_index(
    *,
    bases: Optional[Sequence[str]] = None,
    fetch: Optional[Callable[[str, float], dict[str, Any]]] = None,
    pause: Callable[[float], None] = time.sleep,
    budget_seconds: float = 40.0,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Fetch GET /mempool/txids for a freeze.

    Ingest cooldowns are ignored so a recent 429 cannot skip every host.
    Each host is tried once, then failed hosts are retried once after a short
    pause if the budget remains. HTTP failures stay failures. An empty 200
    list is unavailable. A non-list body is failed, not an empty index.
    """
    requested_at = datetime.now(timezone.utc)
    started = clock()
    chosen = [str(base).rstrip("/") for base in (bases if bases is not None else _api_bases()) if str(base).strip()]
    fetch_impl = fetch or _fetch_mempool_txids
    attempts: list[dict[str, Any]] = []
    winner: Optional[tuple[str, dict[str, Any], list[str]]] = None

    def run_pass(hosts: Sequence[str]) -> None:
        nonlocal winner
        for base in hosts:
            if winner is not None or clock() - started >= budget_seconds:
                return
            remaining = budget_seconds - (clock() - started)
            if remaining < 2:
                return
            url = f"{base}/mempool/txids"
            try:
                attempt = fetch_impl(url, min(20.0, remaining))
            except Exception as exc:
                attempt = {
                    "url": url,
                    "status_code": None,
                    "response_bytes": None,
                    "payload": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "duration_seconds": None,
                }
            if not isinstance(attempt, dict):
                attempt = {
                    "url": url,
                    "status_code": None,
                    "response_bytes": None,
                    "payload": None,
                    "error": "Fetch returned an unexpected result.",
                    "duration_seconds": None,
                }
            ids, outcome = _classify_index_payload(attempt)
            stored = {
                "url": attempt.get("url") or url,
                "status_code": attempt.get("status_code"),
                "response_bytes": attempt.get("response_bytes"),
                "duration_seconds": attempt.get("duration_seconds"),
                "error": attempt.get("error"),
                "outcome": "available" if outcome == "available" else "unavailable" if outcome == "empty" else "failed",
            }
            if outcome == "failed" and stored["error"] is None and attempt.get("status_code") == 200:
                stored["error"] = "Expected a JSON list of transaction ids."
            attempts.append(stored)
            if ids is not None:
                winner = (url, stored, ids)
                return

    run_pass(chosen)
    retryable = [
        item for item in attempts
        if item["outcome"] == "failed" and item.get("status_code") != 200
    ]
    if winner is None and retryable:
        remaining = budget_seconds - (clock() - started)
        if remaining > 3:
            pause(min(2.0, remaining - 1))
            failed_hosts = []
            for item in retryable:
                base = str(item.get("url") or "")
                suffix = "/mempool/txids"
                if base.endswith(suffix):
                    base = base[: -len(suffix)]
                if base and base not in failed_hosts:
                    failed_hosts.append(base)
            run_pass(failed_hosts)

    completed_at = datetime.now(timezone.utc)
    duration = round(clock() - started, 3)
    if winner is not None:
        url, stored, ids = winner
        return {
            "status": "available",
            "captured": True,
            "reason": None,
            "endpoint": "/mempool/txids",
            "url": url,
            "http_status": stored.get("status_code"),
            "response_bytes": stored.get("response_bytes"),
            "duration_seconds": duration,
            "count": len(ids),
            "requested_at": requested_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "attempts": attempts,
            "txids": ids,
            "note": PROVIDER_INDEX_NOTE,
            "parents_marked_confirmed": 0,
            "basis": "provider_mempool_membership",
        }
    empty = any(item["outcome"] == "unavailable" for item in attempts)
    if empty and not any(item["outcome"] == "failed" for item in attempts):
        sample = next(item for item in attempts if item["outcome"] == "unavailable")
        return {
            "status": "unavailable",
            "captured": False,
            "reason": "The provider returned an empty mempool transaction list.",
            "endpoint": "/mempool/txids",
            "url": sample.get("url"),
            "http_status": sample.get("status_code"),
            "response_bytes": sample.get("response_bytes"),
            "duration_seconds": duration,
            "count": 0,
            "requested_at": requested_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "attempts": attempts,
            "note": PROVIDER_INDEX_NOTE,
            "parents_marked_confirmed": 0,
            "basis": None,
        }
    parts = []
    for item in attempts[:6]:
        bit = str(item.get("url") or "host")
        if item.get("status_code") is not None:
            bit += f" HTTP {item['status_code']}"
        if item.get("error"):
            bit += f" ({item['error']})"
        parts.append(bit)
    if not parts:
        reason = "Provider mempool index request failed: the time limit was reached before a host was contacted."
    else:
        reason = "Provider mempool index request failed: " + " | ".join(parts)
    return {
        "status": "failed",
        "captured": False,
        "reason": reason,
        "endpoint": "/mempool/txids",
        "url": None,
        "http_status": None,
        "response_bytes": None,
        "duration_seconds": duration,
        "count": None,
        "requested_at": requested_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "attempts": attempts,
        "note": PROVIDER_INDEX_NOTE,
        "parents_marked_confirmed": 0,
        "basis": None,
    }


_status_cache: dict[str, dict[str, Any]] = {}
_status_cache_lock = threading.Lock()


def _interpret_tx_status(attempt: dict[str, Any]) -> dict[str, Any]:
    """Accept confirmed only when the status body says confirmed is boolean true."""
    status_code = attempt.get("status_code")
    payload = attempt.get("payload")
    if status_code == 429:
        return {
            "confirmed": False,
            "inconclusive": True,
            "stop": True,
            "lookup_state": "rate_limited",
            "http_status": 429,
            "error": attempt.get("error") or "HTTP 429",
        }
    if status_code is None:
        return {
            "confirmed": False,
            "inconclusive": True,
            "stop": False,
            "lookup_state": "failed",
            "http_status": None,
            "error": attempt.get("error") or "Transaction status request failed.",
        }
    if status_code != 200 or not isinstance(payload, dict) or not isinstance(payload.get("confirmed"), bool):
        state = "malformed" if status_code == 200 else "failed"
        return {
            "confirmed": False,
            "inconclusive": True,
            "stop": False,
            "lookup_state": state,
            "http_status": status_code,
            "error": attempt.get("error") or "Transaction status was missing or not a boolean.",
        }
    height = payload.get("block_height")
    confirmed = payload.get("confirmed") is True
    return {
        "confirmed": confirmed,
        "inconclusive": False,
        "stop": False,
        "lookup_state": "confirmed" if confirmed else "unconfirmed",
        "http_status": 200,
        "block_height": height if isinstance(height, int) and not isinstance(height, bool) else None,
        "error": None,
    }


def _status_is_fresh(record: dict[str, Any], now: float) -> bool:
    observed = record.get("observed_at")
    if not isinstance(observed, (int, float)):
        return False
    age = now - float(observed)
    if record.get("lookup_state") == "confirmed" and record.get("confirmed") is True:
        return age <= PARENT_STATUS_CONFIRMED_TTL_SECONDS
    if record.get("lookup_state") == "unconfirmed" and record.get("confirmed") is False and not record.get("inconclusive"):
        return age <= PARENT_STATUS_UNCONFIRMED_TTL_SECONDS
    return False


def _remember_status(txid: str, parsed: dict[str, Any], *, now: float) -> None:
    if parsed.get("inconclusive"):
        return
    stored = dict(parsed)
    stored["observed_at"] = now
    stored["lookup_state"] = "confirmed" if parsed.get("confirmed") is True else "unconfirmed"
    with _status_cache_lock:
        _status_cache[txid] = stored


def _preload_status_disk(path: str) -> None:
    entries = _load_status_disk(path)
    with _status_cache_lock:
        for txid, record in entries.items():
            _status_cache.setdefault(txid, record)


def _flush_status_disk(path: str) -> None:
    with _status_cache_lock:
        entries = {
            txid: record
            for txid, record in _status_cache.items()
            if isinstance(record, dict) and not record.get("inconclusive")
        }
    _save_status_disk(path, entries)


def _load_status_disk(path: str) -> dict[str, dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, dict):
        return {}
    return {str(key): value for key, value in entries.items() if isinstance(value, dict)}


def _save_status_disk(path: str, entries: dict[str, dict[str, Any]]) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "entries": entries}, handle)
    os.replace(temporary, path)


def _cached_status(txid: str, *, persist_path: Optional[str], now: float) -> Optional[dict[str, Any]]:
    with _status_cache_lock:
        cached = _status_cache.get(txid)
        if cached is None and persist_path:
            disk = _load_status_disk(persist_path)
            cached = disk.get(txid)
            if isinstance(cached, dict):
                _status_cache[txid] = cached
    if not isinstance(cached, dict) or not _status_is_fresh(cached, now):
        return None
    return dict(cached)


def _fetch_tx_status(base: str, txid: str, timeout: float = 6.0) -> dict[str, Any]:
    url = f"{base.rstrip('/')}/tx/{txid}/status"
    try:
        response = _http_session.get(url, timeout=(min(3.0, timeout), timeout))
    except Exception as exc:
        return {"status_code": None, "payload": None, "error": f"{type(exc).__name__}: {exc}"}
    payload = None
    error = None
    try:
        payload = response.json()
    except Exception as exc:
        error = f"Response was not JSON: {exc}"
    if response.status_code != 200 and error is None:
        error = f"HTTP {response.status_code}"
    return {"status_code": int(response.status_code), "payload": payload, "error": error}


def lookup_transaction_statuses(
    txids: Sequence[str],
    *,
    base: Optional[str] = None,
    fetch: Optional[Callable[[str], dict[str, Any]]] = None,
    limit: int = CONFIRMATION_LOOKUP_LIMIT,
    budget_seconds: float = CONFIRMATION_LOOKUP_BUDGET_SECONDS,
    workers: int = CONFIRMATION_LOOKUP_WORKERS,
    clock: Callable[[], float] = time.monotonic,
    persist_path: Optional[str] = None,
) -> dict[str, Any]:
    """Check GET /tx/{txid}/status for a bounded, ordered list of parent ids.

    A failed, rate-limited, or non-boolean response stays inconclusive.
    Results are not confirmation unless confirmed is exactly true.
    Fresh conclusive results are reused and do not consume the request budget.
    """
    ordered = [str(item) for item in txids if str(item).strip()]
    disk_path = persist_path
    if disk_path is None and fetch is None and os.environ.get("BLOCKCHAIN_AI_DISABLE_INGEST") != "1":
        disk_path = str(PARENT_STATUS_CACHE_PATH)
    if fetch is None and os.environ.get("BLOCKCHAIN_AI_DISABLE_INGEST") == "1":
        return {
            "status": "unavailable",
            "reason": "Confirmation lookups were not requested.",
            "endpoint": "/tx/{txid}/status",
            "limit": int(limit),
            "checked": 0,
            "confirmed": 0,
            "unconfirmed": 0,
            "inconclusive": 0,
            "skipped": len(ordered),
            "resolved_from_cache": 0,
            "pending_after": len(ordered),
            "stopped_reason": None,
            "results": {},
        }
    chosen_base = (base or (_api_bases()[0] if _api_bases() else "")).rstrip("/")
    if disk_path:
        _preload_status_disk(disk_path)
    started = clock()
    now = time.time()
    results: dict[str, dict[str, Any]] = {}
    pending: list[str] = []
    for txid in ordered:
        cached = _cached_status(txid, persist_path=disk_path, now=now)
        if cached is not None:
            cached["lookup_state"] = "confirmed" if cached.get("confirmed") is True else "unconfirmed"
            cached["from_cache"] = True
            results[txid] = cached
        else:
            pending.append(txid)
    resolved_from_cache = len(results)
    stopped = None
    checked_ids: list[str] = []

    def one(txid: str) -> dict[str, Any]:
        cached = _cached_status(txid, persist_path=disk_path, now=now)
        if cached is not None:
            return cached
        try:
            attempt = fetch(txid) if fetch is not None else _fetch_tx_status(chosen_base, txid)
        except Exception as exc:
            attempt = {"status_code": None, "payload": None, "error": f"{type(exc).__name__}: {exc}"}
        parsed = _interpret_tx_status(attempt if isinstance(attempt, dict) else {})
        _remember_status(txid, parsed, now=time.time())
        return parsed

    index = 0
    while index < len(pending) and len(checked_ids) < int(limit):
        if clock() - started >= float(budget_seconds):
            stopped = "time_budget"
            break
        if stopped == "rate_limited":
            break
        batch = []
        while index < len(pending) and len(batch) < max(1, int(workers)) and len(checked_ids) + len(batch) < int(limit):
            batch.append(pending[index])
            index += 1
        if not batch:
            break
        if workers <= 1 or fetch is not None:
            parsed_batch = [one(txid) for txid in batch]
        else:
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                parsed_batch = list(pool.map(one, batch))
        for txid, parsed in zip(batch, parsed_batch):
            results[txid] = parsed
            checked_ids.append(txid)
            if parsed.get("stop"):
                stopped = "rate_limited"
                break
    if disk_path:
        _flush_status_disk(disk_path)
    confirmed = sum(1 for item in results.values() if item.get("confirmed") is True and not item.get("inconclusive"))
    unconfirmed = sum(1 for item in results.values() if item.get("confirmed") is False and not item.get("inconclusive"))
    inconclusive = sum(1 for item in results.values() if item.get("inconclusive"))
    return {
        "status": "available" if results or pending else "unavailable",
        "reason": None if results or not pending else "No parent was checked.",
        "endpoint": "/tx/{txid}/status",
        "base": chosen_base or None,
        "limit": int(limit),
        "budget_seconds": float(budget_seconds),
        "duration_seconds": round(clock() - started, 3),
        "checked": len(checked_ids),
        "confirmed": confirmed,
        "unconfirmed": unconfirmed,
        "inconclusive": inconclusive,
        "skipped": max(0, len(pending) - len(checked_ids)),
        "resolved_from_cache": resolved_from_cache,
        "pending_after": max(0, len(pending) - len(checked_ids)),
        "stopped_reason": stopped,
        "results": results,
    }


def enrich_input_bodies(
    frame: pd.DataFrame,
    *,
    limit: int = INPUT_ENRICH_LIMIT,
    budget_seconds: float = INPUT_ENRICH_BUDGET_SECONDS,
    workers: int = INPUT_ENRICH_WORKERS,
    fetch: Optional[Callable[[str], Any]] = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Fill missing parent ids from full transaction bodies. Failures leave the row unchanged."""
    needed = txs_needing_input_bodies(frame) if isinstance(frame, pd.DataFrame) else []
    report = {
        "considered": len(needed),
        "checked": 0,
        "updated": 0,
        "failed": 0,
        "skipped": max(0, len(needed) - int(limit)),
        "stopped_reason": None,
        "duration_seconds": 0.0,
    }
    if fetch is None and os.environ.get("BLOCKCHAIN_AI_DISABLE_INGEST") == "1":
        report["skipped"] = len(needed)
        report["stopped_reason"] = "ingest_disabled"
        return report
    if not needed or not isinstance(frame, pd.DataFrame) or "txid" not in frame.columns:
        return report
    chosen = needed[: int(limit)]
    report["skipped"] = len(needed) - len(chosen)
    started = clock()
    positions = {txid: index for index, txid in enumerate(frame["txid"].astype(str).tolist())}
    current = frame["input_refs"].tolist() if "input_refs" in frame.columns else [None] * len(frame)

    def one(txid: str) -> Optional[list]:
        try:
            body = fetch(txid) if fetch is not None else _get_json(f"/tx/{txid}", timeout=6)
        except Exception:
            return None
        if not isinstance(body, dict):
            return None
        return input_refs_from_source(body)

    index = 0
    stopped = None
    while index < len(chosen):
        if clock() - started >= float(budget_seconds):
            stopped = "time_budget"
            break
        batch = chosen[index: index + max(1, int(workers))]
        index += len(batch)
        if workers <= 1 or fetch is not None:
            fetched = [one(txid) for txid in batch]
        else:
            with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                fetched = list(pool.map(one, batch))
        for txid, refs in zip(batch, fetched):
            report["checked"] += 1
            if not isinstance(refs, list):
                report["failed"] += 1
                continue
            slot = positions.get(txid)
            if slot is None:
                continue
            if identified_input_count(refs) > identified_input_count(current[slot]):
                current[slot] = refs
                report["updated"] += 1
    frame["input_refs"] = current
    report["stopped_reason"] = stopped
    report["skipped"] = len(needed) - report["checked"]
    report["duration_seconds"] = round(clock() - started, 3)
    return report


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


def _positive_float(value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    if number != number or number <= 0:
        return 0.0
    return number


def _vsize_annotation(
    *,
    api_vsize: object,
    api_weight: object,
) -> dict:
    """Record whether virtual size is actually known.

    `vsize_vb` is virtual size in vbytes. `vsize_reliable` is true only when the
    source provided vsize or consensus weight. A synthesized weight of size*4
    is not treated as virtual size.
    """
    vsize_num = _positive_float(api_vsize)
    weight_num = _positive_float(api_weight)
    if vsize_num > 0:
        return {
            "vsize_vb": vsize_num,
            "vsize_reliable": True,
            "weight_from_api": weight_num > 0,
            "fee_rate_basis": "sat_per_vb",
        }
    if weight_num > 0:
        vsize_vb = float((int(weight_num) + 3) // 4)
        if vsize_vb > 0:
            return {
                "vsize_vb": vsize_vb,
                "vsize_reliable": True,
                "weight_from_api": True,
                "fee_rate_basis": "sat_per_vb",
            }
    return {
        "vsize_vb": None,
        "vsize_reliable": False,
        "weight_from_api": False,
        "fee_rate_basis": "sat_per_serialized_byte",
    }


def _enrich_transaction(txid: str, summary: dict) -> dict:
    """Fetch full transaction details when weight/size are missing."""
    details = _get_json(f"/tx/{txid}", timeout=6)
    fee = details.get("fee", summary.get("fee", 0))
    api_vsize = summary.get("vsize") if summary.get("vsize") else details.get("vsize")
    api_weight = details.get("weight")
    annotation = _vsize_annotation(api_vsize=api_vsize, api_weight=api_weight)
    vsize = api_vsize or details.get("size", 0)
    weight = api_weight or (vsize * 4 if vsize else 0)
    size = details.get("size") or vsize

    fee_rate = fee / vsize if vsize else 0.0
    if not annotation["vsize_reliable"]:
        annotation["fee_rate_basis"] = "sat_per_serialized_byte"
    row = {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee_rate,
        "size": size,
        "vsize": vsize,
        "weight": weight,
        "value": summary.get("value", 0),
        **annotation,
    }
    # The /tx body is already fetched. Do not request it again for inputs.
    refs = input_refs_from_source(details)
    if refs is None:
        refs = input_refs_from_source(summary)
    if refs is not None:
        row["input_refs"] = refs
    return row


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
    annotation = _vsize_annotation(api_vsize=item.get("vsize"), api_weight=item.get("weight"))
    if not annotation["vsize_reliable"]:
        annotation["fee_rate_basis"] = "sat_per_serialized_byte"
    row = {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / vsize if vsize else 0.0,
        "size": vsize,
        "vsize": vsize,
        "weight": item.get("weight") or (vsize * 4 if vsize else 0),
        "value": item.get("value", 0),
        **annotation,
    }
    refs = input_refs_from_source(item)
    if refs is not None:
        row["input_refs"] = refs
    return row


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


_ESPLORA_BASES = (
    "https://mempool.bullbitcoin.com/api",
    "https://mempool.bitcoin.nl/api",
    "https://btcscan.org/api",
    "https://blockstream.info/api",
)
_esplora_base = _ESPLORA_BASES[0]


def _esplora_get(path: str, timeout: int = 20) -> object:
    """Read one Esplora path, moving to the next public host when one refuses."""
    global _esplora_base
    order = [_esplora_base, *[base for base in _ESPLORA_BASES if base != _esplora_base]]
    errors: list[BaseException] = []
    for base in order:
        url = f"{base}{path}"
        if not _host_available(url):
            continue
        try:
            payload = _http_get_json(url, timeout=timeout)
        except requests.RequestException as exc:
            errors.append(exc)
            if _is_rate_limited(exc):
                _mark_host_down(url, 90.0)
            continue
        _esplora_base = base
        return payload
    if errors and all(_is_rate_limited(exc) for exc in errors):
        raise RuntimeError("Mempool hosts are pausing requests. The list will retry.")
    if errors:
        raise errors[-1]
    raise RuntimeError("No mempool host is reachable.")


def _esplora_txids() -> list[str]:
    """One request for the current mempool membership."""
    payload = _esplora_get("/mempool/txids", timeout=25)
    if not isinstance(payload, list) or not payload:
        raise RuntimeError("The mempool host did not return the current transaction list.")
    return [str(txid) for txid in payload if txid]


def _download_esplora_bodies(txids: list[str], timeout: float) -> list[dict]:
    """Fetch Blockstream transaction bodies slowly enough to avoid a rate-limit ban."""
    _download_esplora_bodies.rate_limited = False
    if timeout <= 0 or not txids:
        return []
    deadline = time.monotonic() + timeout
    rows: list[dict] = []
    for txid in txids:
        if time.monotonic() >= deadline:
            break
        try:
            rows.append(_enrich_one_esplora(txid))
        except requests.RequestException as exc:
            if _is_rate_limited(exc):
                _download_esplora_bodies.rate_limited = True
                break
            continue
        time.sleep(0.12)
    return rows


def _enrich_one_esplora(txid: str) -> dict:
    details = _esplora_get(f"/tx/{txid}", timeout=8)
    if not isinstance(details, dict):
        raise requests.RequestException(f"Unexpected transaction payload for {txid}")
    return _enrich_transaction_from_details(txid, details)


def _enrich_transaction_from_details(txid: str, details: dict) -> dict:
    fee = details.get("fee", 0)
    annotation = _vsize_annotation(api_vsize=details.get("vsize"), api_weight=details.get("weight"))
    vsize = details.get("vsize") or details.get("size", 0)
    weight = details.get("weight") or (vsize * 4 if vsize else 0)
    size = details.get("size") or vsize
    fee_rate = fee / vsize if vsize else 0.0
    if not annotation["vsize_reliable"]:
        annotation["fee_rate_basis"] = "sat_per_serialized_byte"
    row = {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee_rate,
        "size": size,
        "vsize": vsize,
        "weight": weight,
        "value": 0,
        **annotation,
    }
    refs = input_refs_from_source(details)
    if refs is not None:
        row["input_refs"] = refs
    return row


LIVE_FEED_TARGET = 50_000
LIVE_COUNT_BASELINE = 50_000
# Render's free instance has 512 MB. The saved 50k snapshot plus a full live
# pool does not fit, so a hosted process keeps a smaller working set.
HOSTED_FEED_CAP = 4_000


def _hosted_feed_cap() -> int | None:
    if os.environ.get("RENDER") == "true" or os.environ.get("BLOCKCHAIN_AI_LOW_MEMORY") == "1":
        return HOSTED_FEED_CAP
    return None


class LiveFeed:
    """Background download of the current Blockstream mempool."""

    def __init__(self, target: int = LIVE_FEED_TARGET) -> None:
        self.target = int(target)
        self.state = "loading"
        self.provider_count = 0
        self.rows: list[dict] = []
        self.membership: set[str] = set()
        self.error: str | None = None
        self.note: str | None = None
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.token = time.time_ns()
        self.snapshot_count = LIVE_COUNT_BASELINE
        self.origin_count: int | None = None
        self._snapshot_flushed = 0

    def public(self, preview: int = 40) -> dict[str, Any]:
        with self.lock:
            rows = [row for row in self.rows if _row_is_priced(row)]
        shown = []
        for row in rows[:preview]:
            shown.append({
                "txid": str(row.get("txid") or ""),
                "fee": float(row["fee"]),
                "vsize": float(row.get("vsize_vb") or row.get("vsize")),
            })
        return {
            "state": self.state,
            "loaded": len(rows),
            "target": self.target,
            "provider_count": self.provider_count,
            "snapshot_count": self.snapshot_count,
            "note": self.note,
            "error": self.error,
            "token": self.token,
            "transactions": shown,
        }


_live_feed: LiveFeed | None = None
_live_feed_guard = threading.Lock()
SNAPSHOT_PATH = Path(__file__).resolve().parent / "datasets" / "live_mempool_50k" / "snapshot.parquet"
BASELINE_PATH = SNAPSHOT_PATH.with_name("baseline.json")


def running_count(real_count: int, origin: int | None) -> int:
    """50,000 is the opening count. Real transactions after that opening set raise it."""
    if origin is None:
        return LIVE_COUNT_BASELINE
    return LIVE_COUNT_BASELINE + max(0, int(real_count) - int(origin))


def _read_origin() -> int | None:
    if not BASELINE_PATH.is_file():
        return None
    try:
        loaded = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = loaded.get("origin_count") if isinstance(loaded, dict) else None
    return int(value) if isinstance(value, int) and value > 0 else None


def _write_origin(origin: int) -> None:
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(json.dumps({"origin_count": int(origin), "baseline": LIVE_COUNT_BASELINE}), encoding="utf-8")


def _is_snapshot_row(row: dict) -> bool:
    """A saved mempool transaction has a real id, a fee, a virtual size, and its inputs."""
    txid = str(row.get("txid") or "")
    if len(txid) != 64:
        return False
    return _row_has_body(row) and _row_is_priced(row)


def snapshot_count_on_disk() -> int:
    if not SNAPSHOT_PATH.is_file():
        return 0
    try:
        frame = pd.read_parquet(SNAPSHOT_PATH, columns=["txid"])
    except Exception:
        return 0
    return int(len(frame))


def load_mempool_snapshot_rows() -> list[dict]:
    """Reload the saved mempool snapshot. Missing file means the snapshot has not been filled yet."""
    if not SNAPSHOT_PATH.is_file():
        return []
    frame = pd.read_parquet(SNAPSHOT_PATH)
    rows: list[dict] = []
    for record in frame.to_dict(orient="records"):
        txid = str(record.get("txid") or "")
        if len(txid) != 64:
            continue
        try:
            refs = json.loads(record.get("input_refs_json") or "[]")
        except (TypeError, json.JSONDecodeError):
            refs = []
        row: dict[str, Any] = {"txid": txid}
        if isinstance(refs, list) and refs:
            try:
                fee = float(record.get("fee"))
                vsize = float(record.get("vsize_vb") or record.get("vsize"))
            except (TypeError, ValueError):
                fee = -1
                vsize = 0
            if fee >= 0 and vsize > 0:
                row.update({
                    "fee": fee,
                    "vsize": vsize,
                    "vsize_vb": vsize,
                    "vsize_reliable": True,
                    "size": float(record.get("size") or vsize),
                    "weight": float(record.get("weight") or vsize * 4),
                    "fee_rate": fee / vsize,
                    "fee_rate_basis": "sat_per_vb",
                    "input_refs": refs,
                    "found_at": record.get("found_at") or "",
                })
        rows.append(row)
    return rows


def save_mempool_snapshot_rows(rows: list[dict]) -> int:
    """Store every real mempool transaction seen. There is no upper limit."""
    kept: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        txid = str(row.get("txid") or "")
        if len(txid) != 64 or txid in seen:
            continue
        seen.add(txid)
        kept.append(row)
    if not kept:
        return 0
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for row in kept:
        priced = _is_snapshot_row(row)
        records.append({
            "txid": str(row["txid"]),
            "fee": float(row["fee"]) if priced else None,
            "vsize": float(row["vsize_vb"]) if priced else None,
            "vsize_vb": float(row["vsize_vb"]) if priced else None,
            "vsize_reliable": bool(priced),
            "size": float(row.get("size") or row.get("vsize_vb") or 0) if priced else None,
            "weight": float(row.get("weight") or 0) if priced else None,
            "fee_rate": (float(row["fee"]) / float(row["vsize_vb"])) if priced else None,
            "input_refs_json": json.dumps(row["input_refs"]) if priced else "[]",
            "found_at": str(row.get("found_at") or ""),
        })
    frame = pd.DataFrame(records)
    temporary = SNAPSHOT_PATH.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, SNAPSHOT_PATH)
    return len(kept)


def _seed_feed_from_snapshot(feed: LiveFeed) -> int:
    rows = load_mempool_snapshot_rows()
    origin = _read_origin()
    with feed.lock:
        feed.rows = list(rows)
        feed.membership = {str(row["txid"]) for row in rows if row.get("txid")}
        feed.origin_count = origin
        feed._snapshot_flushed = len(feed.membership)
        feed.provider_count = max(feed.provider_count, len(feed.membership))
        feed.snapshot_count = running_count(len(feed.membership), origin)
    return len(rows)


def _update_running_count(feed: LiveFeed) -> int:
    with feed.lock:
        real_ids = {txid for txid in feed.membership if len(txid) == 64}
        real = len(real_ids)
        if feed.origin_count is None and real > 0:
            feed.origin_count = real
            _write_origin(real)
        feed.snapshot_count = running_count(real, feed.origin_count)
        return feed.snapshot_count


def _flush_feed_snapshot(feed: LiveFeed, *, force: bool = False) -> int:
    with feed.lock:
        rows = [row for row in feed.rows if len(str(row.get("txid") or "")) == 64]
        real = len({str(row.get("txid")) for row in rows})
    if not force and real - feed._snapshot_flushed < 100:
        _update_running_count(feed)
        return real
    if real == feed._snapshot_flushed and not force:
        return real
    saved = save_mempool_snapshot_rows(rows)
    feed._snapshot_flushed = saved
    return _update_running_count(feed)


def start_live_feed(target: int = LIVE_FEED_TARGET) -> dict[str, Any]:
    """Open at the 50,000 baseline and keep adding real mempool transactions until stopped."""
    global _live_feed
    cap = _hosted_feed_cap()
    if cap is not None:
        target = min(int(target), cap)
    with _live_feed_guard:
        if _live_feed is not None and _live_feed.state == "loading" and _live_feed.thread is not None and _live_feed.thread.is_alive():
            return _live_feed.public()
        feed = LiveFeed(target)
        _live_feed = feed
        if cap is None:
            _seed_feed_from_snapshot(feed)
        feed.state = "loading"
        feed.thread = threading.Thread(target=_fill_live_feed, args=(feed,), name="live-mempool-feed", daemon=True)
        feed.thread.start()
        return feed.public()


def resume_live_feed() -> dict[str, Any]:
    """Keep the transactions already shown and continue adding new ones."""
    global _live_feed
    with _live_feed_guard:
        feed = _live_feed
        if feed is None:
            cap = _hosted_feed_cap()
            feed = LiveFeed(cap if cap is not None else LIVE_FEED_TARGET)
            _live_feed = feed
            if cap is None:
                _seed_feed_from_snapshot(feed)
        elif feed.state == "loading" and feed.thread is not None and feed.thread.is_alive():
            return feed.public()
        feed.stop.clear()
        feed.state = "loading"
        feed.error = None
        feed.thread = threading.Thread(target=_fill_live_feed, args=(feed,), name="live-mempool-feed", daemon=True)
        feed.thread.start()
        return feed.public()


def live_feed_progress() -> dict[str, Any]:
    with _live_feed_guard:
        feed = _live_feed
    if feed is None:
        return {
            "state": "idle",
            "loaded": 0,
            "target": LIVE_FEED_TARGET,
            "provider_count": 0,
            "snapshot_count": snapshot_count_on_disk(),
            "note": None,
            "error": None,
            "token": None,
            "transactions": [],
        }
    return feed.public()


def cancel_live_feed(token: int | None = None) -> dict[str, Any]:
    with _live_feed_guard:
        feed = _live_feed
    if feed is None:
        return live_feed_progress()
    if token is not None and feed.token != token:
        return feed.public()
    feed.stop.set()
    if feed.thread is not None and feed.thread is not threading.current_thread():
        feed.thread.join(timeout=2)
    if feed.state == "loading":
        feed.state = "stopped"
    return feed.public()


def _priced_builder_frame(rows: list[dict], membership: set[str] | None = None) -> pd.DataFrame:
    """Priced mempool rows. Parents outside the live pool are marked confirmed.

    The Miner fill uses every row. The AI builder keeps only rows whose parents
    are either in this frame or already marked confirmed.
    """
    now = datetime.now(timezone.utc)
    member_set = set(membership or ())
    cleaned: list[dict] = []
    for row in rows:
        if not _row_is_priced(row):
            continue
        try:
            fee = float(row.get("fee"))
            vsize = float(row.get("vsize_vb") or row.get("vsize"))
        except (TypeError, ValueError):
            continue
        if fee <= 0 or vsize <= 0:
            continue
        kept = {
            "txid": str(row.get("txid") or ""),
            "fee": fee,
            "size": vsize,
            "vsize": vsize,
            "vsize_vb": vsize,
            "vsize_reliable": True,
            "weight": float(row.get("weight") or vsize * 4),
            "fee_rate": fee / vsize,
            "fee_rate_basis": "sat_per_vb",
            "found_at": row.get("found_at") or now,
        }
        refs = row.get("input_refs")
        if isinstance(refs, list) and refs and refs != [{"kind": "unresolved"}]:
            kept["input_refs"] = [dict(ref) if isinstance(ref, dict) else ref for ref in refs]
        cleaned.append(kept)
    present = {str(row["txid"]) for row in cleaned}
    for kept in cleaned:
        refs = kept.get("input_refs")
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if not isinstance(ref, dict) or ref.get("kind") != "parent":
                continue
            parent = str(ref.get("txid") or "")
            if parent and parent not in present and parent not in member_set:
                ref["confirmed"] = True
    if not cleaned:
        return pd.DataFrame()
    return pd.DataFrame(cleaned)


def stop_live_feed_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stop the download and return every priced transaction for the two builders."""
    with _live_feed_guard:
        feed = _live_feed
    if feed is None or feed.state == "idle":
        raise RuntimeError("The live mempool is not loading.")
    feed.stop.set()
    if feed.thread is not None and feed.thread is not threading.current_thread():
        feed.thread.join(timeout=3)
    still_loading = feed.state == "loading"
    if still_loading:
        feed.state = "stopped"
        try:
            _install_projected_rows(feed, _load_projected_mempool_rows())
        except Exception:
            pass
        try:
            _enrich_top_fee_bodies(feed)
            _backfill_parents(feed)
        except Exception:
            pass
        _flush_feed_snapshot(feed, force=True)
    with feed.lock:
        rows = list(feed.rows)
        membership = set(feed.membership)
        provider_count = feed.provider_count
    priced = sum(1 for row in rows if _row_is_priced(row))
    frame = _priced_builder_frame(rows, membership)
    if frame.empty:
        raise RuntimeError(
            f"The live load has {len(rows)} transactions, and none yet has a fee and virtual size. Let it load longer."
        )
    meta = {
        "provider_count": provider_count,
        "downloaded_bodies": priced,
        "loaded": int(len(frame)),
        "snapshot_count": int(feed.snapshot_count),
        "target": feed.target,
        "rate_limited": False,
        "source": "https://blockstream.info/api/mempool/txids",
    }
    return frame, meta


def _row_has_body(row: dict) -> bool:
    return isinstance(row.get("input_refs"), list) and bool(row.get("input_refs"))


def _row_is_priced(row: dict) -> bool:
    """A listed transaction must already have its downloaded fee and virtual size."""
    if row.get("input_refs") == [{"kind": "unresolved"}]:
        return False
    if not row.get("vsize_reliable"):
        return False
    try:
        fee = float(row.get("fee"))
        vsize = float(row.get("vsize_vb") or row.get("vsize"))
    except (TypeError, ValueError):
        return False
    return fee >= 0 and vsize > 0


def _merge_membership(feed: LiveFeed, membership: list[str]) -> int:
    added = 0
    cap = _hosted_feed_cap()
    with feed.lock:
        have = {str(row.get("txid")) for row in feed.rows}
        for txid in membership:
            feed.membership.add(txid)
            if cap is not None and len(feed.rows) >= cap:
                continue
            if txid not in have:
                feed.rows.append({"txid": txid})
                have.add(txid)
                added += 1
        feed.provider_count = len(membership)
    return added


def _fee_rate_of(row: dict) -> float:
    try:
        return float(row.get("fee") or 0) / float(row.get("vsize_vb") or row.get("vsize") or 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _store_enriched_body(feed: LiveFeed, txid: str, body: dict) -> None:
    with feed.lock:
        for index, row in enumerate(feed.rows):
            if str(row.get("txid")) == txid:
                feed.rows[index] = body
                feed.membership.add(txid)
                return
        feed.rows.append(body)
        feed.membership.add(txid)


def _top_block_missing_bodies(feed: LiveFeed, block_limit: float = 1_400_000) -> list[str]:
    """Missing input lists among the transactions that fill one block by fee rate."""
    with feed.lock:
        priced = [row for row in feed.rows if _row_is_priced(row) and len(str(row.get("txid") or "")) == 64]
    priced.sort(key=_fee_rate_of, reverse=True)
    missing: list[str] = []
    filled = 0.0
    for row in priced:
        if filled >= block_limit:
            break
        try:
            filled += float(row.get("vsize_vb") or row.get("vsize") or 0)
        except (TypeError, ValueError):
            continue
        if _row_has_body(row) or row.get("body_failed"):
            continue
        missing.append(str(row.get("txid")))
    return missing


def _enrich_top_fee_bodies(feed: LiveFeed, limit: int = 3600) -> int:
    """Download input lists for the highest-fee transactions before the AI build.

    A fee from the projected-block feed is real, but the dependency builder
    cannot use it until the input list is downloaded. Parents still in the
    mempool are fetched afterward by the parent backfill.
    """
    fetched = 0
    while fetched < limit:
        pending = _top_block_missing_bodies(feed)
        if not pending:
            break
        batch = pending[: min(16, limit - fetched)]
        rate_limited = False
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = {pool.submit(_enrich_one_esplora, txid): txid for txid in batch}
            for future in as_completed(futures):
                txid = futures[future]
                fetched += 1
                try:
                    body = future.result()
                except requests.RequestException as exc:
                    if _is_rate_limited(exc):
                        rate_limited = True
                        continue
                    with feed.lock:
                        for row in feed.rows:
                            if str(row.get("txid")) == txid and not _row_has_body(row):
                                row["body_failed"] = True
                                break
                    continue
                _store_enriched_body(feed, txid, body)
        if rate_limited:
            break
    return fetched


def _missing_in_pool_parents(feed: LiveFeed) -> list[str]:
    """In-pool parents that still have no body, highest child fee-rate first."""
    with feed.lock:
        by_id = {str(row.get("txid")): row for row in feed.rows}
        rank: dict[str, float] = {}
        for row in feed.rows:
            if not _row_has_body(row):
                continue
            try:
                rate = _fee_rate_of(row)
            except (TypeError, ValueError, ZeroDivisionError):
                rate = 0.0
            for ref in row.get("input_refs") or []:
                if not isinstance(ref, dict) or ref.get("kind") != "parent":
                    continue
                parent = str(ref.get("txid") or "")
                if parent in feed.membership and not _row_has_body(by_id.get(parent, {})):
                    rank[parent] = max(rank.get(parent, 0.0), rate)
    return [txid for txid, _rate in sorted(rank.items(), key=lambda item: item[1], reverse=True)]


def _closed_vsize(feed: LiveFeed) -> float:
    with feed.lock:
        rows = list(feed.rows)
        membership = set(feed.membership)
    by_id = {str(row.get("txid")): row for row in rows if row.get("txid")}
    frame = _close_downloaded_rows(by_id, membership)
    if frame.empty or "vsize_vb" not in frame.columns:
        return 0.0
    return float(frame["vsize_vb"].sum())


def _backfill_parents(feed: LiveFeed, limit: int = 2400) -> None:
    """Download in-pool parents until the buildable set is larger than one block."""
    fetched = 0
    block_limit = 1_000_000
    for _round in range(8):
        if fetched >= limit or _closed_vsize(feed) > block_limit * 1.5:
            break
        pending = _missing_in_pool_parents(feed)
        if not pending:
            break
        batch = pending[: min(16, limit - fetched)]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = {pool.submit(_enrich_one_esplora, txid): txid for txid in batch}
            for future in as_completed(futures):
                parent = futures[future]
                fetched += 1
                try:
                    body = future.result()
                except requests.RequestException:
                    continue
                with feed.lock:
                    replaced = False
                    for index, row in enumerate(feed.rows):
                        if str(row.get("txid")) == parent:
                            feed.rows[index] = body
                            replaced = True
                            break
                    if not replaced:
                        feed.rows.append(body)
                    feed.membership.add(parent)


def _row_from_projected_item(item: object) -> dict | None:
    """One compact mempool-block entry: txid, fee, virtual size, then host fields."""
    if not isinstance(item, list) or len(item) < 3:
        return None
    txid = str(item[0] or "")
    if len(txid) != 64:
        return None
    try:
        fee = float(item[1])
        vsize = float(item[2])
    except (TypeError, ValueError):
        return None
    if fee < 0 or vsize <= 0:
        return None
    return {
        "txid": txid,
        "fee": fee,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "size": vsize,
        "weight": int(vsize * 4),
        "fee_rate": fee / vsize,
        "fee_rate_basis": "sat_per_vb",
    }


def _install_projected_rows(feed: LiveFeed, rows: list[dict]) -> int:
    """Add host fee rows without replacing a transaction that already has a body."""
    added = 0
    cap = _hosted_feed_cap()
    with feed.lock:
        index_by_id = {str(row.get("txid")): index for index, row in enumerate(feed.rows) if row.get("txid")}
        for row in rows:
            txid = str(row["txid"])
            feed.membership.add(txid)
            current_index = index_by_id.get(txid)
            if current_index is None and cap is not None and len(feed.rows) >= cap:
                continue
            if current_index is None:
                feed.rows.append(row)
                index_by_id[txid] = len(feed.rows) - 1
                added += 1
                continue
            if not _row_has_body(feed.rows[current_index]):
                feed.rows[current_index] = row
        if feed.provider_count < len(feed.membership):
            feed.provider_count = len(feed.membership)
    return added


_PROJECTED_WS = (
    "wss://mempool.bullbitcoin.com/api/v1/ws",
    "wss://mempool.bitcoin.nl/api/v1/ws",
    "wss://btcscan.org/api/v1/ws",
)


def _projected_rows_from_socket(url: str) -> list[dict]:
    import json
    import websocket

    ws = websocket.create_connection(url, timeout=15)
    ws.settimeout(12)
    try:
        ws.send(json.dumps({"action": "init"}))
        block_count = 0
        for _ in range(8):
            data = json.loads(ws.recv())
            blocks = data.get("mempool-blocks") if isinstance(data, dict) else None
            if isinstance(blocks, list) and blocks:
                block_count = len(blocks)
                break
        rows: list[dict] = []
        seen: set[str] = set()
        for index in range(block_count):
            ws.send(json.dumps({"track-mempool-block": index}))
            for _ in range(12):
                data = json.loads(ws.recv())
                projected = data.get("projected-block-transactions") if isinstance(data, dict) else None
                if not isinstance(projected, dict) or projected.get("index") != index:
                    continue
                items = projected.get("blockTransactions")
                if not isinstance(items, list):
                    break
                for item in items:
                    row = _row_from_projected_item(item)
                    if row is None or row["txid"] in seen:
                        continue
                    seen.add(row["txid"])
                    rows.append(row)
                break
        return rows
    finally:
        ws.close()


def _load_projected_mempool_rows() -> list[dict]:
    """Fees and sizes the mempool host already publishes for its projected blocks."""
    last_error: Exception | None = None
    for url in _PROJECTED_WS:
        try:
            return _projected_rows_from_socket(url)
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return []


def _pending_unpriced(feed: LiveFeed, limit: int = 8) -> list[tuple[int, str]]:
    with feed.lock:
        pending: list[tuple[float, int, str]] = []
        for index, row in enumerate(feed.rows):
            if _is_snapshot_row(row) or row.get("body_failed") or row.get("input_refs") == [{"kind": "unresolved"}]:
                continue
            txid = str(row.get("txid") or "")
            if not txid:
                continue
            rate = _fee_rate_of(row) if _row_is_priced(row) else -1.0
            pending.append((rate, index, txid))
        pending.sort(key=lambda item: item[0], reverse=True)
        return [(index, txid) for _rate, index, txid in pending[:limit]]


def _fill_live_feed(feed: LiveFeed) -> None:
    """Open on the host's current pool, then keep adding real fees until stopped."""
    projected_box: dict[str, list[dict] | None] = {"rows": None}

    def pull_projected() -> None:
        try:
            projected_box["rows"] = _load_projected_mempool_rows()
        except Exception:
            projected_box["rows"] = []

    threading.Thread(target=pull_projected, name="live-projected-fees", daemon=True).start()
    applied_projected = False
    try:
        feed.state = "loading"
        while not feed.stop.is_set():
            try:
                membership = _esplora_txids()
            except RuntimeError as exc:
                feed.note = str(exc)
                if feed.stop.wait(8):
                    break
                continue
            except requests.RequestException as exc:
                feed.note = f"The mempool host did not answer: {exc}"
                if feed.stop.wait(8):
                    break
                continue
            if not membership:
                feed.note = "The mempool host returned an empty list. Retrying."
                if feed.stop.wait(8):
                    break
                continue
            added = _merge_membership(feed, membership)
            _update_running_count(feed)
            if not applied_projected and projected_box["rows"] is not None:
                _install_projected_rows(feed, projected_box["rows"])
                applied_projected = True
            feed.note = None if added or feed.rows else "Watching for new transactions."
            pending = _pending_unpriced(feed, 12)
            if not pending:
                feed.note = f"{feed.provider_count:,} transactions are open. Watching for new ones."
                if feed.stop.wait(5):
                    break
                continue
            rate_limited = False
            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                futures = {pool.submit(_enrich_one_esplora, txid): (index, txid) for index, txid in pending}
                for future in as_completed(futures):
                    index, txid = futures[future]
                    try:
                        body = future.result()
                    except requests.RequestException as exc:
                        if _is_rate_limited(exc):
                            rate_limited = True
                            continue
                        with feed.lock:
                            if index < len(feed.rows) and str(feed.rows[index].get("txid")) == txid and not _is_snapshot_row(feed.rows[index]):
                                if _row_is_priced(feed.rows[index]):
                                    feed.rows[index]["body_failed"] = True
                                else:
                                    feed.rows[index] = {"txid": txid, "input_refs": [{"kind": "unresolved"}]}
                        continue
                    with feed.lock:
                        if index < len(feed.rows) and str(feed.rows[index].get("txid")) == txid:
                            feed.rows[index] = body
            if rate_limited:
                feed.note = "A mempool host is pausing requests. The list stays on screen."
                if feed.stop.wait(2):
                    break
            saved = _flush_feed_snapshot(feed)
            feed.note = f"{feed.snapshot_count:,} and still adding real mempool transactions."
            if saved < 0:
                break
            if feed.stop.is_set():
                break
        _flush_feed_snapshot(feed, force=True)
        feed.state = "stopped"
    except Exception as exc:
        feed.error = str(exc)
        feed.state = "error"


def _close_downloaded_rows(by_id: dict[str, dict], member_set: set[str]) -> pd.DataFrame:
    """Keep rows whose in-pool parents were downloaded."""
    now = datetime.now(timezone.utc)
    cleaned: list[dict] = []
    for row in by_id.values():
        refs = row.get("input_refs")
        if not isinstance(refs, list) or not refs:
            continue
        new_refs: list[dict] = []
        parents_in_pool: list[str] = []
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            if ref.get("kind") != "parent":
                new_refs.append(ref)
                continue
            parent = str(ref.get("txid") or "")
            copied = dict(ref)
            if parent in member_set:
                parents_in_pool.append(parent)
            else:
                copied["confirmed"] = True
            new_refs.append(copied)
        if any(parent not in by_id for parent in parents_in_pool):
            continue
        if not row.get("vsize_reliable"):
            continue
        try:
            fee = float(row.get("fee"))
            vsize = float(row.get("vsize_vb") or row.get("vsize"))
        except (TypeError, ValueError):
            continue
        if fee <= 0 or vsize <= 0:
            continue
        kept = dict(row)
        kept["input_refs"] = new_refs
        kept["fee"] = fee
        kept["size"] = vsize
        kept["vsize"] = vsize
        kept["vsize_vb"] = vsize
        kept["vsize_reliable"] = True
        kept["fee_rate"] = fee / vsize
        kept["found_at"] = now
        cleaned.append(kept)
    stable = False
    while not stable:
        stable = True
        present = {str(row["txid"]) for row in cleaned}
        kept_rows = []
        for row in cleaned:
            parents = {
                str(ref["txid"])
                for ref in row["input_refs"]
                if isinstance(ref, dict) and ref.get("kind") == "parent" and ref.get("confirmed") is not True
            }
            if parents.issubset(present):
                kept_rows.append(row)
            else:
                stable = False
        cleaned = kept_rows
    if not cleaned:
        return pd.DataFrame()
    return pd.DataFrame(cleaned)


def capture_current_esplora_frame(*, body_cap: int = 80, parent_extra: int = 80) -> tuple[pd.DataFrame, dict]:
    """Download the current Esplora mempool for the Miner and AI builders.

    The transaction-id list is the provider's current pool. Transaction bodies
    are capped so one page load does not request every mempool entry. A child
    is kept only when every in-pool parent was also downloaded. Confirmed
    parents are outside that list and are not treated as missing mempool links.
    """
    membership = _esplora_txids()
    if not membership:
        raise RuntimeError("Blockstream did not return the current mempool transaction list.")
    member_set = set(membership)
    deadline = time.monotonic() + 70

    def fetch_bounded(txids: list[str]) -> list[dict]:
        return _download_esplora_bodies(txids, deadline - time.monotonic())

    fetched = fetch_bounded(membership[:body_cap])
    by_id = {str(row.get("txid")): row for row in fetched if row.get("txid")}
    extra_budget = parent_extra
    for _round in range(4):
        if extra_budget <= 0 or time.monotonic() >= deadline:
            break
        missing_parents: list[str] = []
        for row in by_id.values():
            for ref in row.get("input_refs") or []:
                if not isinstance(ref, dict) or ref.get("kind") != "parent":
                    continue
                parent = str(ref.get("txid") or "")
                if parent in member_set and parent not in by_id:
                    missing_parents.append(parent)
        extra = list(dict.fromkeys(missing_parents))[:extra_budget]
        if not extra:
            break
        extra_budget -= len(extra)
        for row in fetch_bounded(extra):
            if row.get("txid"):
                by_id[str(row["txid"])] = row

    frame = _close_downloaded_rows(by_id, member_set)
    if frame.empty:
        raise RuntimeError(
            "The live mempool responded, but no downloaded transaction had a fee, virtual size, and its in-pool parents."
        )
    meta = {
        "provider_count": len(membership),
        "downloaded_bodies": len(by_id),
        "loaded": len(frame),
        "rate_limited": bool(getattr(_download_esplora_bodies, "rate_limited", False)),
        "source": "https://blockstream.info/api/mempool/txids",
    }
    return frame, meta
