"""Live Bitcoin mempool ingestion via mempool.space REST API."""

from __future__ import annotations

import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Generator, Iterable, Optional, Set

import pandas as pd
import requests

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
    MIN_REALISTIC_POOL_SIZE,
)

LIVE_MEMPOOL_STATS_CACHE_SECONDS = 2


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


def _get_json(path: str, params: Optional[dict] = None, timeout: int = 20) -> object:
    url = f"{MEMPOOL_API_BASE}{path}"
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_mempool_stats() -> dict:
    """Fetch aggregate mempool backlog statistics."""
    stats = _get_json("/mempool")
    return {
        "count": stats.get("count", 0),
        "vsize": stats.get("vsize", 0),
        "total_fee": stats.get("total_fee", 0),
        "fee_histogram": stats.get("fee_histogram", []),
    }


def _get_mempool_txid_list(state: RollingMempoolState) -> list[str]:
    """Cached full mempool txid list (refreshed periodically, not every poll)."""
    now = time.time()
    if state._txid_cache and (now - state._txid_cache_ts) < LIVE_TXID_CACHE_SECONDS:
        return state._txid_cache

    payload = _get_json("/mempool/txids")
    if isinstance(payload, list):
        state._txid_cache = [str(t) for t in payload]
    else:
        state._txid_cache = []
    state._txid_cache_ts = now
    return state._txid_cache


def _fetch_transaction_times(txids: Iterable[str]) -> dict[str, datetime]:
    """Map txids to first-seen mempool timestamps."""
    txid_list = list(txids)
    if not txid_list:
        return {}

    params = [("txId[]", txid) for txid in txid_list]
    response = requests.get(
        f"{MEMPOOL_API_BASE}/v1/transaction-times",
        params=params,
        timeout=20,
    )
    response.raise_for_status()
    timestamps = response.json()

    found_at_map: dict[str, datetime] = {}
    for txid, ts in zip(txid_list, timestamps):
        if ts and ts > 0:
            found_at_map[txid] = datetime.fromtimestamp(ts, tz=timezone.utc)
    return found_at_map


def _enrich_transaction(txid: str, summary: dict) -> dict:
    """Fetch full transaction details when weight/size are missing."""
    details = _get_json(f"/tx/{txid}")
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

    workers = max(1, min(max_workers, len(txids)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, txid) for txid in txids]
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
