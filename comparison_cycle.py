"""One automatic comparison cycle over a single local mempool snapshot.

The cycle reuses the existing miner, AI, and optimizer functions. It does not
start mempool polling and it does not retrain models.
"""

from __future__ import annotations

import copy
import logging
import math
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from config import (
    LIVE_CYCLE_BLOCK_LIMIT,
    LIVE_CYCLE_HISTORY_LIMIT,
    LIVE_CYCLE_INTERVAL_SECONDS,
)
from block_builder import calculate_block_size
from snapshot_contract import dependency_report, detach_frame, schema_report
from metrics import (
    calculate_miner_incentive,
    calculate_total_fee_satoshis,
    summarize_block,
)

logger = logging.getLogger(__name__)

# Shared with the preview scorer so model.predict is not called concurrently.
MODEL_INFERENCE_LOCK = threading.Lock()

STAGE_ORDER = (
    "capture_snapshot",
    "prepare_features",
    "run_inference",
    "build_miner",
    "build_ai",
    "build_optimized",
    "publish_metrics",
)

POLICY = {
    "ai": (
        "build_ai_block, the same function the manual API uses. "
        "No economic-fallback block and no miner-seed replacement."
    ),
    "optimized": (
        "optimize_miner_with_ranker with removal_rate=0.10. "
        "No multi-rate search and no rollback that substitutes the miner block."
    ),
    "differs_from_streamlit": True,
    "streamlit_note": (
        "The Streamlit console can shrink the byte budget when the whole pool fits "
        "in one block, replace a weak AI block, and roll an optimizer result back "
        "to the miner block. This live cycle does not do those things."
    ),
    "capacity_shrink": False,
}

STALE_POOL_NOTE = (
    "This is a local rolling subset, not a complete or authoritative Bitcoin mempool. "
    "The existing feeds do not provide a reliable set of confirmed or evicted transactions, "
    "so this cycle does not delete rows on that basis. The snapshot may contain transactions "
    "that have already been confirmed or dropped."
)

VB_NOTE = (
    "Capacity sums virtual size in vbytes. Virtual size comes from a source vsize field "
    "or from ceil(weight/4) when the source provided consensus weight. "
    "A candidate inside the 1,000,000 vB prototype budget is not a consensus-valid Bitcoin block."
)

LEGACY_NOTE = (
    "Not every transaction in this snapshot has a reliable virtual size. "
    "Utilization therefore uses the existing size column and is labeled legacy_size. "
    "That column mixes virtual size and serialized size across data sources. "
    "Fitting the prototype limit does not make the candidate a consensus-valid Bitcoin block."
)


class CycleControlError(RuntimeError):
    """Invalid start, pause, resume, or stop transition."""


def json_safe(value: Any) -> Any:
    """Convert numpy and pandas values into JSON-serializable objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, set):
        return [json_safe(item) for item in sorted(value)]
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (ValueError, AttributeError):
            pass
    return str(value)


def tx_id_set(df: Optional[pd.DataFrame]) -> set[str]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "txid" not in df.columns:
        return set()
    return set(df["txid"].astype(str))


def jaccard(left: set[str], right: set[str]) -> float:
    """Intersection over union. Two empty sets are identical, so the result is 1."""
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def fee_rate_unit(df: pd.DataFrame, normalized_to_sat_per_vb: bool) -> str:
    if normalized_to_sat_per_vb:
        return "sat/vB"
    if df is None or df.empty or "fee_rate_basis" not in df.columns:
        return "source fee_rate (unit not uniform)"
    bases = {str(value) for value in df["fee_rate_basis"].dropna().unique()}
    if bases == {"sat_per_vb"}:
        return "sat/vB"
    if bases == {"sat_per_serialized_byte"}:
        return "sat/serialized-byte"
    return "source fee_rate (mixed denominators)"


def resolve_capacity(df: pd.DataFrame, limit: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Choose one capacity column for every builder in a cycle.

    Virtual size is used only when every row is explicitly marked reliable.
    Otherwise the existing ``size`` column is kept and named ``legacy_size``.
    """
    work = df.copy()
    reliable = False
    if len(work) and "vsize_reliable" in work.columns and "vsize_vb" in work.columns:
        flags = work["vsize_reliable"].fillna(False).astype(bool)
        virtual = pd.to_numeric(work["vsize_vb"], errors="coerce")
        if bool(flags.all()) and bool(virtual.notna().all()) and bool((virtual > 0).all()):
            work["vsize_vb"] = virtual.astype(float)
            reliable = True

    if reliable:
        normalized = False
        if "fee" in work.columns:
            fees = pd.to_numeric(work["fee"], errors="coerce")
            if bool(fees.notna().all()) and bool((fees >= 0).all()):
                work["fee_rate_source"] = pd.to_numeric(work.get("fee_rate"), errors="coerce")
                work["fee_rate"] = fees.to_numpy(dtype=float) / work["vsize_vb"].to_numpy(dtype=float)
                work["fee_rate_basis"] = "sat_per_vb"
                normalized = True
        return work, {
            "column": "vsize_vb",
            "unit": "vB",
            "limit": int(limit),
            "fee_rate_normalized_to_sat_per_vb": normalized,
            "note": VB_NOTE,
        }

    if "size" not in work.columns:
        raise ValueError("Snapshot has no size column, so legacy capacity cannot be measured.")
    return work, {
        "column": "size",
        "unit": "legacy_size",
        "limit": int(limit),
        "fee_rate_normalized_to_sat_per_vb": False,
        "note": LEGACY_NOTE,
    }


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _stage_record(
    name: str,
    status: str,
    started_at: Optional[datetime],
    finished_at: Optional[datetime],
    duration_seconds: Optional[float],
    error: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "started_at": None if started_at is None else started_at.isoformat(),
        "finished_at": None if finished_at is None else finished_at.isoformat(),
        "duration_seconds": duration_seconds,
        "error": error,
    }


class ComparisonService:
    """Runs Miner, AI, and Optimized builds on one snapshot at a time."""

    def __init__(
        self,
        *,
        raw_snapshot: Callable[[], pd.DataFrame],
        network_stats: Callable[[], dict],
        prepare_features: Callable[[pd.DataFrame, datetime], pd.DataFrame],
        run_inference: Callable[[pd.DataFrame], pd.DataFrame],
        build_miner: Callable[[pd.DataFrame, int, str], pd.DataFrame],
        build_ai: Callable[[pd.DataFrame, int, str], pd.DataFrame],
        build_optimized: Callable[[pd.DataFrame, pd.DataFrame, int, str], pd.DataFrame],
        interval_seconds: float = LIVE_CYCLE_INTERVAL_SECONDS,
        history_limit: int = LIVE_CYCLE_HISTORY_LIMIT,
        block_limit: int = LIVE_CYCLE_BLOCK_LIMIT,
    ) -> None:
        self._raw_snapshot = raw_snapshot
        self._network_stats = network_stats
        self._prepare_features = prepare_features
        self._run_inference = run_inference
        self._build_miner = build_miner
        self._build_ai = build_ai
        self._build_optimized = build_optimized
        self._interval = float(interval_seconds)
        self._history_limit = max(1, int(history_limit))
        self._block_limit = int(block_limit)

        self._stop = threading.Event()
        self._pause = threading.Event()
        self._cycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

        self._control = "stopped"
        self._cycle_active = False
        self._current_stage: Optional[str] = None
        self._idle_reason: Optional[str] = None
        self._history: deque[dict[str, Any]] = deque(maxlen=self._history_limit)
        self._latest: Optional[dict[str, Any]] = None
        self._last_success: Optional[dict[str, Any]] = None
        self._snapshot_frames: deque[tuple[str, pd.DataFrame]] = deque(maxlen=2)
        self._active_snapshot: Optional[dict[str, Any]] = None
        self._running: Optional[dict[str, Any]] = None
        self._cycle_dependencies: dict[str, dict[str, Any]] = {}

    @property
    def worker_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict[str, Any]:
        with self._state_lock:
            latest = self._latest
            success = self._last_success
            return {
                "control": self._control,
                "interval_seconds": self._interval,
                "cycle_active": self._cycle_active,
                "current_stage": self._current_stage,
                "idle_reason": self._idle_reason,
                "latest_cycle_id": None if latest is None else latest.get("cycle_id"),
                "latest_status": None if latest is None else latest.get("status"),
                "latest_finished_at": None if latest is None else latest.get("finished_at"),
                "last_success_at": None if success is None else success.get("finished_at"),
                "last_success_cycle_id": None if success is None else success.get("cycle_id"),
                "worker_alive": self.worker_alive,
                "history_limit": self._history_limit,
                "block_limit": self._block_limit,
                "latest_snapshot_id": None if latest is None else latest.get("snapshot_id"),
                "latest_snapshot_at": None if latest is None else latest.get("snapshot_at"),
                "active_snapshot": copy.deepcopy(self._active_snapshot),
                "active_cycle": self._public_active_cycle(),
            }

    def start(self, interval_seconds: Optional[float] = None) -> dict[str, Any]:
        with self._state_lock:
            if interval_seconds is not None:
                self._interval = float(interval_seconds)
            self._stop.clear()
            self._pause.clear()
            self._control = "running"
            self._idle_reason = None
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop,
                    name="comparison-cycle",
                    daemon=False,
                )
                self._thread.start()
        return self.status()

    def ensure_running(self) -> dict[str, Any]:
        """Start the scheduler once. A live or paused worker is left as it is."""
        with self._state_lock:
            alive = self._thread is not None and self._thread.is_alive()
            if alive and self._control in {"running", "pausing", "paused"}:
                already = True
            else:
                already = False
        if already:
            return self.status()
        return self.start()

    def pause(self) -> dict[str, Any]:
        with self._state_lock:
            if self._control == "stopped" or not self.worker_alive:
                raise CycleControlError("Automatic construction is not running.")
            self._pause.set()
            if not self._cycle_active:
                self._control = "paused"
            else:
                self._control = "pausing"
        return self.status()

    def resume(self) -> dict[str, Any]:
        with self._state_lock:
            if self._control not in {"paused", "pausing"} or not self.worker_alive:
                raise CycleControlError("Automatic construction is not paused.")
            self._pause.clear()
            self._control = "running"
        return self.status()

    def stop(self, join_timeout: Optional[float] = None) -> dict[str, Any]:
        thread = self._thread
        self._stop.set()
        self._pause.clear()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=join_timeout)
        with self._state_lock:
            if thread is None or not thread.is_alive():
                self._control = "stopped"
                self._thread = None
            else:
                self._control = "stopping"
        return self.status()

    def run_cycle(self, frozen_frame: Optional[pd.DataFrame] = None) -> Optional[dict[str, Any]]:
        """Run one cycle. Returns None when another cycle already holds the lock."""
        if not self._cycle_lock.acquire(blocking=False):
            return None
        try:
            with self._state_lock:
                self._cycle_active = True
            try:
                return self._execute(frozen_frame)
            finally:
                with self._state_lock:
                    self._cycle_active = False
                    self._current_stage = None
                    self._active_snapshot = None
                    self._running = None
                    if self._pause.is_set() and not self._stop.is_set():
                        self._control = "paused"
                    elif self._stop.is_set():
                        self._control = "stopped"
                    elif self._control == "pausing":
                        self._control = "paused"
        finally:
            self._cycle_lock.release()

    def run_once(self) -> dict[str, Any]:
        """Capture one fresh snapshot without starting the repeating worker."""
        with self._state_lock:
            if self._cycle_active or self._control in {"running", "pausing", "stopping"}:
                raise CycleControlError("Automatic comparison is already running.")
            if self._control == "paused":
                raise CycleControlError("Automatic comparison is paused. Resume or stop before running one cycle.")
        was_stopped = self._stop.is_set()
        self._stop.clear()
        try:
            payload = self.run_cycle()
        finally:
            if was_stopped:
                self._stop.set()
        if payload is None:
            raise CycleControlError("Another cycle holds the snapshot lock.")
        return payload

    def rerun(self, snapshot_id: str) -> dict[str, Any]:
        """Repeat builders on a retained frozen copy. Does not read the live pool."""
        retained = self._retained_frame(snapshot_id)
        if retained is None:
            raise CycleControlError(
                f"Snapshot {snapshot_id} is not retained. Only the two most recent frozen copies are kept in memory."
            )
        with self._state_lock:
            if self._cycle_active or self._control in {"running", "pausing", "stopping"}:
                raise CycleControlError("Cannot rerun a snapshot while automatic comparison is running.")
        was_stopped = self._stop.is_set()
        self._stop.clear()
        try:
            payload = self.run_cycle(retained)
        finally:
            if was_stopped:
                self._stop.set()
        if payload is None:
            raise CycleControlError("Another cycle holds the snapshot lock.")
        return payload

    def _retained_frame(self, snapshot_id: str) -> Optional[pd.DataFrame]:
        for stored_id, frame in reversed(self._snapshot_frames):
            if stored_id == snapshot_id:
                return frame.copy(deep=True)
        return None

    def _remember_snapshot(self, snapshot_id: str, frame: pd.DataFrame) -> None:
        self._snapshot_frames.append((snapshot_id, frame.copy(deep=True)))

    def _set_active_snapshot(
        self,
        snapshot_id: str,
        captured_at: datetime,
        count: int,
        status: str,
        capacity: Optional[dict[str, Any]] = None,
        dependency_status: Optional[str] = None,
        schema_status: Optional[str] = None,
    ) -> None:
        with self._state_lock:
            previous = self._active_snapshot or {}
            self._active_snapshot = {
                "snapshot_id": snapshot_id,
                "snapshot_timestamp": captured_at.isoformat(),
                "transaction_count": int(count),
                "status": status,
                "capacity_limit": self._block_limit if capacity is None else capacity.get("limit"),
                "capacity_unit": None if capacity is None else capacity.get("unit"),
                "dependency_status": dependency_status if dependency_status is not None else previous.get("dependency_status"),
                "schema_status": schema_status if schema_status is not None else previous.get("schema_status"),
            }

    def latest_view(self) -> dict[str, Any]:
        with self._state_lock:
            latest = self._latest
            success = self._last_success
        if latest is None:
            showing = None
            stale = False
        elif latest.get("status") == "failed" and success is not None and success.get("cycle_id") != latest.get("cycle_id"):
            showing = success
            stale = True
        else:
            showing = latest
            stale = False
        return json_safe(
            {
                "showing": showing,
                "showing_is_stale": stale,
                "latest_cycle": None if showing is latest else latest,
                "last_success_at": None if success is None else success.get("finished_at"),
                "last_success_cycle_id": None if success is None else success.get("cycle_id"),
            }
        )

    def history(self) -> list[dict[str, Any]]:
        with self._state_lock:
            rows = list(self._history)
        summaries = [self._summary(row) for row in reversed(rows)]
        return json_safe(summaries)

    def get_cycle(self, cycle_id: str) -> Optional[dict[str, Any]]:
        with self._state_lock:
            for row in self._history:
                if row.get("cycle_id") == cycle_id:
                    return json_safe(copy.deepcopy(row))
            if self._last_success and self._last_success.get("cycle_id") == cycle_id:
                return json_safe(copy.deepcopy(self._last_success))
        return None

    def _summary(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "cycle_id": row.get("cycle_id"),
            "started_at": row.get("started_at"),
            "finished_at": row.get("finished_at"),
            "duration_seconds": row.get("duration_seconds"),
            "status": row.get("status"),
            "snapshot_count": row.get("snapshot_count"),
            "snapshot_at": row.get("snapshot_at"),
            "snapshot_id": row.get("snapshot_id"),
            "capacity_unit": (row.get("capacity") or {}).get("unit"),
            "capacity_limit": (row.get("capacity") or {}).get("limit"),
            "builder_status": {
                key: (item or {}).get("status")
                for key, item in (row.get("candidates") or {}).items()
            },
        }

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self._pause.is_set():
                with self._state_lock:
                    if not self._cycle_active:
                        self._control = "paused"
                self._stop.wait(0.1)
                continue
            started = time.monotonic()
            try:
                self.run_cycle()
            except Exception:
                logger.exception("comparison cycle failed")
            elapsed = time.monotonic() - started
            remaining = self._interval - elapsed
            if remaining > 0:
                self._wait(remaining)

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while not self._stop.is_set() and not self._pause.is_set():
            left = deadline - time.monotonic()
            if left <= 0:
                return
            self._stop.wait(min(0.1, left))

    def _set_stage(self, name: Optional[str]) -> None:
        with self._state_lock:
            self._current_stage = name

    def _publish_running(
        self,
        cycle_id: str,
        started_at: datetime,
        started_mono: float,
        stages: list[dict[str, Any]],
    ) -> None:
        with self._state_lock:
            self._running = {
                "cycle_id": cycle_id,
                "started_at": started_at.isoformat(),
                "started_mono": started_mono,
                "stages": copy.deepcopy(stages),
            }

    def _public_active_cycle(self) -> Optional[dict[str, Any]]:
        """Caller must hold ``_state_lock``. Completed stages come only from finish records."""
        running = self._running
        if not self._cycle_active or running is None:
            return None
        stages = copy.deepcopy(running["stages"])
        current = self._current_stage
        if current and not any(row.get("name") == current for row in stages):
            stages.append(
                {
                    "name": current,
                    "status": "in_progress",
                    "started_at": None,
                    "finished_at": None,
                    "duration_seconds": None,
                    "error": None,
                }
            )
        elapsed = time.perf_counter() - float(running["started_mono"])
        snapshot = copy.deepcopy(self._active_snapshot)
        return {
            "cycle_id": running["cycle_id"],
            "started_at": running["started_at"],
            "elapsed_seconds": elapsed,
            "current_stage": current,
            "stages": stages,
            "snapshot": snapshot,
        }

    def _execute(self, frozen_frame: Optional[pd.DataFrame] = None) -> Optional[dict[str, Any]]:
        cycle_id = uuid.uuid4().hex
        started_at = _utc_now()
        snapshot_id = uuid.uuid4().hex
        self._cycle_dependencies = {}
        started_mono = time.perf_counter()
        stages: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        candidates: dict[str, dict[str, Any]] = {}
        capacity: dict[str, Any] = {
            "column": "size",
            "unit": "legacy_size",
            "limit": self._block_limit,
            "fee_rate_normalized_to_sat_per_vb": False,
            "note": LEGACY_NOTE,
        }
        coverage: dict[str, Any] = {
            "source": "LiveMempoolHub local rolling pool",
            "complete_network_mempool": False,
            "stale_transaction_policy": STALE_POOL_NOTE,
            "network_mempool_count": None,
            "rows_captured": 0,
            "rows_excluded_as_invalid": 0,
            "rows_in_snapshot": 0,
            "snapshot_id": snapshot_id,
            "schema": {"status": "unavailable", "missing_critical": [], "columns": []},
            "dependency": {
                "status": "unavailable",
                "reason": "Snapshot capture did not finish.",
            },
        }
        frame: Optional[pd.DataFrame] = None
        miner_df: Optional[pd.DataFrame] = None
        self._publish_running(cycle_id, started_at, started_mono, stages)

        def finish_stage(
            name: str,
            status: str,
            started: Optional[datetime],
            t0: Optional[float],
            error: Optional[str] = None,
        ) -> None:
            duration = None if t0 is None else time.perf_counter() - t0
            stages.append(
                _stage_record(name, status, started, _utc_now() if started else None, duration, error)
            )
            if error:
                errors.append({"stage": name, "message": error})
            self._publish_running(cycle_id, started_at, started_mono, stages)

        def skip_remaining(reason: str) -> None:
            done = {row["name"] for row in stages}
            for name in STAGE_ORDER:
                if name not in done:
                    finish_stage(name, "skipped", None, None, reason)

        # 1. Capture
        self._set_stage("capture_snapshot")
        stage_started = _utc_now()
        t0 = time.perf_counter()
        try:
            if frozen_frame is not None:
                raw = detach_frame(frozen_frame)
                coverage["source"] = "retained frozen snapshot"
            else:
                raw = detach_frame(self._raw_snapshot())
            schema = schema_report(raw)
            dependency_meta, self._cycle_dependencies = dependency_report(raw)
            coverage["schema"] = schema
            coverage["dependency"] = dependency_meta
            coverage["snapshot_id"] = snapshot_id
            self._remember_snapshot(snapshot_id, raw)
            self._set_active_snapshot(
                snapshot_id,
                started_at,
                len(raw),
                "processing",
                dependency_status=str(dependency_meta.get("status") or "unavailable"),
                schema_status=str(schema.get("status") or "unavailable"),
            )
            stats = self._network_stats() or {}
            coverage["network_mempool_count"] = stats.get("count")
            coverage["rows_captured"] = int(len(raw))
            network_raw = coverage["network_mempool_count"]
            network_count = int(network_raw) if isinstance(network_raw, (int, float)) and not isinstance(network_raw, bool) else None
            coverage["local_pool_exceeds_network_count"] = bool(
                network_count is not None and coverage["rows_captured"] > network_count
            )
            coverage["confirmed_or_dropped_evidence"] = (
                "No feed used here reports a reliable set of confirmed or evicted transaction ids. "
                "The local pool drops rows only when its cap is exceeded, and then it keeps the newest found_at. "
                "A local count above the reported network count is disclosed and is not used to delete rows."
            )
            if schema["status"] == "empty":
                message = "The captured snapshot is empty. No builder ran."
                with self._state_lock:
                    self._idle_reason = message
                finish_stage("capture_snapshot", "failed", stage_started, t0, message)
                skip_remaining(message)
                payload = self._assemble(
                    cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, raw
                )
                self._store(payload)
                return payload
            if schema["status"] == "malformed":
                message = f"Snapshot is missing critical fields: {schema['missing_critical']}."
                finish_stage("capture_snapshot", "failed", stage_started, t0, message)
                skip_remaining(message)
                payload = self._assemble(
                    cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, raw
                )
                self._store(payload)
                return payload
            with self._state_lock:
                self._idle_reason = None
            finish_stage("capture_snapshot", "success", stage_started, t0)
            try:
                from outcome_log import record_enabled_observation

                written = record_enabled_observation(started_at, raw)
                if written is not None:
                    coverage["outcome_observations_written"] = int(written)
                    coverage["outcome_label_status"] = "unknown"
            except Exception as exc:
                coverage["outcome_log_error"] = str(exc)
        except Exception as exc:
            finish_stage("capture_snapshot", "failed", stage_started, t0, str(exc))
            skip_remaining(str(exc))
            raw = pd.DataFrame()
            payload = self._assemble(
                cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, raw
            )
            self._store(payload)
            return payload

        if self._stop.is_set():
            skip_remaining("Stopped before feature preparation.")
            payload = self._assemble(
                cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, raw
            )
            self._store(payload)
            return payload

        # 2. Features
        self._set_stage("prepare_features")
        stage_started = _utc_now()
        t0 = time.perf_counter()
        reference_time = started_at
        try:
            normalized, capacity = resolve_capacity(raw, self._block_limit)
            self._set_active_snapshot(
                snapshot_id,
                started_at,
                int(coverage.get("rows_captured") or 0),
                "processing",
                capacity=capacity,
            )
            prepared = self._prepare_features(normalized.copy(deep=True), reference_time)
            if not isinstance(prepared, pd.DataFrame):
                raise TypeError("Feature preparation did not return a table.")
            excluded = max(0, len(normalized) - len(prepared))
            coverage["rows_excluded_as_invalid"] = int(excluded)
            if prepared.empty:
                raise ValueError("Feature preparation removed every transaction.")
            coverage["rows_in_snapshot"] = int(len(prepared))
            frame = prepared
            finish_stage("prepare_features", "success", stage_started, t0)
        except Exception as exc:
            finish_stage("prepare_features", "failed", stage_started, t0, str(exc))
            skip_remaining(str(exc))
            payload = self._assemble(
                cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, raw
            )
            self._store(payload)
            return payload

        if self._stop.is_set():
            skip_remaining("Stopped before inference.")
            payload = self._assemble(
                cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, frame
            )
            self._store(payload)
            return payload

        # 3. Inference once. Builders reuse these scores.
        self._set_stage("run_inference")
        stage_started = _utc_now()
        t0 = time.perf_counter()
        inference_error: Optional[str] = None
        try:
            inferred = self._run_inference(frame.copy(deep=True))
            if not isinstance(inferred, pd.DataFrame) or inferred.empty:
                raise RuntimeError("Inference returned no rows.")
            if len(inferred) != len(frame):
                raise RuntimeError("Inference changed the snapshot row count.")
            frame = inferred
            finish_stage("run_inference", "success", stage_started, t0)
        except Exception as exc:
            inference_error = str(exc)
            finish_stage("run_inference", "failed", stage_started, t0, inference_error)

        size_col = str(capacity["column"])
        limit = int(capacity["limit"])
        assert frame is not None

        # 4. Miner
        self._set_stage("build_miner")
        stage_started = _utc_now()
        t0 = time.perf_counter()
        try:
            isolated = frame.copy(deep=True)
            built_at = time.perf_counter()
            miner_df = self._build_miner(isolated, limit, size_col)
            builder_seconds = time.perf_counter() - built_at
            if not isinstance(miner_df, pd.DataFrame):
                raise TypeError("Miner builder did not return a table.")
            candidates["miner"] = self._candidate(
                "Miner",
                "fee_rate_baseline",
                "success",
                miner_df,
                cycle_id,
                reference_time,
                capacity,
                builder_seconds,
                frame,
            )
            finish_stage("build_miner", "success", stage_started, t0)
        except Exception as exc:
            candidates["miner"] = self._failed_candidate("Miner", "fee_rate_baseline", cycle_id, reference_time, capacity, str(exc))
            finish_stage("build_miner", "failed", stage_started, t0, str(exc))

        if self._stop.is_set():
            skip_remaining("Stopped before the AI builder.")
            payload = self._assemble(
                cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, frame
            )
            self._store(payload)
            return payload

        # 5. AI — only when this cycle's inference succeeded.
        self._set_stage("build_ai")
        stage_started = _utc_now()
        t0 = time.perf_counter()
        if inference_error:
            message = f"Inference failed, so the AI block was not built. {inference_error}"
            candidates["ai"] = self._failed_candidate("AI", "ml_guided", cycle_id, reference_time, capacity, message)
            finish_stage("build_ai", "failed", stage_started, t0, message)
        else:
            try:
                isolated = frame.copy(deep=True)
                built_at = time.perf_counter()
                ai_df = self._build_ai(isolated, limit, size_col)
                builder_seconds = time.perf_counter() - built_at
                if not isinstance(ai_df, pd.DataFrame):
                    raise TypeError("AI builder did not return a table.")
                candidates["ai"] = self._candidate(
                    "AI",
                    "ml_guided",
                    "success",
                    ai_df,
                    cycle_id,
                    reference_time,
                    capacity,
                    builder_seconds,
                    frame,
                )
                finish_stage("build_ai", "success", stage_started, t0)
            except Exception as exc:
                candidates["ai"] = self._failed_candidate("AI", "ml_guided", cycle_id, reference_time, capacity, str(exc))
                finish_stage("build_ai", "failed", stage_started, t0, str(exc))

        if self._stop.is_set():
            skip_remaining("Stopped before optimization.")
            payload = self._assemble(
                cycle_id, started_at, started_mono, stages, errors, candidates, capacity, coverage, frame
            )
            self._store(payload)
            return payload

        # 6. Optimized — API policy, requires the miner block and fresh scores.
        self._set_stage("build_optimized")
        stage_started = _utc_now()
        t0 = time.perf_counter()
        if inference_error:
            message = f"Inference failed, so the optimized block was not built. {inference_error}"
            candidates["optimized"] = self._failed_candidate(
                "Optimized", "ai_refinement", cycle_id, reference_time, capacity, message
            )
            finish_stage("build_optimized", "failed", stage_started, t0, message)
        elif miner_df is None:
            message = "The miner block was not built, so optimization was not run."
            candidates["optimized"] = self._failed_candidate(
                "Optimized", "ai_refinement", cycle_id, reference_time, capacity, message
            )
            finish_stage("build_optimized", "failed", stage_started, t0, message)
        else:
            try:
                miner_isolated = miner_df.copy(deep=True)
                pool_isolated = frame.copy(deep=True)
                built_at = time.perf_counter()
                opt_df = self._build_optimized(miner_isolated, pool_isolated, limit, size_col)
                builder_seconds = time.perf_counter() - built_at
                if not isinstance(opt_df, pd.DataFrame):
                    raise TypeError("Optimizer did not return a table.")
                candidates["optimized"] = self._candidate(
                    "Optimized",
                    "ai_refinement",
                    "success",
                    opt_df,
                    cycle_id,
                    reference_time,
                    capacity,
                    builder_seconds,
                    frame,
                )
                finish_stage("build_optimized", "success", stage_started, t0)
            except Exception as exc:
                candidates["optimized"] = self._failed_candidate(
                    "Optimized", "ai_refinement", cycle_id, reference_time, capacity, str(exc)
                )
                finish_stage("build_optimized", "failed", stage_started, t0, str(exc))

        # 7. Overlap, the candidate explorer, and the snapshot hash are this stage.
        self._set_stage("publish_metrics")
        stage_started = _utc_now()
        t0 = time.perf_counter()
        explorer: Optional[list[dict[str, Any]]] = None
        snapshot_hash: Optional[str] = None
        try:
            comparison = self._comparison(candidates)
            explorer = self._explorer(frame, candidates, capacity, self._cycle_dependencies) if frame is not None else []
            retained = self._retained_frame(snapshot_id)
            if retained is not None and _frame_token(retained) != _frame_token(raw):
                raise RuntimeError("The frozen snapshot changed while builders were running.")
            snapshot_ids: list[str] = []
            if frame is not None and "txid" in frame.columns:
                snapshot_ids = sorted(frame["txid"].astype(str))
            snapshot_hash = _sha256(snapshot_ids)
            finish_stage("publish_metrics", "success", stage_started, t0)
        except Exception as exc:
            comparison = {}
            finish_stage("publish_metrics", "failed", stage_started, t0, str(exc))

        payload = self._assemble(
            cycle_id,
            started_at,
            started_mono,
            stages,
            errors,
            candidates,
            capacity,
            coverage,
            frame,
            comparison=comparison,
            explorer=explorer,
            snapshot_hash=snapshot_hash,
        )
        self._store(payload)
        return payload

    def _store(self, payload: dict[str, Any]) -> None:
        stored = copy.deepcopy(payload)
        with self._state_lock:
            self._latest = stored
            self._history.append(stored)
            if stored.get("status") == "success":
                self._last_success = copy.deepcopy(stored)
            self._idle_reason = None

    def _assemble(
        self,
        cycle_id: str,
        started_at: datetime,
        started_mono: float,
        stages: list[dict[str, Any]],
        errors: list[dict[str, str]],
        candidates: dict[str, dict[str, Any]],
        capacity: dict[str, Any],
        coverage: dict[str, Any],
        frame: Optional[pd.DataFrame],
        comparison: Optional[dict[str, Any]] = None,
        explorer: Optional[list[dict[str, Any]]] = None,
        snapshot_hash: Optional[str] = None,
    ) -> dict[str, Any]:
        finished_at = _utc_now()
        candidate_statuses = [item.get("status") for item in candidates.values()]
        if candidates and candidate_statuses and all(status == "success" for status in candidate_statuses):
            overall = "success"
        elif any(status == "success" for status in candidate_statuses):
            overall = "partial"
        else:
            overall = "failed"
        if any(row["name"] == "publish_metrics" and row["status"] == "failed" for row in stages):
            if overall == "success":
                overall = "partial"

        if explorer is None:
            explorer = self._explorer(frame, candidates, capacity, self._cycle_dependencies) if frame is not None else []
        if snapshot_hash is None:
            snapshot_ids: list[str] = []
            if frame is not None and "txid" in frame.columns:
                snapshot_ids = sorted(frame["txid"].astype(str))
            snapshot_hash = _sha256(snapshot_ids)
        stage_sum = 0.0
        for row in stages:
            value = row.get("duration_seconds")
            if isinstance(value, (int, float)):
                stage_sum += float(value)
        duration = time.perf_counter() - started_mono
        return json_safe(
            {
                "cycle_id": cycle_id,
                "status": overall,
                "started_at": started_at.isoformat(),
                "finished_at": finished_at.isoformat(),
                "snapshot_at": started_at.isoformat(),
                "duration_seconds": duration,
                "stage_duration_sum_seconds": stage_sum,
                "unassigned_seconds": duration - stage_sum,
                "duration_note": (
                    "duration_seconds is the elapsed time of this cycle. "
                    "stage_duration_sum_seconds adds the seven stage timers. "
                    "unassigned_seconds is the gap between those timers and the cycle total. "
                    "Candidate duration_seconds values are the builder calls only."
                ),
                "snapshot_id": coverage.get("snapshot_id"),
                "snapshot_count": int(coverage.get("rows_in_snapshot") or 0),
                "snapshot": _snapshot_record(coverage, capacity, started_at, overall),
                "capacity": capacity,
                "coverage": coverage,
                "policy": POLICY,
                "stages": stages,
                "errors": errors,
                "candidates": candidates,
                "comparison": comparison or {},
                "explorer": explorer,
                "snapshot_txids_sha256": snapshot_hash,
            }
        )

    def _candidate(
        self,
        name: str,
        role: str,
        status: str,
        block: pd.DataFrame,
        cycle_id: str,
        snapshot_at: datetime,
        capacity: dict[str, Any],
        duration_seconds: float,
        pool: pd.DataFrame,
    ) -> dict[str, Any]:
        size_col = str(capacity["column"])
        limit = int(capacity["limit"])
        total_size = float(calculate_block_size(block, size_col=size_col)) if size_col in block.columns else 0.0
        total_fee = calculate_total_fee_satoshis(block)
        fee_sum = None
        if "fee_rate" in block.columns and not block.empty:
            fee_sum = float(calculate_miner_incentive(block))
        elif "fee_rate" in block.columns:
            fee_sum = 0.0
        latency = None
        if not block.empty and ("predicted_waittime" in block.columns or "waittime" in block.columns):
            try:
                summary = summarize_block(block, block_name=name, size_col=size_col if size_col in block.columns else "size")
                latency = summary.get("latency")
            except (ValueError, KeyError):
                latency = None
        return {
            "name": name,
            "role": role,
            "status": status,
            "error": None,
            "cycle_id": cycle_id,
            "snapshot_at": snapshot_at.isoformat(),
            "tx_count": int(len(block)),
            "total_size": total_size,
            "capacity_limit": limit,
            "capacity_unit": capacity["unit"],
            "fill_pct": (total_size / limit) * 100.0 if limit else None,
            "duration_seconds": float(duration_seconds),
            "duration_scope": "builder_call",
            "fee_rate_sum": fee_sum,
            "fee_rate_sum_label": "Sum of stored fee_rate values. Not total fees and not miner revenue.",
            "fee_rate_unit": fee_rate_unit(pool, bool(capacity.get("fee_rate_normalized_to_sat_per_vb"))),
            "total_fee_satoshis": total_fee,
            "total_fee_reliable": total_fee is not None,
            "total_fee_label": "Sum of source-reported transaction fees, in satoshis." if total_fee is not None else None,
            "mean_predicted_wait_seconds": latency,
            "mean_predicted_wait_label": "Model output in seconds. Not measured confirmation time.",
            "txids": sorted(tx_id_set(block)),
            "selected_transaction_ids": [str(txid) for txid in block["txid"].tolist()] if "txid" in block.columns else [],
            "selected_transaction_count": int(len(block)),
            "runtime_ms": int(round(float(duration_seconds) * 1000)),
            "used_capacity": total_size,
            "warnings": _candidate_warnings(block, capacity, total_fee),
        }

    def _failed_candidate(
        self,
        name: str,
        role: str,
        cycle_id: str,
        snapshot_at: datetime,
        capacity: dict[str, Any],
        error: str,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "role": role,
            "status": "failed",
            "error": error,
            "cycle_id": cycle_id,
            "snapshot_at": snapshot_at.isoformat(),
            "tx_count": None,
            "total_size": None,
            "capacity_limit": int(capacity["limit"]),
            "capacity_unit": capacity["unit"],
            "fill_pct": None,
            "duration_seconds": None,
            "fee_rate_sum": None,
            "fee_rate_sum_label": "Sum of stored fee_rate values. Not total fees and not miner revenue.",
            "fee_rate_unit": None,
            "total_fee_satoshis": None,
            "total_fee_reliable": False,
            "total_fee_label": None,
            "mean_predicted_wait_seconds": None,
            "txids": [],
            "selected_transaction_ids": [],
            "selected_transaction_count": None,
            "runtime_ms": None,
            "used_capacity": None,
            "warnings": [error],
        }

    def _comparison(self, candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
        sets = {
            key: set(item.get("txids") or [])
            for key, item in candidates.items()
            if item.get("status") == "success"
        }
        miner = sets.get("miner", set())
        ai = sets.get("ai", set())
        opt = sets.get("optimized", set())
        return {
            "miner_ai_jaccard": None if "miner" not in sets or "ai" not in sets else jaccard(miner, ai),
            "miner_optimized_jaccard": None if "miner" not in sets or "optimized" not in sets else jaccard(miner, opt),
            "ai_optimized_jaccard": None if "ai" not in sets or "optimized" not in sets else jaccard(ai, opt),
            "shared_all_three": len(miner & ai & opt) if len(sets) == 3 else None,
            "added_by_optimization": len(opt - miner) if "miner" in sets and "optimized" in sets else None,
            "removed_by_optimization": len(miner - opt) if "miner" in sets and "optimized" in sets else None,
            "jaccard_empty_sets": "Two empty transaction sets have Jaccard similarity 1 because they are the same set.",
        }

    def _explorer(
        self,
        frame: pd.DataFrame,
        candidates: dict[str, dict[str, Any]],
        capacity: dict[str, Any],
        dependencies: Optional[dict[str, dict[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        dependencies = dependencies or {}
        sets = {key: set(item.get("txids") or []) for key, item in candidates.items()}
        union = sets.get("miner", set()) | sets.get("ai", set()) | sets.get("optimized", set())
        if not union or "txid" not in frame.columns:
            return []
        size_col = str(capacity["column"])
        work = frame.copy()
        work["txid"] = work["txid"].astype(str)
        work = work.drop_duplicates("txid", keep="last").set_index("txid", drop=False)
        rows: list[dict[str, Any]] = []
        unit = fee_rate_unit(frame, bool(capacity.get("fee_rate_normalized_to_sat_per_vb")))
        for txid in sorted(union):
            if txid not in work.index:
                record: dict[str, Any] = {"txid": txid}
            else:
                source = work.loc[txid]
                if isinstance(source, pd.DataFrame):
                    source = source.iloc[-1]
                size_value = source.get(size_col) if size_col in source.index else source.get("size")
                rows.append(
                    {
                        "txid": txid,
                        "fee_rate": _number(source.get("fee_rate")),
                        "fee_rate_unit": unit,
                        "fee_satoshis": _number(source.get("fee")),
                        "size": _number(size_value),
                        "size_unit": capacity["unit"],
                        "rank_score": _number(source.get("rank_score")),
                        "predicted_wait_seconds": _number(source.get("predicted_waittime")),
                        "in_miner": txid in sets.get("miner", set()),
                        "in_ai": txid in sets.get("ai", set()),
                        "in_optimized": txid in sets.get("optimized", set()),
                        **_dependency_fields(dependencies.get(txid)),
                    }
                )
                continue
            record.update(
                {
                    "fee_rate": None,
                    "fee_rate_unit": unit,
                    "fee_satoshis": None,
                    "size": None,
                    "size_unit": capacity["unit"],
                    "rank_score": None,
                    "predicted_wait_seconds": None,
                    "in_miner": txid in sets.get("miner", set()),
                    "in_ai": txid in sets.get("ai", set()),
                    "in_optimized": txid in sets.get("optimized", set()),
                    **_dependency_fields(dependencies.get(txid)),
                }
            )
            rows.append(record)
        return rows


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _dependency_fields(info: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not info:
        return {"dependency_status": "unavailable", "parents": []}
    return {
        "dependency_status": info.get("status") or "unavailable",
        "parents": info.get("parents") or [],
    }


def _candidate_warnings(block: pd.DataFrame, capacity: dict[str, Any], total_fee: Optional[float]) -> list[str]:
    warnings: list[str] = []
    if total_fee is None:
        warnings.append("Total fees are omitted because a selected fee is missing or negative.")
    if capacity.get("unit") == "legacy_size":
        warnings.append("Capacity uses the legacy size column, not a uniform virtual-size unit.")
    if block.empty:
        warnings.append("This builder selected no transactions.")
    return warnings


def _snapshot_record(
    coverage: dict[str, Any],
    capacity: dict[str, Any],
    captured_at: datetime,
    overall: str,
) -> dict[str, Any]:
    schema = coverage.get("schema") or {}
    dependency = coverage.get("dependency") or {"status": "unavailable"}
    if overall == "failed":
        status = "failed"
    elif overall in {"success", "partial"}:
        status = "completed"
    else:
        status = "captured"
    return {
        "snapshot_id": coverage.get("snapshot_id"),
        "snapshot_timestamp": captured_at.isoformat(),
        "transaction_count": int(coverage.get("rows_captured") or 0),
        "rows_used": int(coverage.get("rows_in_snapshot") or 0),
        "data_source": coverage.get("source"),
        "capacity_limit": capacity.get("limit"),
        "capacity_unit": capacity.get("unit"),
        "schema": schema,
        "dependency": dependency,
        "status": status,
        "frozen": True,
    }


def _frame_token(frame: Optional[pd.DataFrame]) -> tuple:
    if frame is None or not isinstance(frame, pd.DataFrame) or "txid" not in frame.columns:
        return (0, "")
    ids = frame["txid"].astype(str).tolist()
    fee_sum = None
    if "fee_rate" in frame.columns:
        fee_sum = float(pd.to_numeric(frame["fee_rate"], errors="coerce").fillna(0).sum())
    return (len(ids), _sha256(ids), fee_sum)


def _sha256(txids: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(txids).encode("utf-8")).hexdigest()
