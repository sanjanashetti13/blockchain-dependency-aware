"""Non-blocking background mempool polling for Streamlit UI threads."""

from __future__ import annotations

import threading
import time
from typing import Optional

from config import LIVE_BACKGROUND_POLL_SECONDS, LIVE_TICK_POLL_LIMIT
from live_mempool import RollingMempoolState
from live_pipeline import poll_live_mempool_only

_poller_lock = threading.Lock()
_poller_thread: Optional[threading.Thread] = None
_bound_state: Optional[RollingMempoolState] = None
_streaming = True
_interval = LIVE_BACKGROUND_POLL_SECONDS


def bind_poller(*, state: RollingMempoolState, streaming: bool = True) -> None:
    """Point the background worker at the session rolling state object."""
    global _bound_state, _streaming
    _bound_state = state
    _streaming = streaming


def set_streaming(enabled: bool) -> None:
    global _streaming
    _streaming = enabled


def ensure_background_poller_running(*, interval: Optional[float] = None) -> None:
    """Start a single daemon poller thread (safe to call on every Streamlit rerun)."""
    global _poller_thread, _interval
    if interval is not None:
        _interval = interval
    with _poller_lock:
        if _poller_thread is not None and _poller_thread.is_alive():
            return

        def _loop() -> None:
            while True:
                state = _bound_state
                if state is not None and _streaming:
                    try:
                        poll_live_mempool_only(
                            state=state,
                            poll_limit=LIVE_TICK_POLL_LIMIT,
                            fast_tick=True,
                        )
                    except Exception:
                        pass
                time.sleep(_interval)

        _poller_thread = threading.Thread(target=_loop, name="mempool-poller", daemon=True)
        _poller_thread.start()
