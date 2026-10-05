"""Non-blocking background mempool polling for Streamlit UI threads."""

from __future__ import annotations

import threading
from typing import Optional

from live_hub import get_hub
from live_mempool import RollingMempoolState

_poller_lock = threading.Lock()
_bound_state: Optional[RollingMempoolState] = None
_streaming = True


def bind_poller(*, state: RollingMempoolState, streaming: bool = True) -> None:
    """Point Streamlit at the shared live hub state."""
    global _bound_state, _streaming
    _bound_state = state
    _streaming = streaming
    hub = get_hub()
    if state is not hub.state:
        # Keep a single process-wide pool; Streamlit should read hub.state.
        _bound_state = hub.state


def set_streaming(enabled: bool) -> None:
    global _streaming
    _streaming = enabled


def ensure_background_poller_running(*, interval: Optional[float] = None) -> None:
    """Start the shared live hub (WebSocket + parallel bootstrap)."""
    _ = interval
    hub = get_hub()
    hub.start()
    with _poller_lock:
        global _bound_state
        _bound_state = hub.state
