"""Thread-safe abort manager for cancelling long-running GPU inference."""

from __future__ import annotations

import threading
import time
from typing import Any


class AbortManager:
    """Global singleton that tracks per-request cancellation tokens."""

    def __init__(self) -> None:
        self._active: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def create_token(self, request_id: str) -> threading.Event:
        """Register a new abort token for a request; returns the Event."""
        evt = threading.Event()
        with self._lock:
            self._active[request_id] = evt
        return evt

    def abort(self, request_id: str) -> bool:
        """Signal the abort event for a request; returns True if it existed."""
        with self._lock:
            evt = self._active.get(request_id)
        if evt is None:
            return False
        evt.set()
        return True

    def abort_all(self) -> int:
        """Abort every active inference; returns count aborted."""
        with self._lock:
            tokens = list(self._active.values())
        for evt in tokens:
            evt.set()
        return len(tokens)

    def remove_token(self, request_id: str) -> None:
        """Clean up after a request completes or is aborted."""
        with self._lock:
            self._active.pop(request_id, None)

    def is_aborted(self, request_id: str) -> bool:
        """Check whether a request has been aborted."""
        with self._lock:
            evt = self._active.get(request_id)
        return evt is not None and evt.is_set()

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def make_diffusion_callback(self, request_id: str):
        """
        Returns a callback function compatible with Diffusers pipeline(callback=...)
        that raises RuntimeError when the abort event is set, interrupting denoising.
        """
        def callback(pipe: Any, step: int, timestep: Any, callback_kwargs: dict) -> dict:
            if self.is_aborted(request_id):
                raise RuntimeError(f"Inference aborted by user (request {request_id})")
            return callback_kwargs
        return callback


# Module-level singleton
abort_manager = AbortManager()
