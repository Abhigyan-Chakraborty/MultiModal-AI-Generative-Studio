"""Centralized 6GB VRAM arbitration across all heavy AI worker subsystems."""

from __future__ import annotations

import gc
import logging
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)


class VRAMManager:
    """
    Coordinates exclusive heavy-model GPU residency on 6GB VRAM.

    Lock ordering invariant (prevents ABBA deadlocks):
        vram_manager.gpu_lock -> <subsystem>._lock -> vram_manager._registry_lock
    `_registry_lock` is held ONLY to snapshot or mutate `_managers` and is ALWAYS
    released before calling any subsystem unload callback.
    """

    def __init__(self) -> None:
        self._registry_lock = threading.Lock()
        self._managers: dict[str, Callable[[], None]] = {}
        self._active_subsystem: str | None = None
        self.gpu_lock = threading.RLock()

    def register_manager(self, name: str, unload_fn: Callable[[], None]) -> None:
        """Register or update an unload callback for a GPU subsystem."""
        if not name or not callable(unload_fn):
            raise ValueError("Manager name must be non-empty and unload_fn must be callable")
        with self._registry_lock:
            self._managers[name] = unload_fn

    def free_other_pipelines(self, keep: str | None = None) -> list[str]:
        """
        Unload all registered subsystems except `keep`, then reclaim GC and CUDA memory.
        Returns the list of subsystem names whose unload callbacks ran without raising.
        """
        with self._registry_lock:
            targets = [
                (name, fn)
                for name, fn in self._managers.items()
                if name != keep
            ]

        unloaded: list[str] = []
        for name, unload_fn in targets:
            try:
                unload_fn()
                unloaded.append(name)
            except Exception as exc:
                logger.warning("Failed to unload VRAM subsystem '%s': %s", name, exc)

        with self._registry_lock:
            self._active_subsystem = keep

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except ImportError:
            pass

        return unloaded

    def _free_other_pipelines(self, keep: str | None = None) -> list[str]:
        """Compatibility alias for `free_other_pipelines`."""
        return self.free_other_pipelines(keep=keep)

    def unload_all(self) -> list[str]:
        """Unload every registered subsystem under `gpu_lock`."""
        with self.gpu_lock:
            return self.free_other_pipelines(keep=None)

    def get_status(self) -> dict[str, Any]:
        """Return registered subsystems, active owner, and CUDA memory info."""
        with self._registry_lock:
            registered = list(self._managers.keys())
            active = self._active_subsystem

        cuda_available = False
        vram_free_mb = 0
        vram_total_mb = 0
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_free_mb = int(free_b / (1024 * 1024))
                vram_total_mb = int(total_b / (1024 * 1024))
        except Exception:
            pass

        return {
            "registered": registered,
            "active_subsystem": active,
            "cuda_available": cuda_available,
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
        }


vram_manager = VRAMManager()


def register_manager(name: str, unload_fn: Callable[[], None]) -> None:
    vram_manager.register_manager(name, unload_fn)


def free_other_pipelines(keep: str | None = None) -> list[str]:
    return vram_manager.free_other_pipelines(keep=keep)


def _free_other_pipelines(keep: str | None = None) -> list[str]:
    return vram_manager.free_other_pipelines(keep=keep)


def unload_all() -> list[str]:
    return vram_manager.unload_all()


def get_status() -> dict[str, Any]:
    return vram_manager.get_status()
