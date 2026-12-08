"""Pytest configuration, capability probing, cleanup fixtures, and Playwright UI fixture."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Generator

import httpx
import pytest

from test_logger import (  # noqa: F401
    pytest_runtest_logfinish,
    pytest_runtest_makereport,
    pytest_runtest_setup,
    pytest_runtest_teardown,
    pytest_sessionfinish,
)


logger = logging.getLogger(__name__)


def _normalize_worker_template(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path)


WORKER_URL = os.environ.get("E2E_WORKER_URL", "http://127.0.0.1:8000").rstrip("/")
SERVER_URL = os.environ.get("E2E_SERVER_URL", "http://127.0.0.1:3001").rstrip("/")
OLLAMA_URL = os.environ.get("E2E_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
STRICT_LIVE = os.environ.get("E2E_STRICT_LIVE", "0") == "1"
E2E_TIMEOUT_SEC = float(os.environ.get("E2E_TIMEOUT_SEC", "300"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = PROJECT_ROOT / "ai-worker"
SFX_CACHE_DIR = AI_WORKER_DIR / "sfx_cache"

MSEDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


@dataclass
class ServiceCapabilities:
    worker_up: bool = False
    worker_health: dict[str, Any] = field(default_factory=dict)
    worker_routes: set[tuple[str, str]] = field(default_factory=set)
    worker_routes_norm: set[tuple[str, str]] = field(default_factory=set)
    worker_openapi: dict[str, Any] = field(default_factory=dict)
    server_up: bool = False
    server_health: dict[str, Any] = field(default_factory=dict)
    ollama_up: bool = False
    ollama_models: list[str] = field(default_factory=list)
    playwright_available: bool = False
    browser_channel: str | None = None
    _express_route_cache: dict[tuple[str, str], bool] = field(default_factory=dict)

    def has_worker_route(self, method: str, path: str) -> bool:
        m = method.upper()
        return (m, path) in self.worker_routes or (
            m,
            _normalize_worker_template(path),
        ) in self.worker_routes_norm

    def has_express_route(self, method: str, path: str) -> bool:
        key = (method.upper(), path)
        if key in self._express_route_cache:
            return self._express_route_cache[key]
        if not self.server_up:
            self._express_route_cache[key] = False
            return False

        # Normalize parameterized paths for probing
        probe_path = path
        if ":profileId" in probe_path or ":id" in probe_path:
            probe_path = probe_path.replace(":profileId", "__probe_missing__").replace(":id", "__probe_missing__")
        if ":requestId" in probe_path:
            probe_path = probe_path.replace(":requestId", "__probe_missing__")
        if ":jobId" in probe_path:
            probe_path = probe_path.replace(":jobId", "__probe_missing__")

        try:
            with httpx.Client(base_url=SERVER_URL, timeout=5.0) as client:
                if key[0] == "GET":
                    r = client.get(probe_path)
                    ctype = r.headers.get("content-type", "")
                    # Reject M1 501 stubs and SPA HTML fallbacks
                    exists = r.status_code != 501 and "application/json" in ctype.lower()
                elif key[0] == "POST":
                    probe_body: dict[str, Any] = {}
                    if path == "/api/gan-refine-blend":
                        # blendRoutes.ts validates required keys (400) before its M1 501 stub;
                        # invalid dummy strings fail fast (<10ms) with 400/422 when M2 is live.
                        probe_body = {
                            "targetImageB64": "__probe__",
                            "blendedImageB64": "__probe__",
                            "maskB64": "__probe__",
                        }
                    r = client.post(probe_path, json=probe_body)
                    ctype = r.headers.get("content-type", "")
                    exists = r.status_code != 501 and not (
                        r.status_code == 404 and "text/html" in ctype.lower()
                    )
                elif key[0] in ("PUT", "DELETE"):
                    r = client.request(key[0], probe_path, json={} if key[0] == "PUT" else None)
                    ctype = r.headers.get("content-type", "")
                    exists = r.status_code != 501 and not (
                        r.status_code == 404 and "text/html" in ctype.lower()
                    )
                else:
                    exists = False
        except Exception as exc:
            logger.debug("Express route probe failed for %s %s: %s", key[0], probe_path, exc)
            exists = False

        self._express_route_cache[key] = exists
        return exists


def _skip_or_fail(reason: str) -> None:
    if STRICT_LIVE:
        pytest.fail(f"[E2E_STRICT_LIVE=1] {reason}")
    pytest.skip(reason)


@pytest.fixture(scope="session")
def caps() -> ServiceCapabilities:
    """Probe running services once per session (never executed at import time)."""
    cap = ServiceCapabilities()

    try:
        with httpx.Client(base_url=WORKER_URL, timeout=3.0) as c:
            rh = c.get("/health")
            if rh.status_code == 200:
                cap.worker_up = True
                cap.worker_health = rh.json()
            ro = c.get("/openapi.json")
            if ro.status_code == 200:
                spec = ro.json()
                cap.worker_openapi = spec
                for p, methods in (spec.get("paths") or {}).items():
                    if isinstance(methods, dict):
                        for m in methods:
                            cap.worker_routes.add((m.upper(), p))
                            cap.worker_routes_norm.add((m.upper(), _normalize_worker_template(p)))
    except Exception as exc:
        logger.debug("AI Worker capability probe failed (%s): %s", WORKER_URL, exc)

    try:
        with httpx.Client(base_url=SERVER_URL, timeout=3.0) as c:
            r = c.get("/api/health")
            if r.status_code == 200:
                cap.server_up = True
                cap.server_health = r.json()
    except Exception as exc:
        logger.debug("Express server capability probe failed (%s): %s", SERVER_URL, exc)

    try:
        with httpx.Client(base_url=OLLAMA_URL, timeout=3.0) as c:
            r = c.get("/api/tags")
            if r.status_code == 200:
                cap.ollama_up = True
                cap.ollama_models = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception as exc:
        logger.debug("Ollama capability probe failed (%s): %s", OLLAMA_URL, exc)

    try:
        import playwright.sync_api  # noqa: F401
        cap.playwright_available = True
    except Exception:
        cap.playwright_available = False

    if MSEDGE_PATH.exists():
        cap.browser_channel = "msedge"
    elif CHROME_PATH.exists():
        cap.browser_channel = "chrome"

    return cap


@pytest.fixture(scope="session")
def worker_client(caps: ServiceCapabilities) -> Generator[httpx.Client, None, None]:
    if not caps.worker_up:
        _skip_or_fail(f"AI Worker at {WORKER_URL} is not reachable")
    with httpx.Client(base_url=WORKER_URL, timeout=E2E_TIMEOUT_SEC) as client:
        yield client


@pytest.fixture(scope="session")
def server_client(caps: ServiceCapabilities) -> Generator[httpx.Client, None, None]:
    if not caps.server_up:
        _skip_or_fail(f"Express Server at {SERVER_URL} is not reachable")
    with httpx.Client(base_url=SERVER_URL, timeout=E2E_TIMEOUT_SEC) as client:
        yield client


@pytest.fixture(scope="session")
def require_endpoint(caps: ServiceCapabilities) -> Callable[..., None]:
    """Gate tests on endpoint availability cleanly when E2E_STRICT_LIVE=0."""
    def _require(
        *,
        worker_path: str | None = None,
        server_path: str | None = None,
        method: str = "POST",
        needs_ollama: bool = False,
        needs_cuda: bool = False,
    ) -> None:
        if worker_path is not None:
            if not caps.worker_up:
                _skip_or_fail(f"AI Worker {WORKER_URL} offline (needed {method} {worker_path})")
            if not caps.has_worker_route(method, worker_path):
                _skip_or_fail(f"AI Worker endpoint {method} {worker_path} not yet deployed")
        if server_path is not None:
            if not caps.server_up:
                _skip_or_fail(f"Express Server {SERVER_URL} offline (needed {method} {server_path})")
            if not caps.has_express_route(method, server_path):
                _skip_or_fail(f"Express endpoint {method} {server_path} not yet deployed")
        if needs_ollama and not caps.ollama_up:
            _skip_or_fail(f"Ollama at {OLLAMA_URL} is not reachable")
        if needs_cuda and not caps.worker_health.get("cuda_available", False):
            _skip_or_fail("CUDA GPU not available on AI Worker")

    return _require


@pytest.fixture
def created_voice_profiles(caps: ServiceCapabilities) -> Generator[list[str], None, None]:
    """Track temporary voice profile IDs and delete them after each test."""
    profile_ids: list[str] = []
    yield profile_ids
    for pid in profile_ids:
        if not pid:
            continue
        for base, path in ((SERVER_URL, f"/api/voice-profiles/{pid}"), (WORKER_URL, f"/voice-profiles/{pid}")):
            try:
                with httpx.Client(base_url=base, timeout=10.0) as c:
                    r = c.delete(path)
                    if r.status_code in (200, 204):
                        break
            except Exception as exc:
                logger.warning("Cleanup failed for voice profile %s at %s%s: %s", pid, base, path, exc)


@pytest.fixture
def ui_page(caps: ServiceCapabilities) -> Generator[tuple[Any, dict[str, list[str]]], None, None]:
    """Launch headless Edge/Chrome Playwright page against Express UI, auto-dismissing splash."""
    if not caps.server_up:
        _skip_or_fail(f"Express Server at {SERVER_URL} is not reachable for UI test")
    if not caps.playwright_available:
        _skip_or_fail("Python 'playwright' package is not installed in ai-worker/.venv")
    if not caps.browser_channel:
        _skip_or_fail("Neither msedge.exe nor chrome.exe found on system")

    from playwright.sync_api import sync_playwright

    telemetry: dict[str, list[str]] = {
        "console_errors": [],
        "page_errors": [],
        "http_5xx": [],
    }

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=caps.browser_channel, headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        def on_console(msg: Any) -> None:
            if msg.type == "error":
                telemetry["console_errors"].append(msg.text)

        def on_pageerror(err: Any) -> None:
            telemetry["page_errors"].append(str(err))

        def on_response(resp: Any) -> None:
            if resp.status >= 500:
                telemetry["http_5xx"].append(f"{resp.status} {resp.url}")

        page.on("console", on_console)
        page.on("pageerror", on_pageerror)
        page.on("response", on_response)

        page.goto(SERVER_URL, wait_until="domcontentloaded", timeout=20000)
        enter_btn = page.get_by_role("button", name="Enter Studio")
        try:
            if enter_btn.is_visible(timeout=1500):
                enter_btn.click()
        except Exception:
            page.wait_for_timeout(2000)

        page.wait_for_timeout(300)
        try:
            yield page, telemetry
        finally:
            context.close()
            browser.close()
