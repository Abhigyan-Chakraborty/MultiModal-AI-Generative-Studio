"""Per-test structured file logging for the E2E pytest suite.

Writes dedicated `.log` files for every test (both PASSED and FAILED):
  - Latest run : `logs/e2e/<category>/<test_name>.log`
  - Iteration  : `logs/e2e/iterations/run_<timestamp>/<category>/<test_name>.log`
  - Summaries  : `summary.log`, `passed_tests.log`, and `failed_tests.log` in both
                 `logs/e2e/` and `logs/e2e/iterations/run_<timestamp>/`.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
E2E_LOGS_ROOT = PROJECT_ROOT / "logs" / "e2e"
_RUN_ID = datetime.now().strftime("run_%Y%m%d_%H%M%S")
_ITERATION_ROOT = E2E_LOGS_ROOT / "iterations" / _RUN_ID

_CATEGORY_MAP = {
    "test_self_check": "self_check",
    "test_tier1_features": "tier1_features",
    "test_tier2_boundaries": "tier2_boundaries",
    "test_tier3_pairwise": "tier3_pairwise",
    "test_tier4_scenarios": "tier4_scenarios",
}

_ACTIVE_HANDLERS: dict[str, tuple[logging.FileHandler, Path, Path, datetime, dict[str, Any]]] = {}
_SESSION_RECORDS: list[tuple[str, str, float, Path, Path, str]] = []


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[:140] or "test"


def _resolve_category(item: pytest.Item) -> str:
    if item.get_closest_marker("live_ui") is not None:
        return "live_ui"
    stem = Path(str(item.fspath)).stem
    return _CATEGORY_MAP.get(stem, stem)


def pytest_runtest_setup(item: pytest.Item) -> None:
    category = _resolve_category(item)
    latest_dir = E2E_LOGS_ROOT / category
    iter_dir = _ITERATION_ROOT / category
    latest_dir.mkdir(parents=True, exist_ok=True)
    iter_dir.mkdir(parents=True, exist_ok=True)

    fname = f"{_sanitize(item.name)}.log"
    latest_path = latest_dir / fname
    iter_path = iter_dir / fname

    started_at = datetime.now()
    markers = sorted(m.name for m in item.iter_markers())
    header = (
        f"=== E2E Test Log ===\n"
        f"RunID    : {_RUN_ID}\n"
        f"NodeID   : {item.nodeid}\n"
        f"Category : {category}\n"
        f"Markers  : {', '.join(markers) if markers else 'none'}\n"
        f"Started  : {started_at.isoformat(timespec='seconds')}\n"
        f"{'=' * 60}\n"
    )
    latest_path.write_text(header, encoding="utf-8")

    handler = logging.FileHandler(latest_path, mode="a", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)

    _ACTIVE_HANDLERS[item.nodeid] = (handler, latest_path, iter_path, started_at, {})


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]):
    outcome = yield
    report = outcome.get_result()
    entry = _ACTIVE_HANDLERS.get(item.nodeid)
    if entry:
        entry[4][report.when] = report


def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    pass


def pytest_runtest_logfinish(nodeid: str, location: tuple[str, int | None, str]) -> None:
    entry = _ACTIVE_HANDLERS.pop(nodeid, None)
    if not entry:
        return
    handler, latest_path, iter_path, started_at, phases = entry
    logging.getLogger().removeHandler(handler)
    handler.flush()
    handler.close()

    call_rep = phases.get("call")
    setup_rep = phases.get("setup")
    teardown_rep = phases.get("teardown")

    final_status = "PASSED"
    failure_summary = ""
    for rep in (setup_rep, call_rep, teardown_rep):
        if rep is None:
            continue
        if rep.failed:
            final_status = "FAILED"
            if rep.longreprtext:
                failure_summary = rep.longreprtext.strip().splitlines()[-1]
            break
        if rep.skipped and final_status != "FAILED":
            final_status = "SKIPPED"

    total_dur = sum(rep.duration for rep in (setup_rep, call_rep, teardown_rep) if rep is not None)
    lines = [
        f"\n{'=' * 60}",
        f"Finished : {datetime.now().isoformat(timespec='seconds')}",
        f"Status   : {final_status}",
        f"Duration : {total_dur:.3f}s",
    ]
    for phase_name in ("setup", "call", "teardown"):
        rep = phases.get(phase_name)
        if rep is None:
            continue
        lines.append(f"  [{phase_name}] {rep.outcome.upper()} ({rep.duration:.3f}s)")
        if rep.capstdout:
            lines.append(f"  --- {phase_name} stdout ---\n{rep.capstdout.rstrip()}")
        if rep.capstderr:
            lines.append(f"  --- {phase_name} stderr ---\n{rep.capstderr.rstrip()}")
        if rep.failed and rep.longreprtext:
            lines.append(f"  --- {phase_name} failure ---\n{rep.longreprtext.rstrip()}")

    with latest_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    iter_path.write_text(latest_path.read_text(encoding="utf-8"), encoding="utf-8")
    _SESSION_RECORDS.append((nodeid, final_status, total_dur, latest_path, iter_path, failure_summary))


def _write_summary_files(target_dir: Path, exitstatus: int, use_iter_path: bool) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    passed_recs = [r for r in _SESSION_RECORDS if r[1] == "PASSED"]
    failed_recs = [r for r in _SESSION_RECORDS if r[1] == "FAILED"]
    skipped_recs = [r for r in _SESSION_RECORDS if r[1] == "SKIPPED"]

    header = (
        f"=== E2E Session Summary ({_RUN_ID} | {datetime.now().isoformat(timespec='seconds')}) ===\n"
        f"Exit Status: {exitstatus} | Total: {len(_SESSION_RECORDS)} | "
        f"Passed: {len(passed_recs)} | Failed: {len(failed_recs)} | Skipped: {len(skipped_recs)}\n"
        + "=" * 80
    )

    def _fmt(recs: list[tuple[str, str, float, Path, Path, str]]) -> list[str]:
        out: list[str] = []
        for nodeid, status, dur, latest_p, iter_p, fail_msg in recs:
            rel = (iter_p if use_iter_path else latest_p).relative_to(PROJECT_ROOT)
            line = f"[{status:<7}] {dur:7.2f}s  {nodeid}  -> {rel}"
            if fail_msg:
                line += f"  | {fail_msg}"
            out.append(line)
        return out

    (target_dir / "summary.log").write_text(
        "\n".join([header, *_fmt(_SESSION_RECORDS)]) + "\n", encoding="utf-8"
    )
    (target_dir / "passed_tests.log").write_text(
        "\n".join([f"=== Passed Tests ({len(passed_recs)}) ===", *_fmt(passed_recs)]) + "\n",
        encoding="utf-8",
    )
    (target_dir / "failed_tests.log").write_text(
        "\n".join([f"=== Failed Tests ({len(failed_recs)}) ===", *_fmt(failed_recs)]) + "\n",
        encoding="utf-8",
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not _SESSION_RECORDS:
        return
    _write_summary_files(E2E_LOGS_ROOT, exitstatus, use_iter_path=False)
    _write_summary_files(_ITERATION_ROOT, exitstatus, use_iter_path=True)
