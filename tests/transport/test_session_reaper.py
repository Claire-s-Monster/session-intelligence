"""Periodic session reaper (issue #283)."""

from __future__ import annotations

import asyncio
import logging

from transport.session_reaper import SessionReaper


class FakeDB:
    def __init__(self, results: list[object]) -> None:
        self.results = list(results)
        self.calls = 0

    async def reap_abandoned_sessions(self) -> int:
        self.calls += 1
        result = self.results.pop(0) if self.results else 0
        if isinstance(result, Exception):
            raise result
        return int(result)  # type: ignore[call-overload]


async def test_reap_once_returns_count_and_logs(caplog):
    db = FakeDB([3])
    with caplog.at_level(logging.INFO, logger="transport.session_reaper"):
        assert await SessionReaper(db).reap_once() == 3  # type: ignore[arg-type]
    assert any("Reaped 3" in r.getMessage() for r in caplog.records)


async def test_reap_once_never_raises(caplog):
    db = FakeDB([RuntimeError("boom")])
    with caplog.at_level(logging.WARNING, logger="transport.session_reaper"):
        assert await SessionReaper(db).reap_once() == 0  # type: ignore[arg-type]
    assert any("Periodic session reap failed" in r.getMessage() for r in caplog.records)


async def test_loop_runs_at_interval_survives_exception_and_cancels():
    db = FakeDB([RuntimeError("boom"), 1, 0, 0, 0, 0, 0, 0])
    reaper = SessionReaper(db, interval_s=0.02)  # type: ignore[arg-type]

    reaper.start()
    await asyncio.sleep(0.3)
    task = reaper._task
    await reaper.stop()

    assert db.calls >= 3
    assert task is not None and task.done()
    assert reaper._task is None
    calls = db.calls
    await asyncio.sleep(0.1)
    assert db.calls == calls
    await reaper.stop()  # idempotent


def test_interval_env_configuration(monkeypatch):
    db = FakeDB([])
    monkeypatch.setenv("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S", "120")
    assert SessionReaper(db).interval_s == 120.0  # type: ignore[arg-type]
    monkeypatch.setenv("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S", "bad")
    assert SessionReaper(db).interval_s == 1800.0  # type: ignore[arg-type]
    monkeypatch.delenv("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S")
    assert SessionReaper(db).interval_s == 1800.0  # type: ignore[arg-type]
