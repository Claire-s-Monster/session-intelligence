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

    async def reap_stale_executions(self) -> int:
        return 0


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


async def test_reap_once_also_reaps_stale_executions_and_survives_its_failure(caplog):
    db = FakeDB([2])
    exec_calls = []

    async def reap_stale_executions() -> int:
        exec_calls.append(1)
        raise RuntimeError("exec boom")

    db.reap_stale_executions = reap_stale_executions  # type: ignore[attr-defined]
    with caplog.at_level(logging.WARNING, logger="transport.session_reaper"):
        assert await SessionReaper(db).reap_once() == 2  # type: ignore[arg-type]
    assert exec_calls == [1]
    assert any("stale-execution reap failed" in r.getMessage() for r in caplog.records)


async def test_loop_runs_at_interval_survives_exception_and_cancels(monkeypatch):
    db = FakeDB([RuntimeError("boom"), 1, 0, 0, 0, 0, 0, 0])
    reaper = SessionReaper(db, interval_s=0.02)  # type: ignore[arg-type]

    real_sleep = asyncio.sleep
    delays: list[float] = []
    enough = asyncio.Event()

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)
        if db.calls >= 3:
            enough.set()
        await real_sleep(0)

    monkeypatch.setattr("transport.session_reaper.asyncio.sleep", fake_sleep)

    reaper.start()
    await asyncio.wait_for(enough.wait(), timeout=10)
    task = reaper._task
    await reaper.stop()
    monkeypatch.undo()

    assert db.calls >= 3
    assert delays and all(d == 0.02 for d in delays)  # cadence is the configured interval
    assert task is not None and task.done()
    assert reaper._task is None
    calls = db.calls
    await asyncio.sleep(0.05)
    assert db.calls == calls
    await reaper.stop()  # idempotent


def test_interval_env_configuration(monkeypatch):
    db = FakeDB([])
    for bad in ("inf", "1e999", "nan", "-5", "0"):
        monkeypatch.setenv("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S", bad)
        assert SessionReaper(db).interval_s == 1800.0  # type: ignore[arg-type]
    monkeypatch.setenv("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S", "120")
    assert SessionReaper(db).interval_s == 120.0  # type: ignore[arg-type]
    monkeypatch.setenv("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S", "bad")
    assert SessionReaper(db).interval_s == 1800.0  # type: ignore[arg-type]
    monkeypatch.delenv("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S")
    assert SessionReaper(db).interval_s == 1800.0  # type: ignore[arg-type]
