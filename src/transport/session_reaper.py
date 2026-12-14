"""Periodic reaping of stale 'active' sessions (issue #283).

The startup sweep alone leaves read-only, crashed and killed sessions 'active'
for as long as the server stays up. This runs the same sweep on an interval.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from persistence.base import DatabaseBackend as Database

logger = logging.getLogger(__name__)

DEFAULT_REAP_INTERVAL_S = 1800.0


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value > 0 else default


class SessionReaper:
    """Marks stale 'active' sessions 'abandoned' periodically."""

    def __init__(self, database: Database, interval_s: float | None = None) -> None:
        self._database = database
        self.interval_s = (
            interval_s
            if interval_s is not None
            else _env_float("SESSION_INTELLIGENCE_SESSION_REAP_INTERVAL_S", DEFAULT_REAP_INTERVAL_S)
        )
        self._task: asyncio.Task[None] | None = None

    async def reap_once(self) -> int:
        """Run one sweep (sessions, then stale executions). Never raises."""
        try:
            reaped = await self._database.reap_abandoned_sessions()
        except Exception:
            logger.warning("Periodic session reap failed", exc_info=True)
            return 0
        if reaped:
            logger.info(f"Reaped {reaped} abandoned session(s) (status: active -> abandoned)")
        try:
            reaped_executions = await self._database.reap_stale_executions()
        except Exception:
            logger.warning("Periodic stale-execution reap failed", exc_info=True)
        else:
            if reaped_executions:
                logger.info(f"Reaped {reaped_executions} stale execution(s)")
        return reaped

    def start(self) -> None:
        """Start the periodic task (idempotent). Requires a running loop."""
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._run(), name="session-reaper")

    async def stop(self) -> None:
        """Cancel the periodic task and wait for it to finish."""
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            await self.reap_once()
