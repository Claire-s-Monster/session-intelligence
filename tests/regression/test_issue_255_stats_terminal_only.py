"""
Regression tests for issue #255: get_agent_stats counted non-terminal rows
('running', 'pending', ...) as invocations, inflating counts and deflating
success_rate.

https://github.com/Claire-s-Monster/session-intelligence/issues/255

Fix: only statuses in models.session_models.TERMINAL_EXECUTION_STATUSES count
as invocations (both backends); non-terminal rows are reported separately as
"in_progress". 'abandoned' stays excluded, 'indeterminate' stays separate.

PostgreSQL coverage: not added, following the precedent of the #171/#70
regression tests (no PG fixture for get_agent_stats; PG shares the same
TERMINAL_EXECUTION_STATUSES constant and aggregation shape).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest

from core.session_engine import SessionIntelligenceEngine
from models.session_models import TERMINAL_EXECUTION_STATUSES, ExecutionStatus
from persistence.sqlite import SQLiteBackend

AGENT_NAME = "focused-code-modifier"
AGENT_TYPE = "focused"


def _session_dict() -> dict:
    return {
        "id": f"session-{uuid.uuid4().hex[:8]}",
        "started_at": datetime.now(UTC).isoformat(),
        "ended_at": None,
        "project_path": "/tmp/proj",
        "project_name": "proj",
        "mode": "local",
        "status": "active",
        "metadata": {},
        "performance_metrics": {},
        "health_status": {},
    }


def _execution_dict(*, session_id: str, status: str) -> dict:
    now = datetime.now(UTC).isoformat()
    return {
        "id": f"exec-{uuid.uuid4().hex[:8]}",
        "session_id": session_id,
        "agent_name": AGENT_NAME,
        "agent_type": AGENT_TYPE,
        "started_at": now,
        "completed_at": now,
        "status": status,
        "execution_steps": [],
        "performance": {},
        "errors": [],
    }


async def _seed(db: SQLiteBackend) -> None:
    session = _session_dict()
    await db.save_session(session)
    for status in ("success", "error", "running", "pending", "indeterminate", "abandoned"):
        await db.save_agent_execution(_execution_dict(session_id=session["id"], status=status))


@pytest.mark.regression
class TestStatsTerminalOnly:
    @pytest.fixture
    async def backend(self, tmp_path):
        db = SQLiteBackend(str(tmp_path / "test.db"))
        await db.initialize()
        yield db
        await db.close()

    def test_terminal_set_excludes_non_terminal_and_special(self):
        for status in (
            ExecutionStatus.PENDING,
            ExecutionStatus.RUNNING,
            ExecutionStatus.INDETERMINATE,
            ExecutionStatus.ABANDONED,
        ):
            assert status.value not in TERMINAL_EXECUTION_STATUSES
        assert {"success", "error"} <= TERMINAL_EXECUTION_STATUSES

    async def test_only_terminal_rows_are_invocations(self, backend):
        await _seed(backend)

        stats = await backend.get_agent_stats(time_window_hours=168)
        entry = next(a for a in stats["agents"] if a["agent_type"] == AGENT_TYPE)

        assert entry["invocations"] == 2
        assert entry["successes"] == 1
        assert entry["failures"] == 1
        assert entry["in_progress"] == 2
        assert entry["indeterminate"] == 1

    async def test_success_rate_over_terminal_rows(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")
        db = SQLiteBackend(str(tmp_path / "engine.db"))
        await db.initialize()
        try:
            engine = SessionIntelligenceEngine(
                repository_path=str(tmp_path), use_filesystem=False, database=db
            )
            await _seed(db)

            result = await engine.session_agent_stats(time_window_hours=168)
            entry = next(a for a in result["agent_stats"] if a["agent_type"] == AGENT_TYPE)

            assert entry["invocations"] == 2
            assert entry["in_progress"] == 2
            assert entry["success_rate"] == 0.5
        finally:
            await db.close()

    async def test_only_running_rows_zero_invocations(self, backend):
        session = _session_dict()
        await backend.save_session(session)
        for _ in range(3):
            await backend.save_agent_execution(
                _execution_dict(session_id=session["id"], status="running")
            )

        stats = await backend.get_agent_stats(time_window_hours=168)
        entry = next(a for a in stats["agents"] if a["agent_type"] == AGENT_TYPE)

        assert entry["invocations"] == 0
        assert entry["in_progress"] == 3
