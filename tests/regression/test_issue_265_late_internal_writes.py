"""
Regression tests for issue #265: internal-agent steps recorded after a session
ended must not leave RUNNING rows.

https://github.com/Claire-s-Monster/session-intelligence/issues/265

A step for task-manager/bash-executor arriving after finalize is folded into
ONE already-INDETERMINATE execution per agent name; the session is not
reopened and the step is not dropped.
"""

import pytest

from core.session_engine import SessionIntelligenceEngine
from models.session_models import ExecutionStatus, SessionStatus
from persistence.sqlite import SQLiteBackend


@pytest.fixture
async def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")
    db = SQLiteBackend(db_path=str(tmp_path / "issue265.db"))
    await db.initialize()
    eng = SessionIntelligenceEngine(
        repository_path=str(tmp_path),
        use_filesystem=False,
        database=db,
    )
    yield eng
    await db.close()


async def _step(engine, session_id: str, agent_name: str, command: str = "ls"):
    return await engine.session_track_execution(
        session_id=session_id,
        agent_name=agent_name,
        step_data={"phase": "pre_tool", "command": command},
    )


async def _finalized_session(engine) -> str:
    """Session with a RUNNING bash-executor row, then finalized."""
    first = await engine.session_track_execution(
        session_id=None,
        agent_name="bash-executor",
        step_data={"phase": "pre_tool", "command": "pwd"},
        allow_unbound=True,
    )
    session_id = first.session_id
    result = await engine.session_manage_lifecycle(operation="finalize", session_id=session_id)
    assert result.status == "success"
    return session_id


def _executions(engine, session_id: str, name: str):
    return [a for a in engine.session_cache[session_id].agents_executed if a.agent_name == name]


def _late(engine, session_id: str, name: str):
    session = engine.session_cache[session_id]
    return [
        a
        for a in _executions(engine, session_id, name)
        if session.completed is not None and a.started >= session.completed
    ]


@pytest.mark.regression
async def test_late_internal_step_goes_to_one_indeterminate_row(engine):
    session_id = await _finalized_session(engine)

    await _step(engine, session_id, "bash-executor", "late-1")

    session = engine.session_cache[session_id]
    assert session.status == SessionStatus.COMPLETED
    rows = _executions(engine, session_id, "bash-executor")
    assert not [r for r in rows if r.status == ExecutionStatus.RUNNING]
    late = _late(engine, session_id, "bash-executor")
    assert len(late) == 1
    assert late[0].status == ExecutionStatus.INDETERMINATE
    assert late[0].completed is not None
    assert len(late[0].execution_steps) == 1
    assert [c.command for c in late[0].execution_steps[0].commands_executed] == ["late-1"]
    assert late[0].completed >= late[0].started


@pytest.mark.regression
async def test_three_late_steps_reuse_one_row(engine):
    session_id = await _finalized_session(engine)

    for i in range(3):
        await _step(engine, session_id, "bash-executor", f"late-{i}")

    late = _late(engine, session_id, "bash-executor")
    assert len(late) == 1
    assert len(late[0].execution_steps) == 3
    assert [s.step_number for s in late[0].execution_steps] == [1, 2, 3]
    assert [[c.command for c in s.commands_executed] for s in late[0].execution_steps] == [
        ["late-0"],
        ["late-1"],
        ["late-2"],
    ]
    assert late[0].status == ExecutionStatus.INDETERMINATE
    assert engine.session_cache[session_id].status == SessionStatus.COMPLETED


@pytest.mark.regression
async def test_late_stop_stays_indeterminate_and_row_is_reused(engine):
    session_id = await _finalized_session(engine)

    await _step(engine, session_id, "bash-executor", "late-0")
    await engine.session_track_execution(
        session_id=session_id,
        agent_name="bash-executor",
        step_data={"phase": "agent_stop", "agent_type": "internal", "success": True},
    )
    await _step(engine, session_id, "bash-executor", "late-2")

    late = _late(engine, session_id, "bash-executor")
    assert len(late) == 1
    assert late[0].status == ExecutionStatus.INDETERMINATE
    assert len(late[0].execution_steps) == 3


@pytest.mark.regression
async def test_abandoned_session_without_completed_does_not_reuse_history(engine):
    session_id = await _finalized_session(engine)
    # First late step loads the session back into the cache and creates an
    # INDETERMINATE row that now plays the part of pre-abandonment history.
    await _step(engine, session_id, "bash-executor", "history")
    session = engine.session_cache[session_id]
    session.status = SessionStatus.ABANDONED
    session.completed = None
    history = _executions(engine, session_id, "bash-executor")[-1]
    assert history.status == ExecutionStatus.INDETERMINATE
    before = len(history.execution_steps)

    await _step(engine, session_id, "bash-executor", "late-0")
    await _step(engine, session_id, "bash-executor", "late-1")

    rows = _executions(engine, session_id, "bash-executor")
    assert len(history.execution_steps) == before
    assert len(rows[-1].execution_steps) == 2
    assert rows[-1] is not history
    assert rows[-1].status == ExecutionStatus.INDETERMINATE


@pytest.mark.regression
async def test_active_session_internal_step_creates_running_row(engine):
    first = await engine.session_track_execution(
        session_id=None,
        agent_name="bash-executor",
        step_data={"phase": "pre_tool", "command": "pwd"},
        allow_unbound=True,
    )
    await _step(engine, first.session_id, "bash-executor", "again")

    rows = _executions(engine, first.session_id, "bash-executor")
    assert len(rows) == 1
    assert rows[0].status == ExecutionStatus.RUNNING
    assert len(rows[0].execution_steps) == 2


@pytest.mark.regression
async def test_non_internal_agent_into_completed_session_unchanged(engine):
    session_id = await _finalized_session(engine)

    await engine.session_track_execution(
        session_id=session_id,
        agent_name="regular-agent",
        step_data={"phase": "agent_start", "agent_type": "real-type"},
    )

    rows = _executions(engine, session_id, "regular-agent")
    assert len(rows) == 1
    assert rows[0].status == ExecutionStatus.RUNNING


@pytest.mark.regression
async def test_two_internal_names_get_one_late_row_each(engine):
    session_id = await _finalized_session(engine)

    for name in ("bash-executor", "task-manager"):
        for i in range(2):
            await _step(engine, session_id, name, f"{name}-{i}")

    for name in ("bash-executor", "task-manager"):
        late = _late(engine, session_id, name)
        assert len(late) == 1
        assert late[0].status == ExecutionStatus.INDETERMINATE
        assert len(late[0].execution_steps) == 2
