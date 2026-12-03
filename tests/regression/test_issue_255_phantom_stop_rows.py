"""
Regression tests for issue #255: phantom evidence-free `agent_stop` rows.

https://github.com/Claire-s-Monster/session-intelligence/issues/255

A SubagentStop with no prior start and no evidence (outcome indeterminate,
no tools, no errors) is ignored regardless of agent_type, like the typeless
#108 guard. A stop carrying evidence, or for an agent that already has an
execution, is still recorded.
"""

import uuid

import pytest

from core.session_engine import SessionIntelligenceEngine
from models.session_models import ExecutionStatus
from persistence.sqlite import SQLiteBackend


@pytest.fixture
async def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")
    db = SQLiteBackend(db_path=str(tmp_path / "issue255.db"))
    await db.initialize()
    eng = SessionIntelligenceEngine(
        repository_path=str(tmp_path),
        use_filesystem=False,
        database=db,
    )
    yield eng
    await db.close()


async def _seed_session(engine) -> str:
    result = await engine.session_track_execution(
        session_id=None,
        agent_name="seed-agent",
        step_data={"phase": "agent_start", "agent_type": "real-type"},
        allow_unbound=True,
    )
    return result.session_id


def _executions(engine, session_id: str, name: str):
    return [a for a in engine.session_cache[session_id].agents_executed if a.agent_name == name]


@pytest.mark.regression
@pytest.mark.parametrize("agent_type", ["orchestrator", "micro-survey"])
async def test_evidence_free_typed_stop_with_no_start_is_ignored(engine, agent_type):
    session_id = await _seed_session(engine)

    result = await engine.session_track_execution(
        session_id=session_id,
        agent_name="phantom",
        step_data={
            "phase": "agent_stop",
            "agent_type": agent_type,
            "success": None,
            "tools_used": [],
            "error_count": 0,
        },
    )

    assert result.status == "ignored-no-start"
    assert result.step_id == "ignored"
    assert _executions(engine, session_id, "phantom") == []


@pytest.mark.regression
async def test_stop_with_no_start_but_evidence_is_recorded(engine):
    session_id = await _seed_session(engine)

    result = await engine.session_track_execution(
        session_id=session_id,
        agent_name="real-no-start",
        step_data={
            "phase": "agent_stop",
            "agent_type": "orchestrator",
            "success": True,
            "tools_used": ["Read"],
        },
    )

    assert result.status == "success"
    executions = _executions(engine, session_id, "real-no-start")
    assert len(executions) == 1
    assert executions[0].status == ExecutionStatus.SUCCESS


@pytest.mark.regression
async def test_stop_with_no_start_and_only_errors_is_recorded(engine):
    session_id = await _seed_session(engine)

    result = await engine.session_track_execution(
        session_id=session_id,
        agent_name="errored-no-start",
        step_data={"phase": "agent_stop", "agent_type": "orchestrator", "error_count": 2},
    )

    assert result.status == "success"
    assert len(_executions(engine, session_id, "errored-no-start")) == 1


@pytest.mark.regression
async def test_stop_with_no_start_and_only_tool_count_is_recorded(engine):
    session_id = await _seed_session(engine)

    result = await engine.session_track_execution(
        session_id=session_id,
        agent_name="counted-no-start",
        step_data={"phase": "agent_stop", "agent_type": "orchestrator", "tool_count": 3},
    )

    assert result.status == "success"
    assert len(_executions(engine, session_id, "counted-no-start")) == 1


@pytest.mark.regression
async def test_normal_start_then_stop_for_orchestrator_is_success(engine):
    start = await engine.session_track_execution(
        session_id=None,
        agent_name="orch",
        step_data={"phase": "agent_start", "agent_type": "orchestrator"},
        allow_unbound=True,
    )
    stop = await engine.session_track_execution(
        session_id=start.session_id,
        agent_name="orch",
        step_data={
            "phase": "agent_stop",
            "agent_type": "orchestrator",
            "success": True,
            "tools_used": ["Task"],
        },
    )

    assert stop.status == "success"
    executions = _executions(engine, start.session_id, "orch")
    assert len(executions) == 1
    assert executions[0].status == ExecutionStatus.SUCCESS


@pytest.mark.regression
async def test_repeated_evidence_free_stop_appends_to_existing_execution(engine):
    start = await engine.session_track_execution(
        session_id=None,
        agent_name="orch2",
        step_data={"phase": "agent_start", "agent_type": "orchestrator"},
        allow_unbound=True,
    )
    for _ in range(2):
        stop = await engine.session_track_execution(
            session_id=start.session_id,
            agent_name="orch2",
            step_data={"phase": "agent_stop", "agent_type": "orchestrator"},
        )
        assert stop.status == "success"

    executions = _executions(engine, start.session_id, "orch2")
    assert len(executions) == 1
    assert [s.operation for s in executions[0].execution_steps] == [
        "agent_start",
        "agent_stop",
        "agent_stop",
    ]


@pytest.mark.regression
async def test_unknown_type_no_start_108_behaviour_unchanged(engine):
    session_id = await _seed_session(engine)
    result = await engine.session_track_execution(
        session_id=session_id,
        agent_name="ghost",
        step_data={"phase": "agent_stop", "agent_type": "", "success": True},
    )
    assert result.status == "ignored-no-start"
    assert _executions(engine, session_id, "ghost") == []

    fake_session_id = str(uuid.uuid4())
    result2 = await engine.session_track_execution(
        session_id=fake_session_id,
        agent_name="ghost-2",
        step_data={"phase": "agent_stop", "agent_type": "unknown"},
    )
    assert result2.status == "ignored-no-start"
    assert fake_session_id not in engine.session_cache
