"""Per-agent stats and recent_agents group/display by agent type.

Claude Code hooks send a per-run id as agent_name and the subagent type in
step_data.agent_type. agent_name stays per-run (start/stop pairing); stats
and listings key on display_agent_key(agent_type, agent_name).
"""

import uuid
from datetime import UTC, datetime

import pytest

from core.session_engine import SessionIntelligenceEngine
from models.session_models import display_agent_key
from persistence.sqlite import SQLiteBackend


@pytest.mark.regression
@pytest.mark.parametrize(
    ("agent_type", "agent_name", "expected"),
    [
        ("micro-survey", "a250625f36c220980", "micro-survey"),
        ("unknown", "a250625f36c220980", "a250625f36c220980"),
        ("internal", "run-1", "run-1"),
        ("", "run-1", "run-1"),
        (None, "run-1", "run-1"),
        (None, None, "unknown"),
        ("focused", "bash-executor", "bash-executor"),
        ("internal", "task-manager", "task-manager"),
    ],
)
def test_display_agent_key(agent_type, agent_name, expected):
    assert display_agent_key(agent_type, agent_name) == expected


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


def _execution_dict(session_id: str, agent_name: str, agent_type: str | None) -> dict:
    return {
        "id": f"exec-{uuid.uuid4().hex[:8]}",
        "session_id": session_id,
        "agent_name": agent_name,
        "agent_type": agent_type,
        "started_at": datetime.now(UTC).isoformat(),
        "completed_at": datetime.now(UTC).isoformat(),
        "status": "success",
        "execution_steps": [],
        "performance": {},
        "errors": [],
    }


@pytest.fixture
async def backend(tmp_path):
    db = SQLiteBackend(str(tmp_path / "grp.db"))
    await db.initialize()
    yield db
    await db.close()


@pytest.mark.regression
async def test_get_agent_stats_groups_runs_by_type(backend):
    session = _session_dict()
    await backend.save_session(session)
    sid = session["id"]
    await backend.save_agent_execution(_execution_dict(sid, "a111", "micro-survey"))
    await backend.save_agent_execution(_execution_dict(sid, "a222", "micro-survey"))
    await backend.save_agent_execution(_execution_dict(sid, "a333", "unknown"))

    stats = await backend.get_agent_stats(time_window_hours=168)
    by_key = {a["agent_type"]: a for a in stats["agents"]}

    assert by_key["micro-survey"]["invocations"] == 2
    assert by_key["a333"]["invocations"] == 1
    assert "a111" not in by_key
    assert "a222" not in by_key


@pytest.fixture
async def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")
    db = SQLiteBackend(db_path=str(tmp_path / "engine.db"))
    await db.initialize()
    eng = SessionIntelligenceEngine(
        repository_path=str(tmp_path),
        use_filesystem=False,
        database=db,
    )
    yield eng
    await db.close()


async def _run(engine, session_id, run_id, agent_type):
    start = await engine.session_track_execution(
        session_id=session_id,
        agent_name=run_id,
        step_data={"phase": "agent_start", "agent_type": agent_type},
        allow_unbound=True,
    )
    sid = start.session_id
    await engine.session_track_execution(
        session_id=sid,
        agent_name=run_id,
        step_data={"phase": "agent_stop", "agent_type": agent_type, "success": True},
        allow_unbound=True,
    )
    return sid


async def _flush(engine, session_id):
    """Persist the cached session and its executions (the engine saves lazily)."""
    session = engine.session_cache[session_id]
    execs = []
    for a in session.agents_executed:
        data = a.model_dump(mode="python")
        data["id"] = a.execution_id
        data["session_id"] = session_id
        execs.append(data)
    await engine.database.persist_batch([session.model_dump(mode="python")], [], execs)


@pytest.mark.regression
async def test_engine_stats_and_recent_agents_use_type(engine):
    sid = await _run(engine, None, "a250625f36c220980", "micro-survey")
    await _run(engine, sid, "a999999999999999", "micro-survey")
    await _flush(engine, sid)

    stats = await engine.session_agent_stats(time_window_hours=168)
    entries = {a["agent_type"]: a for a in stats["agent_stats"]}
    assert entries["micro-survey"]["invocations"] == 2

    compact = engine._compact_session_data(engine.session_cache[sid])
    recent = compact["recent_agents"]
    assert {r["display_name"] for r in recent} == {"micro-survey"}
    assert {r["agent_name"] for r in recent} == {"a250625f36c220980", "a999999999999999"}
    assert {r["agent_type"] for r in recent} == {"micro-survey"}


@pytest.mark.regression
async def test_stop_time_type_backfill_persists(engine):
    start = await engine.session_track_execution(
        session_id=None,
        agent_name="a42",
        step_data={"phase": "agent_start"},
        allow_unbound=True,
    )
    await engine.session_track_execution(
        session_id=start.session_id,
        agent_name="a42",
        step_data={"phase": "agent_stop", "agent_type": "micro-survey", "success": True},
        allow_unbound=True,
    )
    await _flush(engine, start.session_id)
    rows = await engine.database.query_agent_executions(session_id=start.session_id)
    assert [r["agent_type"] for r in rows] == ["micro-survey"]


@pytest.mark.regression
async def test_internal_placeholder_type_is_backfilled_at_stop(engine):
    start = await engine.session_track_execution(
        session_id=None,
        agent_name="a43",
        step_data={"phase": "agent_start", "agent_type": "internal"},
        allow_unbound=True,
    )
    await engine.session_track_execution(
        session_id=start.session_id,
        agent_name="a43",
        step_data={"phase": "agent_stop", "agent_type": "micro-survey", "success": True},
        allow_unbound=True,
    )
    execs = engine.session_cache[start.session_id].agents_executed
    assert [a.agent_type for a in execs] == ["micro-survey"]


@pytest.mark.regression
async def test_session_get_steps_filters_by_type_or_name(engine):
    sid = await _run(engine, None, "a250625f36c220980", "micro-survey")
    await _run(engine, sid, "other-run", "focused-code-modifier")

    by_type = await engine.session_get_steps(sid, agent_name="micro-survey")
    assert by_type["total"] > 0
    assert {s["agent_name"] for s in by_type["steps"]} == {"a250625f36c220980"}

    by_name = await engine.session_get_steps(sid, agent_name="other-run")
    assert {s["agent_name"] for s in by_name["steps"]} == {"other-run"}
