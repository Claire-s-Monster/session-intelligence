"""PostgreSQL agent_type CASE logic in the agent_executions upsert and append paths."""

import json
import os

import pytest

from tests.persistence.conftest import POSTGRES_AVAILABLE
from tests.persistence.contract_tests import _agent_execution, _session

pytestmark = [
    pytest.mark.postgresql,
    pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="PostgreSQL not available"),
]


@pytest.fixture
async def backend():
    from persistence.postgresql import PostgreSQLBackend

    db = PostgreSQLBackend(dsn=os.environ["POSTGRES_DSN"])
    await db.initialize()
    yield db
    await db.close()


async def _stored_type(backend, session_id: str) -> str | None:
    rows = await backend.query_agent_executions(session_id=session_id)
    assert len(rows) == 1
    return rows[0]["agent_type"]


async def _seed(backend, agent_type: str | None) -> dict:
    s = _session()
    await backend.save_session(s)
    e = _agent_execution(session_id=s["id"])
    e["agent_type"] = agent_type
    e["execution_steps"] = [{"n": 1}]
    await backend.save_agent_execution(e)
    return e


@pytest.mark.parametrize("incoming", [None, "", "unknown", "internal"])
async def test_upsert_keeps_real_type(backend, incoming):
    e = await _seed(backend, "micro-survey")
    await backend.save_agent_execution({**e, "agent_type": incoming})
    assert await _stored_type(backend, e["session_id"]) == "micro-survey"


@pytest.mark.parametrize("stored", ["unknown", None])
async def test_upsert_replaces_placeholder_with_real_type(backend, stored):
    e = await _seed(backend, stored)
    await backend.save_agent_execution({**e, "agent_type": "focused-code-modifier"})
    assert await _stored_type(backend, e["session_id"]) == "focused-code-modifier"


async def test_append_backfills_unknown_with_real_type(backend):
    e = await _seed(backend, "unknown")
    await backend.save_agent_execution(
        {**e, "agent_type": "micro-survey", "_append_from": 1, "_append_steps": [{"n": 2}]}
    )
    rows = await backend.query_agent_executions(session_id=e["session_id"])
    assert rows[0]["agent_type"] == "micro-survey"
    assert len(json.loads(rows[0]["execution_steps"])) == 2


@pytest.mark.parametrize("incoming", ["internal", "unknown", None])
async def test_append_keeps_stored_type(backend, incoming):
    e = await _seed(backend, "micro-survey")
    await backend.save_agent_execution(
        {**e, "agent_type": incoming, "_append_from": 1, "_append_steps": [{"n": 2}]}
    )
    rows = await backend.query_agent_executions(session_id=e["session_id"])
    assert rows[0]["agent_type"] == "micro-survey"
    assert len(json.loads(rows[0]["execution_steps"])) == 2
