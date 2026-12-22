"""Regression tests for issue #284: link a session to the one it replaced.

`session_manage_lifecycle(create, previous_session_id=..., start_source=...)`
stores the link as metadata.parent_session (first link wins), keeps the other
hook metadata in custom_attributes, and never touches the predecessor row.

https://github.com/Claire-s-Monster/session-intelligence/issues/284
"""

from __future__ import annotations

import os
import uuid

import pytest

from core.session_engine import SessionIntelligenceEngine
from lean_mcp_interface import LeanMCPInterface
from persistence.postgresql import PostgreSQLBackend
from persistence.sqlite import SQLiteBackend

OLD = "sess-old-0001"
NEW = "sess-new-0002"
NEWER = "sess-new-0003"
PROJECT = "chain-project"

try:
    from tests.persistence.conftest import POSTGRES_AVAILABLE
except ImportError:  # pragma: no cover
    POSTGRES_AVAILABLE = False


@pytest.fixture
async def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")
    db = SQLiteBackend(db_path=str(tmp_path / "issue284.db"))
    await db.initialize()
    eng = SessionIntelligenceEngine(
        repository_path=str(tmp_path), use_filesystem=False, database=db
    )
    yield eng
    await db.close()


async def _create(eng, session_id, **kwargs):
    result = await eng.session_manage_lifecycle(
        "create", project_name=PROJECT, session_id=session_id, **kwargs
    )
    assert result.status == "success", result.message
    return result


async def _stored_metadata(eng, session_id):
    eng.session_cache.pop(session_id, None)
    row = await eng.database.get_session(session_id)
    assert row is not None
    return row["metadata"]


def _kinds(result):
    return [w["kind"] for w in result.warnings]


@pytest.mark.regression
async def test_link_stored_on_create(engine):
    await _create(engine, OLD)

    result = await _create(engine, NEW, previous_session_id=OLD, start_source="clear")

    assert result.warnings == []
    assert result.session_data.metadata.parent_session == OLD
    meta = await _stored_metadata(engine, NEW)
    assert meta["parent_session"] == OLD
    assert meta["custom_attributes"]["start_source"] == "clear"


@pytest.mark.regression
async def test_link_stored_on_adopt_and_in_compact_result(engine):
    await _create(engine, OLD)
    await _create(engine, NEW)

    result = await _create(engine, NEW, previous_session_id=OLD, start_source="compact")

    assert result.warnings == []
    assert result.session_data["previous_session_id"] == OLD
    meta = await _stored_metadata(engine, NEW)
    assert meta["parent_session"] == OLD
    assert meta["custom_attributes"]["start_source"] == "compact"


@pytest.mark.regression
async def test_top_level_fields_on_every_outcome(engine):
    await _create(engine, OLD)

    plain = await _create(engine, "sess-plain")
    assert plain.previous_session_id is None
    assert plain.start_source is None
    assert plain.model_dump()["previous_session_id"] is None

    fresh = await _create(engine, NEW, previous_session_id=OLD, start_source="clear")
    assert (fresh.previous_session_id, fresh.start_source) == (OLD, "clear")

    adopted = await _create(engine, NEW)
    assert (adopted.previous_session_id, adopted.start_source) == (OLD, "clear")

    for op in ("validate", "finalize"):
        res = await engine.session_manage_lifecycle(op, session_id=NEW)
        assert (res.previous_session_id, res.start_source) == (OLD, "clear"), op


@pytest.mark.regression
async def test_adopt_without_link_reports_null(engine):
    await _create(engine, NEW)

    result = await _create(engine, NEW)

    assert result.session_data["previous_session_id"] is None


@pytest.mark.regression
async def test_first_link_wins_and_conflict_warns(engine):
    await _create(engine, OLD)
    await _create(engine, NEWER)
    await _create(engine, NEW, previous_session_id=OLD)

    result = await _create(engine, NEW, previous_session_id=NEWER)

    assert _kinds(result) == ["previous_session_conflict"]
    assert result.session_data["previous_session_id"] == OLD
    assert (await _stored_metadata(engine, NEW))["parent_session"] == OLD


@pytest.mark.regression
async def test_same_link_again_is_silent(engine):
    await _create(engine, OLD)
    await _create(engine, NEW, previous_session_id=OLD)

    result = await _create(engine, NEW, previous_session_id=OLD)

    assert result.warnings == []


@pytest.mark.regression
async def test_self_link_warns_and_is_not_stored(engine):
    result = await _create(engine, NEW, previous_session_id=NEW)

    assert _kinds(result) == ["previous_session_self"]
    assert (await _stored_metadata(engine, NEW)).get("parent_session") is None


@pytest.mark.regression
async def test_unknown_predecessor_warns_on_create_and_adopt(engine):
    created = await _create(engine, NEW, previous_session_id="no-such-session")
    adopted = await _create(engine, NEW, previous_session_id="no-such-session")

    assert _kinds(created) == ["previous_session_unknown"]
    assert _kinds(adopted) == ["previous_session_unknown"]
    assert (await _stored_metadata(engine, NEW)).get("parent_session") is None


@pytest.mark.regression
async def test_predecessor_row_is_not_modified(engine):
    await _create(engine, OLD)
    fin = await engine.session_manage_lifecycle("finalize", session_id=OLD)
    assert fin.status == "success"
    engine.session_cache.pop(OLD, None)
    before = await engine.database.get_session(OLD)

    await _create(engine, NEW, previous_session_id=OLD, start_source="resume")

    after = await engine.database.get_session(OLD)
    assert after == before
    assert after["status"] == "completed"


@pytest.mark.regression
async def test_dashboard_shows_both_directions(engine):
    await _create(engine, OLD)
    await _create(engine, NEW, previous_session_id=OLD)
    await _create(engine, NEWER, previous_session_id=OLD)

    old_dash = await engine.session_get_dashboard(session_id=OLD)
    new_dash = await engine.session_get_dashboard(session_id=NEW)

    assert old_dash.metrics["previous_session_id"] is None
    assert set(old_dash.metrics["successor_session_ids"]) == {NEW, NEWER}
    assert new_dash.metrics["previous_session_id"] == OLD
    assert new_dash.metrics["successor_session_ids"] == []


@pytest.mark.regression
async def test_successor_lookup_is_newest_first_and_limited(engine):
    await _create(engine, OLD)
    for i in range(3):
        await _create(engine, f"kid-{i}", previous_session_id=OLD)

    ids = await engine.database.list_successor_session_ids(OLD, 2)

    assert len(ids) == 2
    full = await engine.database.list_successor_session_ids(OLD)
    assert full == ["kid-2", "kid-1", "kid-0"]
    assert ids == ["kid-2", "kid-1"]


@pytest.mark.regression
async def test_extra_hook_metadata_kept_on_create(engine):
    result = await _create(
        engine,
        NEW,
        metadata={"claude_session_id": "abc", "permission_mode": "plan", "git_branch": "main"},
    )

    attrs = result.session_data.metadata.custom_attributes
    assert attrs["claude_session_id"] == "abc"
    assert attrs["permission_mode"] == "plan"
    assert "git_branch" not in attrs
    meta = await _stored_metadata(engine, NEW)
    assert meta["git_branch"] == "main"
    assert meta["custom_attributes"]["claude_session_id"] == "abc"


@pytest.mark.regression
async def test_adopt_merges_metadata_without_overwriting(engine):
    await _create(engine, NEW, metadata={"claude_session_id": "first"})

    await _create(engine, NEW, metadata={"claude_session_id": "second", "folder_name": "demo"})

    attrs = (await _stored_metadata(engine, NEW))["custom_attributes"]
    assert attrs["claude_session_id"] == "first"
    assert attrs["folder_name"] == "demo"


@pytest.mark.regression
def test_schema_declares_new_params(engine):
    interface = LeanMCPInterface(engine)
    good = {"operation": "create", "previous_session_id": OLD, "start_source": "clear"}
    props = interface.tool_registry["session_manage_lifecycle"]["schema"]["properties"]

    assert interface.validate_tool_parameters("session_manage_lifecycle", good) is None
    assert props["start_source"]["enum"] == ["startup", "clear", "compact", "resume"]


@pytest.mark.regression
async def test_bad_start_source_is_warned_and_not_stored(engine):
    # The shared validator checks parameter names only, not enum values, so the
    # engine itself rejects an unknown start_source.
    result = await _create(engine, NEW, start_source="reboot")

    assert _kinds(result) == ["start_source_invalid"]
    assert "start_source" not in (await _stored_metadata(engine, NEW))["custom_attributes"]


@pytest.mark.regression
async def test_explicit_start_source_beats_metadata_and_bad_metadata_is_dropped(engine):
    result = await _create(engine, NEW, start_source="clear", metadata={"start_source": "resume"})
    assert result.start_source == "clear"

    bad = await _create(engine, "kid-bad", metadata={"start_source": 5})
    assert _kinds(bad) == ["start_source_invalid"]
    assert "start_source" not in (await _stored_metadata(engine, "kid-bad"))["custom_attributes"]


@pytest.mark.regression
async def test_postgres_successor_query_uses_metadata_path():
    seen = {}

    class _Conn:
        async def fetch(self, sql, *args):
            seen["sql"], seen["args"] = sql, args
            return [{"id": "kid-b"}, {"id": "kid-a"}]

    class _Acq:
        async def __aenter__(self):
            return _Conn()

        async def __aexit__(self, *a):
            return False

    class _Pool:
        def acquire(self):
            return _Acq()

    backend = PostgreSQLBackend(dsn="postgresql://localhost/fake_issue_284")
    backend._pool = _Pool()  # type: ignore[assignment]

    ids = await backend.list_successor_session_ids(OLD, 20)

    assert ids == ["kid-b", "kid-a"]
    assert "metadata->>'parent_session' = $1" in seen["sql"]
    assert "ORDER BY started_at DESC" in seen["sql"]
    assert "LIMIT $2" in seen["sql"]
    assert seen["args"] == (OLD, 20)


@pytest.fixture
async def pg_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")
    db = PostgreSQLBackend(dsn=os.environ["POSTGRES_DSN"])
    await db.initialize()
    eng = SessionIntelligenceEngine(
        repository_path=str(tmp_path), use_filesystem=False, database=db
    )
    tag = uuid.uuid4().hex[:8]
    eng.test_ids = [f"pg284-{tag}-{n}" for n in ("old", "a", "b")]
    yield eng
    async with db._pool.acquire() as conn:
        await conn.execute("DELETE FROM sessions WHERE id = ANY($1::text[])", eng.test_ids)
    await db.close()


@pytest.mark.regression
@pytest.mark.postgresql
@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="PostgreSQL not available")
async def test_real_pg_link_round_trip_and_successors(pg_engine):
    old, a, b = pg_engine.test_ids
    await _create(pg_engine, old)
    await _create(pg_engine, a, previous_session_id=old, start_source="clear")
    await _create(pg_engine, b, previous_session_id=old, start_source="compact")

    meta = await _stored_metadata(pg_engine, a)
    assert meta["parent_session"] == old
    assert meta["custom_attributes"]["start_source"] == "clear"

    ids = await pg_engine.database.list_successor_session_ids(old, 20)
    assert ids == [b, a]
    assert await pg_engine.database.list_successor_session_ids(old, 1) == [b]
    assert await pg_engine.database.list_successor_session_ids(a, 20) == []

    dash = await pg_engine.session_get_dashboard(session_id=old)
    assert dash.metrics["successor_session_ids"] == [b, a]
