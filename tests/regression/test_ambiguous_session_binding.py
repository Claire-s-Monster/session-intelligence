"""
Regression tests: warn when a project_name-only call guesses among several
active sessions (two concurrent Claude Code sessions in one project used to
bind a learning to the newer session silently).

SQLite is exercised for real; no PostgreSQL needed.
"""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from core.session_engine import SessionBindingError, SessionIntelligenceEngine
from persistence.base import get_session_max_age_hours
from persistence.sqlite import SQLiteBackend
from tests.persistence.conftest import POSTGRES_AVAILABLE
from tests.persistence.contract_tests import _session
from tests.persistence.test_postgresql_migration import pg_backend  # noqa: F401

PROJECT = "proj-ambiguous"


@pytest.fixture
async def engine(tmp_path):
    eng = SessionIntelligenceEngine(repository_path=str(tmp_path))
    eng.database = SQLiteBackend(str(tmp_path / "test.db"))
    await eng.database.initialize()
    yield eng
    await eng.database.close()


async def _new_session(engine, name, path=None):
    created = await engine.session_manage_lifecycle(
        "create", project_name=PROJECT, session_name=name, project_path=path
    )
    return created.session_id


def _kinds(warnings):
    return [w["kind"] for w in warnings]


@pytest.mark.regression
class TestAmbiguousSessionBinding:
    async def test_count_matches_active_sessions(self, engine):
        assert await engine.database.count_recent_sessions_by_project(PROJECT) == 0
        await _new_session(engine, "one")
        await _new_session(engine, "two")
        assert await engine.database.count_recent_sessions_by_project(PROJECT) == 2

    async def test_decision_errors_when_several_active(self, engine):
        sid_a = await _new_session(engine, "one")
        sid_b = await _new_session(engine, "two")

        with pytest.raises(SessionBindingError) as exc:
            await engine.session_log_decision("pick one", project_name=PROJECT)

        message = str(exc.value)
        assert "session_log_decision" in message
        assert "2 active sessions" in message
        assert "Session id:" in message
        assert sid_a in message
        assert sid_b in message
        assert "session_name='one'" in message

    async def test_error_lists_at_most_five_candidates(self, engine):
        for i in range(7):
            await _new_session(engine, f"s{i}")

        with pytest.raises(SessionBindingError) as exc:
            await engine.session_log_decision("pick", project_name=PROJECT)

        assert "7 active sessions" in str(exc.value)
        assert str(exc.value).count("session_id=") == 5

    async def test_every_writer_errors_when_several_active(self, engine):
        await _new_session(engine, "one")
        await _new_session(engine, "two")

        with pytest.raises(SessionBindingError, match="session_log_learning"):
            await engine.session_log_learning(
                category="pattern",
                learning_content="guessed binding",
                trigger_context="two sessions",
                project_name=PROJECT,
            )
        with pytest.raises(SessionBindingError, match="session_create_notebook"):
            await engine.session_create_notebook_async(
                project_name=PROJECT, save_to_file=False, save_to_database=False
            )
        with pytest.raises(SessionBindingError, match="session_track_execution"):
            await engine.session_track_execution(
                session_id=None, agent_name="a", step_data={"phase": "x"}, project_name=PROJECT
            )
        with pytest.raises(SessionBindingError, match="session_track_file_operation"):
            await engine.session_track_file_operation(
                operation="edit", file_path="/tmp/x", project_name=PROJECT
            )

    async def test_nothing_written_on_ambiguity(self, engine):
        sid_a = await _new_session(engine, "one")
        sid_b = await _new_session(engine, "two")

        with pytest.raises(SessionBindingError):
            await engine.session_log_decision("pick one", project_name=PROJECT)

        assert await engine.database.query_decisions_by_session(sid_a) == []
        assert await engine.database.query_decisions_by_session(sid_b) == []

    async def test_error_shows_started_timestamps(self, engine):
        await _new_session(engine, "one")
        await _new_session(engine, "two")

        with pytest.raises(SessionBindingError) as exc:
            await engine.session_log_decision("pick one", project_name=PROJECT)

        assert "started_at=None" not in str(exc.value)

    async def test_track_execution_explicit_id_with_other_project_errors(self, engine):
        sid = await _new_session(engine, "one")

        with pytest.raises(SessionBindingError, match="project_name"):
            await engine.session_track_execution(
                session_id=sid,
                agent_name="a",
                step_data={"phase": "x"},
                project_name="other-project",
            )

    async def test_notebook_update_explicit_id_with_other_project_errors(self, engine):
        sid = await _new_session(engine, "one")

        with pytest.raises(SessionBindingError, match="project_name"):
            await engine.session_update_notebook(
                session_id=sid, project_name="other-project", body="x"
            )

    async def test_rejected_mismatch_leaves_no_current_session_or_heal(self, engine, tmp_path):
        sid = await _new_session(engine, "one")
        before = await engine.database.get_session(sid)
        engine._current_session_id = None

        with pytest.raises(SessionBindingError):
            await engine.session_log_decision(
                "d", session_id=sid, project_name="other", project_path=str(tmp_path)
            )

        assert engine._current_session_id is None
        after = await engine.database.get_session(sid)
        assert after["project_path"] == before["project_path"]

    async def test_several_pathless_sessions_error_when_caller_has_path(self, engine, tmp_path):
        await _new_session(engine, "one")
        await _new_session(engine, "two")

        with pytest.raises(SessionBindingError, match="pathless"):
            await engine.session_log_decision("d", project_name=PROJECT, project_path=str(tmp_path))

    async def test_readers_with_project_scope_do_not_error(self, engine):
        await _new_session(engine, "one")
        await _new_session(engine, "two")

        await engine.session_recall(project_name=PROJECT)
        await engine.session_query_notebooks(project_name=PROJECT)
        resolved = await engine._resolve_session_context(
            project_name=PROJECT, create_if_missing=False, set_current=False
        )
        assert "ambiguous_session_binding" in _kinds(resolved.warnings)

    async def test_session_id_wins_with_several_active(self, engine):
        sid = await _new_session(engine, "one")
        await _new_session(engine, "two")

        result = await engine.session_log_decision("explicit", session_id=sid)

        assert result.session_id == sid

    async def test_zero_match_still_creates_session(self, engine):
        result = await engine.session_log_decision("fresh", project_name="proj-none-yet")

        assert result.session_id != "unknown"
        assert result.project_name == "proj-none-yet"

    async def test_single_candidate_binds_without_warning(self, engine):
        sid = await _new_session(engine, "only")

        decision = await engine.session_log_decision("solo", project_name=PROJECT)
        learning = await engine.session_log_learning(
            category="pattern",
            learning_content="solo learning",
            trigger_context="one session",
            project_name=PROJECT,
        )

        assert decision.session_id == sid
        assert learning.learning is not None
        assert learning.learning.source_session_id == sid
        assert await engine.database.count_recent_sessions_by_project(PROJECT) == 1
        assert "ambiguous_session_binding" not in _kinds(decision.warnings)
        assert "ambiguous_session_binding" not in _kinds(learning.warnings)

    async def test_find_active_sessions_by_project_lists_all(self, engine):
        await _new_session(engine, "one")
        await _new_session(engine, "two")

        rows = await engine.database.find_active_sessions_by_project(PROJECT)

        assert len(rows) == 2
        assert {r["session_name"] for r in rows} == {"one", "two"}
        assert await engine.database.find_active_sessions_by_project("other") == []

    async def test_explicit_session_id_with_different_project_name_errors(self, engine, tmp_path):
        sid = await _new_session(engine, "one", str(tmp_path))

        with pytest.raises(SessionBindingError, match="project_name"):
            await engine.session_log_decision("d", session_id=sid, project_name="other-project")

        assert await engine.database.query_decisions_by_session(sid) == []

    async def test_explicit_session_id_with_same_project_name_is_fine(self, engine):
        sid = await _new_session(engine, "one")

        result = await engine.session_log_decision("d", session_id=sid, project_name=PROJECT)

        assert result.session_id == sid

    async def test_unbound_row_is_renamed_by_caller_name(self, engine):
        created = await engine.session_manage_lifecycle("create", session_id="u-282")
        assert created.session_id == "u-282"

        result = await engine.session_log_decision(
            "d", session_id="u-282", project_name="proper-name", project_path="/home/u/proper-name"
        )

        assert result.project_name == "proper-name"
        row = await engine.database.get_session("u-282")
        assert row["project_name"] == "proper-name"

    async def test_explicit_session_id_never_warns(self, engine):
        sid = await _new_session(engine, "one")
        await _new_session(engine, "two")

        result = await engine.session_log_decision("explicit", session_id=sid)

        assert "ambiguous_session_binding" not in _kinds(result.warnings)

    async def test_project_path_scope_narrows_candidates(self, engine, tmp_path):
        path_a, path_b = tmp_path / "a", tmp_path / "b"
        path_a.mkdir()
        path_b.mkdir()
        await _new_session(engine, "a", str(path_a))
        await _new_session(engine, "b", str(path_b))

        result = await engine.session_log_decision(
            "scoped", project_name=PROJECT, project_path=str(path_a)
        )

        assert "ambiguous_session_binding" not in _kinds(result.warnings)


async def _seed_pg(
    db,
    project,
    *,
    path="/tmp/pg-a",
    status="active",
    started_offset_min=0,
    last_seen_age_hours=None,
):
    now = datetime.now(UTC)
    started = now - timedelta(minutes=started_offset_min)
    data = _session(
        session_id=f"s-{uuid.uuid4().hex[:12]}",
        project_name=project,
        project_path=path,
        status=status,
    )
    data["started_at"] = started.isoformat()
    if last_seen_age_hours is not None:
        data["last_seen_at"] = (now - timedelta(hours=last_seen_age_hours)).isoformat()
    await db.save_session(data)
    return data["id"]


@pytest.mark.regression
@pytest.mark.postgresql
@pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="PostgreSQL not available")
class TestPostgresCountRecentSessions:
    async def test_counts_active_sessions(self, pg_backend):  # noqa: F811
        project = f"proj-{uuid.uuid4().hex[:8]}"
        await _seed_pg(pg_backend, project, started_offset_min=2)
        await _seed_pg(pg_backend, project, started_offset_min=1)
        assert await pg_backend.count_recent_sessions_by_project(project) == 2

    async def test_completed_session_not_counted(self, pg_backend):  # noqa: F811
        project = f"proj-{uuid.uuid4().hex[:8]}"
        await _seed_pg(pg_backend, project, started_offset_min=2)
        await _seed_pg(pg_backend, project, started_offset_min=1)
        await _seed_pg(pg_backend, project, status="completed")
        assert await pg_backend.count_recent_sessions_by_project(project) == 2
        assert await pg_backend.count_recent_sessions_by_project(project, status="completed") == 1

    async def test_stale_session_not_counted(self, pg_backend):  # noqa: F811
        project = f"proj-{uuid.uuid4().hex[:8]}"
        await _seed_pg(pg_backend, project)
        stale_age = get_session_max_age_hours() + 1
        await _seed_pg(pg_backend, project, last_seen_age_hours=stale_age)
        assert await pg_backend.count_recent_sessions_by_project(project) == 1

    async def test_project_path_filter_narrows_count(self, pg_backend):  # noqa: F811
        project = f"proj-{uuid.uuid4().hex[:8]}"
        await _seed_pg(pg_backend, project, path="/tmp/pg-a")
        await _seed_pg(pg_backend, project, path="/tmp/pg-a")
        await _seed_pg(pg_backend, project, path="/tmp/pg-b")
        assert await pg_backend.count_recent_sessions_by_project(project) == 3
        assert (
            await pg_backend.count_recent_sessions_by_project(project, project_path="/tmp/pg-a")
            == 2
        )
        assert (
            await pg_backend.count_recent_sessions_by_project(project, project_path="/tmp/pg-b")
            == 1
        )

    async def test_find_active_sessions_matches_count_and_filters(self, pg_backend):  # noqa: F811
        project = f"proj-{uuid.uuid4().hex[:8]}"
        a1 = await _seed_pg(pg_backend, project, path="/tmp/pg-a", started_offset_min=2)
        a2 = await _seed_pg(pg_backend, project, path="/tmp/pg-a", started_offset_min=1)
        await _seed_pg(pg_backend, project, path="/tmp/pg-b")
        await _seed_pg(pg_backend, project, status="completed")
        await _seed_pg(pg_backend, project, last_seen_age_hours=get_session_max_age_hours() + 1)

        everything = await pg_backend.find_active_sessions_by_project(project)
        scoped = await pg_backend.find_active_sessions_by_project(project, project_path="/tmp/pg-a")

        assert len(everything) == await pg_backend.count_recent_sessions_by_project(project) == 3
        assert [r["id"] for r in scoped] == [a2, a1]

    async def test_parity_with_find_recent_session(self, pg_backend):  # noqa: F811
        project = f"proj-{uuid.uuid4().hex[:8]}"
        older = await _seed_pg(pg_backend, project, started_offset_min=10)
        newest = await _seed_pg(pg_backend, project, started_offset_min=1)
        await _seed_pg(pg_backend, project, status="completed", started_offset_min=0)
        await _seed_pg(
            pg_backend,
            project,
            started_offset_min=0,
            last_seen_age_hours=get_session_max_age_hours() + 1,
        )

        counted = await pg_backend.count_recent_sessions_by_project(project)
        found = await pg_backend.find_recent_session_by_project(project)

        assert counted == 2
        assert found["id"] in {older, newest}
        assert found["id"] == newest
