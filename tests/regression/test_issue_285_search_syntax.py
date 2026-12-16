"""Issue #285: session_search query syntax + project_name filter."""

from __future__ import annotations

import inspect
import json
import re
import sqlite3
import uuid
from datetime import UTC, datetime

import pytest

from core.session_engine import SessionIntelligenceEngine
from persistence.postgresql import PostgreSQLBackend
from persistence.sqlite import SQLiteBackend

pytestmark = pytest.mark.regression


@pytest.fixture
async def engine(tmp_path):
    backend = SQLiteBackend(db_path=str(tmp_path / "s285.db"))
    await backend.initialize()
    eng = SessionIntelligenceEngine(repository_path=str(tmp_path))
    eng.database = backend
    now = datetime.now(UTC)

    for sid, pname in (("s-alpha", "alpha-proj"), ("s-beta", "beta-proj")):
        await backend.save_session(
            {
                "id": sid,
                "started_at": now,
                "project_path": str(tmp_path / pname),
                "project_name": pname,
                "mode": "local",
                "status": "active",
                "metadata": {},
                "performance_metrics": {},
                "health_status": {},
            }
        )

    decisions = [
        ("s-alpha", "use redis cache for sessions"),
        ("s-alpha", "adopt postgres storage layer"),
        ("s-beta", "use memcached cache for tokens"),
        ("s-beta", "redis cluster postgres replica"),
    ]
    for sid, desc in decisions:
        await backend.save_decision(
            {
                "id": f"dec-{uuid.uuid4().hex[:8]}",
                "session_id": sid,
                "timestamp": now,
                "category": "infra",
                "description": desc,
                "rationale": None,
                "context": {},
                "impact_level": "medium",
                "artifacts": [],
            }
        )

    learnings = [
        ("alpha-proj", "retry with backoff on redis timeouts"),
        ("alpha-proj", "always pin postgres minor versions"),
        ("beta-proj", "retry with jitter on memcached misses"),
    ]
    for pname, content in learnings:
        await backend.save_project_learning(
            f"l-{uuid.uuid4().hex[:8]}", f"/p/{pname}", "pattern", content, project_name=pname
        )

    for sid, title, body in (
        ("s-alpha", "Redis notebook", "we tuned the redis cache eviction"),
        ("s-beta", "Postgres notebook", "we migrated the postgres schema"),
    ):
        await backend.save_session_summary(
            {"session_id": sid, "title": title, "summary_markdown": body, "tags": []}
        )

    yield eng
    await backend.close()


async def _snips(engine, query, search_type, project_name=None):
    res = await engine.session_search(
        query=query, search_type=search_type, limit=20, project_name=project_name
    )
    return sorted((r.snippet or "") + "|" + (r.title or "") for r in res.results)


class TestDecisions:
    async def test_or_returns_both(self, engine):
        out = await _snips(engine, "memcached OR storage", "decisions")
        assert len(out) == 2

    async def test_and_default(self, engine):
        out = await _snips(engine, "redis postgres", "decisions")
        assert len(out) == 1 and "replica" in out[0]

    async def test_negation_excludes(self, engine):
        out = await _snips(engine, "redis -cluster", "decisions")
        assert len(out) == 1 and "sessions" in out[0]

    async def test_phrase(self, engine):
        assert len(await _snips(engine, '"cache for"', "decisions")) == 2
        assert await _snips(engine, '"for cache"', "decisions") == []

    async def test_project_filter(self, engine):
        out = await _snips(engine, "redis OR memcached OR postgres", "decisions", "alpha-proj")
        assert len(out) == 2
        assert await _snips(engine, "memcached", "decisions", "alpha-proj") == []

    async def test_empty_and_negative_only_are_not_errors(self, engine):
        assert await _snips(engine, "   ", "decisions") == []
        assert len(await _snips(engine, "-redis", "decisions")) == 2


class TestLearnings:
    async def test_or_returns_both(self, engine):
        assert len(await _snips(engine, "jitter OR pin", "learnings")) == 2

    async def test_negation_and_phrase(self, engine):
        assert len(await _snips(engine, "retry -memcached", "learnings")) == 1
        assert len(await _snips(engine, '"with backoff"', "learnings")) == 1

    async def test_project_filter(self, engine):
        out = await _snips(engine, "retry", "learnings", "beta-proj")
        assert len(out) == 1 and "jitter" in out[0]


class TestSummaries:
    """SQLite fulltext (FTS5) path; real hits, saves keep the index fresh."""

    async def test_or_returns_both(self, engine):
        assert len(await _snips(engine, "eviction OR schema", "fulltext")) == 2

    async def test_negation_excludes(self, engine):
        out = await _snips(engine, "notebook -memcached", "fulltext")
        assert len(out) == 1 and "Redis notebook" in out[0]

    async def test_phrase(self, engine):
        out = await _snips(engine, '"redis cache"', "fulltext")
        assert len(out) == 1 and "Redis notebook" in out[0]
        assert await _snips(engine, '"cache redis"', "fulltext") == []

    async def test_project_filter(self, engine):
        out = await _snips(engine, "notebook", "fulltext", "beta-proj")
        assert len(out) == 1 and "Postgres notebook" in out[0]
        assert len(await _snips(engine, "notebook", "fulltext")) == 2

    async def test_raw_fts5_syntax_does_not_error(self, engine):
        # Call the backend directly: the engine swallows exceptions into [].
        assert await engine.database.search_sessions("notebook AND (") == []
        assert await engine.database.search_sessions('a" OR "b') == []
        assert len(await engine.database.search_sessions("notebook*")) == 2

    async def test_or_is_case_insensitive(self, engine):
        assert len(await _snips(engine, "eviction or schema", "fulltext")) == 2

    async def test_negative_only_groups_match_like_postgres(self, engine):
        # Every session mentions redis somewhere, so nothing lacks it.
        assert await _snips(engine, "-redis", "fulltext") == []
        out = await _snips(engine, "-eviction", "fulltext")
        assert len(out) == 1 and "Postgres notebook" in out[0]
        out = await _snips(engine, "eviction OR -memcached", "fulltext")
        assert len(out) == 1 and "Redis notebook" in out[0]
        out = await _snips(engine, "-eviction", "fulltext", "alpha-proj")
        assert out == []


def _session(sid, tmp_path, name="p"):
    return {
        "id": sid,
        "started_at": datetime.now(UTC),
        "project_path": str(tmp_path),
        "project_name": name,
        "mode": "local",
        "status": "active",
        "metadata": {},
        "performance_metrics": {},
        "health_status": {},
    }


def _decision(sid, desc):
    return {
        "id": f"dec-{uuid.uuid4().hex[:8]}",
        "session_id": sid,
        "timestamp": datetime.now(UTC),
        "category": "c",
        "description": desc,
        "rationale": None,
        "context": {},
        "impact_level": "medium",
        "artifacts": [],
    }


@pytest.fixture
async def backend(tmp_path):
    b = SQLiteBackend(db_path=str(tmp_path / "idx.db"))
    await b.initialize()
    await b.save_session(_session("s1", tmp_path))
    yield b
    await b.close()


class TestIndexMaintenance:
    async def test_null_fields_do_not_break_indexing(self, backend):
        await backend.save_session_summary(
            {
                "session_id": "s1",
                "title": None,
                "summary_markdown": None,
                "authored_body": "narwhal",
            }
        )
        await backend._update_search_index("s1")  # must not raise
        assert len(await backend.search_sessions("narwhal")) == 1

    async def test_failed_insert_rolls_back_the_delete(self, backend, monkeypatch):
        await backend.save_session_summary(
            {"session_id": "s1", "title": "T", "summary_markdown": "walrus"}
        )
        conn = backend._ensure_connected()
        real = conn.execute
        executed: list[str] = []

        async def flaky(sql, *a, **k):
            executed.append(sql.lstrip())
            if sql.lstrip().startswith("INSERT INTO session_search"):
                raise sqlite3.OperationalError("boom")
            return await real(sql, *a, **k)

        monkeypatch.setattr(conn, "execute", flaky)
        with pytest.raises(sqlite3.OperationalError):
            await backend._update_search_index("s1")
        monkeypatch.undo()
        # The DELETE ran before the forced INSERT failure, and was rolled back.
        delete_idx = next(
            i for i, q in enumerate(executed) if q.startswith("DELETE FROM session_search")
        )
        insert_idx = next(
            i for i, q in enumerate(executed) if q.startswith("INSERT INTO session_search")
        )
        assert delete_idx < insert_idx
        await conn.commit()
        assert len(await backend.search_sessions("walrus")) == 1

    async def test_delete_session_removes_search_row(self, backend):
        conn = backend._ensure_connected()
        await conn.execute(
            "INSERT INTO session_search (session_id, title, summary, decisions, notes, tags) "
            "VALUES ('s1', 'T', 'manatee', '', '', '[]')"
        )
        await conn.commit()
        cursor = await conn.execute("SELECT count(*) FROM session_search")
        assert (await cursor.fetchone())[0] == 1
        await backend.delete_session("s1")
        cursor = await conn.execute("SELECT count(*) FROM session_search")
        assert (await cursor.fetchone())[0] == 0

    async def test_tags_are_json_decodable(self, backend):
        await backend.save_session_summary(
            {"session_id": "s1", "title": "T", "summary_markdown": "x", "tags": ["a", "b"]}
        )
        await backend._update_search_index("s1")
        conn = backend._ensure_connected()
        cursor = await conn.execute("SELECT tags FROM session_search WHERE session_id = 's1'")
        assert json.loads((await cursor.fetchone())[0]) == ["a", "b"]

    async def test_startup_resumes_unindexed_sessions(self, tmp_path):
        path = str(tmp_path / "resume.db")
        b = SQLiteBackend(db_path=path)
        await b.initialize()
        await b.save_session(_session("s1", tmp_path))
        await b.save_session_summary(
            {"session_id": "s1", "title": "T", "summary_markdown": "okapi"}
        )
        conn = b._ensure_connected()
        await conn.execute("DELETE FROM session_search")  # simulate a partial rebuild
        await conn.commit()
        assert await b.search_sessions("okapi") == []
        await b.close()

        again = SQLiteBackend(db_path=path)
        await again.initialize()
        try:
            assert len(await again.search_sessions("okapi")) == 1
        finally:
            await again.close()

    async def test_persist_batch_indexes_decisions(self, backend):
        await backend.persist_batch([], [_decision("s1", "adopt capybara routing")], [])
        assert len(await backend.search_sessions("capybara")) == 1

    async def test_authored_body_update_reindexes(self, backend):
        await backend.save_session_summary(
            {"session_id": "s1", "title": "T", "summary_markdown": "base"}
        )
        assert await backend.search_sessions("axolotl") == []
        assert await backend.update_session_summary_body("s1", authored_body="an axolotl tale")
        assert len(await backend.search_sessions("axolotl")) == 1

    async def test_more_than_100_decisions_are_indexed(self, backend):
        for i in range(120):
            await backend.save_decision(_decision("s1", f"filler {i}"))
        await backend.save_decision(_decision("s1", "final quokka decision"))
        assert len(await backend.search_sessions("quokka")) == 1


class TestContentlessMigration:
    async def test_concurrent_initializers_on_old_database_all_succeed(self, tmp_path):
        import asyncio

        db = tmp_path / "race.db"
        seed = SQLiteBackend(db_path=str(db))
        await seed.initialize()
        await seed.save_session(_session("s-race", tmp_path, "race-proj"))
        await seed.save_session_summary(
            {"session_id": "s-race", "title": "T", "summary_markdown": "pangolin"}
        )
        await seed.close()
        con = sqlite3.connect(str(db))
        con.execute("DROP TABLE session_search")
        con.execute(
            "CREATE VIRTUAL TABLE session_search USING fts5("
            "session_id, title, summary, decisions, notes, tags, "
            "content='', tokenize='porter unicode61')"
        )
        con.commit()
        con.close()

        backends = [SQLiteBackend(db_path=str(db)) for _ in range(6)]
        try:
            await asyncio.gather(*(b.initialize() for b in backends))
            for b in backends:
                assert len(await b.search_sessions("pangolin")) == 1
        finally:
            for b in backends:
                await b.close()

    async def test_old_contentless_index_is_rebuilt_and_searchable(self, tmp_path):
        db = tmp_path / "old.db"
        backend = SQLiteBackend(db_path=str(db))
        await backend.initialize()
        now = datetime.now(UTC)
        await backend.save_session(
            {
                "id": "s-old",
                "started_at": now,
                "project_path": str(tmp_path),
                "project_name": "old-proj",
                "mode": "local",
                "status": "active",
                "metadata": {},
                "performance_metrics": {},
                "health_status": {},
            }
        )
        await backend.save_session_summary(
            {"session_id": "s-old", "title": "Legacy", "summary_markdown": "zebra stripes"}
        )
        await backend.close()

        # Recreate the pre-fix contentless definition, leaving it empty.
        con = sqlite3.connect(str(db))
        con.execute("DROP TABLE session_search")
        con.execute(
            "CREATE VIRTUAL TABLE session_search USING fts5("
            "session_id, title, summary, decisions, notes, tags, "
            "content='', tokenize='porter unicode61')"
        )
        con.commit()
        con.close()

        reopened = SQLiteBackend(db_path=str(db))
        await reopened.initialize()
        try:
            rows = await reopened.search_sessions("zebra")
            assert [r["session_id"] for r in rows] == ["s-old"]
            assert len(await reopened.search_sessions("zebra", project_name="old-proj")) == 1
            assert await reopened.search_sessions("zebra", project_name="other") == []
        finally:
            await reopened.close()

        # Idempotent: a second open does not rebuild or break anything.
        again = SQLiteBackend(db_path=str(db))
        await again.initialize()
        try:
            assert len(await again.search_sessions("zebra")) == 1
        finally:
            await again.close()


class _FakeConn:
    def __init__(self):
        self.calls = []

    async def fetch(self, query, *args):
        self.calls.append((query, args))
        return []


class _FakeAcquire:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *exc):
        return False


class _FakePool:
    def __init__(self, conn):
        self._conn = conn

    def acquire(self):
        return _FakeAcquire(self._conn)


class TestPostgres:
    def test_source_uses_websearch_everywhere(self):
        src = inspect.getsource(PostgreSQLBackend.search_sessions)
        assert "plainto_tsquery" not in src
        assert "websearch_to_tsquery" in src
        assert src.count("project_name") >= 4

    @pytest.mark.parametrize("search_type", ["fulltext", "decisions", "learnings"])
    async def test_sql_and_params(self, search_type):
        backend = PostgreSQLBackend(dsn="postgresql://localhost/fake_issue_285")
        conn = _FakeConn()
        backend._pool = _FakePool(conn)  # type: ignore[assignment]

        await backend.search_sessions("a OR b", search_type, 5, project_name="proj-x")
        query, args = conn.calls[-1]
        assert "websearch_to_tsquery" in query
        assert "plainto_tsquery" not in query
        # $3 must constrain the rows: NULL-or-equals predicate on a project column.
        assert re.search(
            r"\$3::text IS NULL\s+OR\s+[\w.(), ]*project_name[\w.(), ]*\s*=\s*\$3", query
        )
        assert args == ("a OR b", 5, "proj-x")

        await backend.search_sessions("a", search_type, 5)
        assert conn.calls[-1][1] == ("a", 5, None)
