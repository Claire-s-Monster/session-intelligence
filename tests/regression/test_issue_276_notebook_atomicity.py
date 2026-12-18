"""Issue #276: session_update_notebook append/insert and create_if_missing are atomic.

Runs against SQLite and (when available) PostgreSQL.
asyncio_mode = "auto" -- no @pytest.mark.asyncio decorators needed.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import UTC, datetime

import pytest

from core.session_engine import SessionIntelligenceEngine
from persistence.board_store import PgBoardTx
from persistence.sqlite import SQLiteBackend
from tests.persistence.conftest import POSTGRES_AVAILABLE

BASE = "# Top\nintro\n## Alpha\nalpha text\n## Beta\nbeta text"


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgresql",
            marks=[
                pytest.mark.postgresql,
                pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="PostgreSQL not available"),
            ],
        ),
    ]
)
async def db(request, tmp_path):
    if request.param == "sqlite":
        backend = SQLiteBackend(str(tmp_path / "issue276.db"))
    else:
        from persistence.postgresql import PostgreSQLBackend

        backend = PostgreSQLBackend(dsn=os.environ["POSTGRES_DSN"])
    await backend.initialize()
    yield backend
    await backend.close()


@pytest.fixture
async def engine(tmp_path, db):
    return SessionIntelligenceEngine(
        repository_path=str(tmp_path), use_filesystem=False, database=db
    )


@pytest.fixture
def tag() -> str:
    return uuid.uuid4().hex[:8]


def _pg_only(db):
    if isinstance(db, SQLiteBackend):
        pytest.skip("PostgreSQL concurrency only")


async def _seed_session(db, sid, project):
    await db.save_session(
        {
            "id": sid,
            "started": datetime.now(UTC).isoformat(),
            "project_path": f"/tmp/{project}",
            "project_name": project,
            "mode": "local",
            "status": "active",
            "metadata": {},
            "performance_metrics": {},
            "health_status": {},
        }
    )


async def _seed(db, sid, project, body=BASE):
    await _seed_session(db, sid, project)
    await db.save_session_summary(
        {
            "session_id": sid,
            "title": "T",
            "summary_markdown": "# Derived",
            "authored_body": body,
            "key_changes": [],
            "tags": [],
            "created_at": datetime.now(UTC),
        }
    )


async def _body(db, sid):
    return (await db.get_session_summary(sid))["authored_body"]


async def _blocked_or_done(db, task, timeout=5.0):
    """Wait until `task` finished or a session_summaries query is blocked by another backend."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if task.done():
            return
        async with db._pool.acquire() as conn:
            n = await conn.fetchval(
                "SELECT COUNT(*) FROM pg_stat_activity "
                "WHERE wait_event_type = 'Lock' AND datname = current_database() "
                "AND cardinality(pg_blocking_pids(pid)) > 0 "
                "AND query ILIKE '%session_summaries%' AND pid <> pg_backend_pid()"
            )
        if n > 0:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("neither finished nor blocked on a lock")


# --- explicit interleaving (PostgreSQL) ------------------------------------


async def test_pg_second_append_blocks_on_row_lock_and_nothing_is_lost(
    engine, db, tag, monkeypatch
):
    _pg_only(db)
    sid = f"s-{tag}"
    await _seed(db, sid, f"p-{tag}")
    entered, release = asyncio.Event(), asyncio.Event()
    state = {"first": True}
    original = PgBoardTx.execute

    async def paused_execute(self, sql, *args):
        if sql.startswith("UPDATE session_summaries") and state["first"]:
            state["first"] = False
            entered.set()
            await release.wait()
        return await original(self, sql, *args)

    monkeypatch.setattr(PgBoardTx, "execute", paused_execute)

    first = asyncio.create_task(
        engine.session_update_notebook(session_id=sid, mode="append", body="ONE")
    )
    await asyncio.wait_for(entered.wait(), 5)
    second = asyncio.create_task(
        engine.session_update_notebook(session_id=sid, mode="append", body="TWO")
    )
    await _blocked_or_done(db, second)
    assert not second.done(), "second append must wait for the first one's row lock"
    release.set()
    r1, r2 = await asyncio.gather(first, second)

    assert r1["status"] == "success", r1
    assert r2["status"] == "success", r2
    assert await _body(db, sid) == f"{BASE}\n\nONE\n\nTWO"


# --- concurrent writers (both backends) ------------------------------------


async def test_concurrent_appends_keep_both_bodies(engine, db, tag):
    sid = f"s-{tag}"
    await _seed(db, sid, f"p-{tag}")
    results = await asyncio.gather(
        *(
            engine.session_update_notebook(session_id=sid, mode="append", body=f"APP{i}")
            for i in range(4)
        )
    )
    assert all(r["status"] == "success" for r in results), results
    final = await _body(db, sid)
    assert final.startswith(BASE)
    for i in range(4):
        assert final.count(f"APP{i}") == 1


async def test_insert_after_section_concurrent_with_append(engine, db, tag):
    sid = f"s-{tag}"
    await _seed(db, sid, f"p-{tag}")
    r_ins, r_app = await asyncio.gather(
        engine.session_update_notebook(
            session_id=sid, mode="insert_after_section", section="Alpha", body="INSERTED"
        ),
        engine.session_update_notebook(session_id=sid, mode="append", body="APPENDED"),
    )
    assert r_ins["status"] == "success", r_ins
    assert r_app["status"] == "success", r_app
    final = await _body(db, sid)
    assert "INSERTED" in final
    assert "APPENDED" in final
    assert final.index("INSERTED") < final.index("## Beta")


# --- racing create_if_missing ----------------------------------------------


def _gate_existence_check(db, monkeypatch, parties=2):
    """Make the first `parties` get_session_summary calls all observe 'no row'."""
    real = db.get_session_summary
    arrived: list[int] = []
    all_in = asyncio.Event()

    async def gated(session_id):
        if len(arrived) < parties:
            arrived.append(1)
            if len(arrived) == parties:
                all_in.set()
            await asyncio.wait_for(all_in.wait(), 5)
            return None
        return await real(session_id)

    monkeypatch.setattr(db, "get_session_summary", gated)
    return real


@pytest.mark.parametrize("mode", ["append", "replace"])
async def test_racing_create_if_missing_creates_exactly_once(engine, db, tag, monkeypatch, mode):
    sid = f"s-{tag}"
    await _seed_session(db, sid, f"p-{tag}")
    real = _gate_existence_check(db, monkeypatch)

    results = await asyncio.gather(
        *(
            engine.session_update_notebook(
                session_id=sid, mode=mode, body=f"BODY{i}", title="Made", create_if_missing=True
            )
            for i in range(2)
        )
    )
    assert all(r["status"] == "success" for r in results), results
    assert sum(1 for r in results if r.get("created")) == 1
    row = await real(sid)
    assert row is not None
    if mode == "append":
        assert "BODY0" in row["authored_body"]
        assert "BODY1" in row["authored_body"]
    else:
        assert row["authored_body"] in ("BODY0", "BODY1")


async def test_pg_racing_create_both_pass_existence_check_append_preserved(
    engine, db, tag, monkeypatch
):
    _pg_only(db)
    sid = f"s-{tag}"
    await _seed_session(db, sid, f"p-{tag}")
    real = _gate_existence_check(db, monkeypatch)
    results = await asyncio.gather(
        engine.session_update_notebook(
            session_id=sid, mode="append", body="FIRST", create_if_missing=True
        ),
        engine.session_update_notebook(
            session_id=sid, mode="append", body="SECOND", create_if_missing=True
        ),
    )
    assert sorted(bool(r.get("created")) for r in results) == [False, True]
    final = (await real(sid))["authored_body"]
    assert "FIRST" in final and "SECOND" in final


# --- error path ------------------------------------------------------------


async def test_insert_after_missing_section_writes_nothing(engine, db, tag):
    sid = f"s-{tag}"
    await _seed(db, sid, f"p-{tag}")
    result = await engine.session_update_notebook(
        session_id=sid, mode="insert_after_section", section="Nope", body="X", title="NEWTITLE"
    )
    assert result["status"] == "error"
    row = await db.get_session_summary(sid)
    assert row["authored_body"] == BASE
    assert row["title"] == "T"
