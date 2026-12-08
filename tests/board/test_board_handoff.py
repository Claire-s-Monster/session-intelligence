"""Handoff addressees (`to`) and the board_posts/board_pushes column migration."""

from __future__ import annotations

import sqlite3

import pytest

from persistence.postgresql import _MIGRATIONS, PostgreSQLBackend
from persistence.sqlite import SQLiteBackend
from tests.board.conftest import make_caller, rows
from tests.board.test_board_engine import post, push_states, team


async def handoff(board, who, to, **kw):
    return await post(board, who, kind="handoff", summary="over to you", to=to, **kw)


# ------------------------------------------------------------------ pushes


async def test_everyone_gets_the_handoff_addressees_get_the_action_prefix(board):
    owner, (m0, m1) = await team(board)
    out = await handoff(board, owner, [{"name": "member0"}])
    assert out["status"] == "success", out
    by_name = {t["address"]["name"]: t for t in out["push_to"]}
    assert sorted(by_name) == ["member0", "member1"]
    assert by_name["member0"]["addressed"] is True
    assert by_name["member0"]["line"] == "ACTION FOR YOU: [board hb-api] handoff: over to you"
    assert by_name["member1"]["addressed"] is False
    assert by_name["member1"]["line"] == "[board hb-api] handoff: over to you"


async def test_handoff_to_two_members_prefixes_both(board):
    owner, (m0, m1) = await team(board)
    out = await handoff(board, owner, [{"name": "member0"}, {"name": "member1"}])
    assert len(out["push_to"]) == 2
    assert all(t["addressed"] and t["line"].startswith("ACTION FOR YOU: ") for t in out["push_to"])


async def test_handoff_to_an_addressee_inside_the_window_still_pushes(board, db, clock):
    owner, (m0, m1) = await team(board)
    await post(board, owner, kind="update", summary="first")
    clock.advance(minutes=1)
    out = await handoff(board, owner, [{"name": "member0"}])
    assert [t["address"]["name"] for t in out["push_to"]] == ["member0"]
    assert out["push_to"][0]["addressed"] is True
    assert await push_states(db, out["seq"]) == ["owed", "queued"]


async def test_needs_user_handoff_pushes(board):
    owner, (m0, m1) = await team(board)
    out = await handoff(board, owner, [{"name": "member1"}], needs_user=True)
    assert len(out["push_to"]) == 2


async def test_handoff_replay_returns_original_and_pushes_nothing_new(board, db, clock):
    owner, (m0, m1) = await team(board)
    first = await handoff(board, owner, [{"name": "member0"}], idempotency_key="h1")
    before = len(await rows(db, "SELECT id FROM board_pushes"))
    clock.advance(minutes=11)  # past the first hand-out's lease
    retry = await handoff(board, owner, [{"name": "member0"}], idempotency_key="h1")
    assert retry["replayed"] is True
    assert retry["seq"] == first["seq"]
    assert retry["push_to"] == first["push_to"]
    assert len(await rows(db, "SELECT id FROM board_pushes")) == before


# ------------------------------------------------------------------ storage


async def test_read_returns_to_for_handoff_and_none_otherwise(board):
    owner, (m0, m1) = await team(board)
    await post(board, owner, kind="update", summary="plain")
    await handoff(board, owner, [{"name": "member0"}, {"name": "owner"}])
    posts = (await board.board_read(caller=m1, slug="hb-api"))["posts"]
    by_kind = {p["kind"]: p for p in posts}
    assert by_kind["update"]["to"] is None
    to = by_kind["handoff"]["to"]
    assert [a["name"] for a in to] == ["member0"]  # the author entry is dropped
    assert set(to[0]) == {"name", "ref", "member_id"}


# ------------------------------------------------------------------ errors


async def test_to_errors(board, db):
    owner, (m0, m1) = await team(board)
    outsider = make_caller("outsider")
    await board.board_register(caller=outsider)

    async def code(to):
        out = await handoff(board, owner, to)
        assert out["status"] == "error", out
        return out["code"]

    assert await code([{"name": "nobody"}]) == "unknown_address"
    assert await code([{"name": "member0", "ref": "no-such-ref"}]) == "unknown_address"
    assert await code([{"name": "outsider"}]) == "not_member"
    assert await code([]) == "invalid_params"
    assert await code([{"name": "member0"}] * 11) == "invalid_params"
    assert await code([{"name": "owner"}]) == "invalid_params"
    assert await code("member0") == "invalid_params"
    missing = await post(board, owner, kind="handoff", summary="no to")
    assert missing["code"] == "invalid_params"

    twin = make_caller("member0")
    # Registered by hand: board_register would rebind member0's row to the twin
    # (same name, no conflicting ref), and this case needs two such members.
    async with db.board_tx() as tx:
        await tx.execute(
            "INSERT INTO board_sessions (session_uuid, session_name, last_seen_at) "
            "VALUES (?, ?, ?)",
            twin["session_uuid"],
            "member0",
            board.now(),
        )
    async with db.board_tx() as tx:
        await tx.execute(
            "INSERT INTO board_members (board_id, session_uuid, role, last_read_seq) "
            "SELECT board_id, ?, 'member', 0 FROM board_members WHERE session_uuid = ?",
            twin["session_uuid"],
            owner["session_uuid"],
        )
    assert await code([{"name": "member0"}]) == "ambiguous_address"
    assert await rows(db, "SELECT 1 AS x FROM board_posts WHERE kind = 'handoff'") == []


async def test_to_on_other_kinds_is_invalid_params(board):
    owner, (m0, m1) = await team(board)
    for kind in ("update", "blocked", "decided"):
        out = await post(board, owner, kind=kind, to=[{"name": "member0"}])
        assert out["status"] == "error"
        assert out["code"] == "invalid_params"


# ------------------------------------------------------------------ migration


async def test_sqlite_migration_adds_columns_to_old_board_tables(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE board_posts (seq INTEGER PRIMARY KEY AUTOINCREMENT, board_id BIGINT "
        "NOT NULL, author_uuid TEXT NOT NULL, kind TEXT NOT NULL, summary TEXT NOT NULL, "
        "created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE board_pushes (id INTEGER PRIMARY KEY AUTOINCREMENT, post_seq BIGINT "
        "NOT NULL, member_id BIGINT NOT NULL, state TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.commit()
    conn.close()

    for _ in range(2):  # second run proves the migration is idempotent
        backend = SQLiteBackend(str(path))
        await backend.initialize()
        await backend.close()

    conn = sqlite3.connect(path)
    posts = {r[1] for r in conn.execute("PRAGMA table_info(board_posts)")}
    pushes = {r[1] for r in conn.execute("PRAGMA table_info(board_pushes)")}
    conn.close()
    assert "to_addresses" in posts
    assert "bundled_into" in pushes
    assert "leased_until" in pushes
    assert "origin_member_id" in pushes


async def test_postgres_migration_adds_columns_to_old_board_tables(db):
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("PostgreSQL only")
    prefixes = ("ALTER TABLE board_posts", "ALTER TABLE board_pushes")
    alters = [m for m in _MIGRATIONS if m.startswith(prefixes)]
    assert len(alters) == 4
    cols = {"to_addresses", "bundled_into", "leased_until", "origin_member_id"}
    async with db.board_tx() as tx:
        await tx.execute("ALTER TABLE board_posts DROP COLUMN to_addresses")
        await tx.execute("ALTER TABLE board_pushes DROP COLUMN bundled_into")
        await tx.execute("ALTER TABLE board_pushes DROP COLUMN leased_until")
        await tx.execute("ALTER TABLE board_pushes DROP COLUMN origin_member_id")
        for stmt in alters:
            await tx.execute(stmt)
        found = await tx.fetch(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name IN ('board_posts', 'board_pushes') "
            "AND column_name IN ('to_addresses', 'bundled_into', 'leased_until', "
            "'origin_member_id')"
        )
    assert {r["column_name"] for r in found} == cols
