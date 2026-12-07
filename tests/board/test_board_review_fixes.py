"""Regression tests for the Codex review of PR #270 (round-table board)."""

from __future__ import annotations

import asyncio
import sqlite3

import asyncpg
import pytest

from persistence.postgresql import PostgreSQLBackend
from persistence.sqlite import SQLiteBackend
from tests.board.conftest import make_caller, rows
from tests.board.test_board_engine import (
    _member_ids,
    _member_ids_or_none,
    open_board,
    post,
    push_states,
    team,
)

# ------------------------------------------------------------------ HIGH1 lock order


async def test_flush_queued_locks_the_board_before_push_rows(board, db, clock):
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("row locks are PostgreSQL-specific; SQLite uses BEGIN IMMEDIATE")
    owner, (m0,) = await team(board, 1)
    await post(board, owner, kind="update", summary="first")
    clock.advance(minutes=1)
    await post(board, owner, kind="update", summary="queued")
    clock.advance(minutes=16)
    (board_row,) = await rows(db, "SELECT id FROM board_boards WHERE slug = ?", "hb-api")
    async with db.board_tx() as tx:
        promoted = await board._flush_queued(tx, owner["session_uuid"], board.now())
        assert len(promoted) == 1
        async with db.board_tx() as other:
            with pytest.raises(asyncpg.exceptions.LockNotAvailableError):
                await other.fetch(
                    "SELECT id FROM board_boards WHERE id = ? FOR UPDATE NOWAIT", board_row["id"]
                )


async def test_sweep_never_waits_on_a_locked_push_row(board, db, clock):
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("row locks are PostgreSQL-specific; SQLite uses BEGIN IMMEDIATE")
    owner, (m0,) = await team(board, 1)
    out = await post(board, owner, kind="update", summary="stale soon")
    clock.advance(minutes=31)
    async with db.board_tx() as holder:
        await holder.fetch("SELECT id FROM board_pushes WHERE post_seq = ? FOR UPDATE", out["seq"])
        # The sweep skips the held row instead of blocking behind it.
        digest = await asyncio.wait_for(
            board.board_digest(session_uuid=m0["session_uuid"]), timeout=10
        )
        assert digest["status"] == "success"
    assert await push_states(db, out["seq"]) == ["owed"]
    await board.board_digest(session_uuid=m0["session_uuid"])
    assert await push_states(db, out["seq"]) == ["digest"]


# ------------------------------------------------------------------ HIGH2 superseded rows


async def test_same_name_join_with_a_different_ref_keeps_the_live_member(board, db):
    owner = make_caller("owner")
    first = make_caller("twin", ref="aaaaaa")
    second = make_caller("twin", ref="bbbbbb")
    await open_board(board, owner)
    assert (await board.board_join(caller=first, slug="hb-api"))["status"] == "success"
    assert (await board.board_join(caller=second, slug="hb-api"))["status"] == "success"
    out = await post(board, owner, kind="update")
    assert sorted(t["address"]["ref"] for t in out["push_to"]) == ["aaaaaa", "bbbbbb"]
    assert len(await _member_ids(db, first)) == 1


async def test_restarted_session_rebinds_the_old_member_row_and_keeps_its_id(board, db, clock):
    owner, (m0,) = await team(board, 1)
    (old_id,) = await _member_ids(db, m0)
    pending = await post(board, owner, kind="update", summary="for the old session")
    clock.advance(minutes=1)  # a rebind needs a strictly newer name claim
    reborn = make_caller("member0")
    assert (await board.board_join(caller=reborn, slug="hb-api"))["status"] == "success"
    assert await _member_ids(db, reborn) == [old_id]
    # the old row's pending push now belongs to the restarted session
    assert await push_states(db, pending["seq"]) == ["owed"]


async def test_register_resolving_an_invite_rebinds_the_old_row(board, db, clock):
    owner, (m0,) = await team(board, 1)
    (old_id,) = await _member_ids(db, m0)
    clock.advance(minutes=1)  # a rebind needs a strictly newer name claim
    # an unresolved invite for the name, then a restarted member0 registers
    await board.board_invite(
        caller=owner, slug="hb-api", invitees=[{"name": "member0", "ref": "zz"}], mode="later"
    )
    reborn = make_caller("member0", ref="zz")
    out = await board.board_register(caller=reborn)
    assert out["resolved"] == ["hb-api"]
    assert await _member_ids(db, reborn) == [old_id]
    assert await _member_ids_or_none(db, m0) == []
    leftover = await rows(db, "SELECT id FROM board_members WHERE invite_ref = ?", "zz")
    assert leftover == []  # the now-redundant invite row was removed


async def test_leave_cancels_pending_pushes(board, db, clock):
    owner, (m0, m1) = await team(board)
    out = await post(board, owner, kind="update")
    (m1_id,) = await _member_ids(db, m1)
    assert (await board.board_leave(caller=m1, slug="hb-api"))["status"] == "success"
    states = await rows(db, "SELECT state FROM board_pushes WHERE member_id = ?", m1_id)
    assert [r["state"] for r in states] == ["cancelled"]
    assert sorted(await push_states(db, out["seq"])) == ["cancelled", "owed"]


# ------------------------------------------------------------------ HIGH3 SQLite connection


async def test_sqlite_board_tx_is_isolated_from_commits_on_the_shared_connection(tmp_path):
    backend = SQLiteBackend(str(tmp_path / "iso.db"))
    await backend.initialize()
    try:
        saved: asyncio.Task | None = None
        with pytest.raises(RuntimeError, match="abort"):
            async with backend.board_tx() as tx:
                await tx.execute(
                    "INSERT INTO board_sessions (session_uuid, session_name, last_seen_at) "
                    "VALUES (?, ?, ?)",
                    "half-done",
                    "x",
                    "2026-12-06T12:00:00+00:00",
                )
                saved = asyncio.create_task(
                    backend.save_session(
                        {"id": "other-writer", "started": "2026-12-06T12:00:00+00:00"}
                    )
                )
                await asyncio.sleep(0.2)  # the other writer runs (and commits) meanwhile
                raise RuntimeError("abort")
        assert saved is not None
        await saved
        async with backend.board_tx() as tx:
            assert await tx.fetch("SELECT 1 AS x FROM board_sessions") == []
        assert await backend.get_session("other-writer") is not None
    finally:
        await backend.close()


# ------------------------------------------------------------------ MED4 transfer push_to


async def test_transfer_returns_push_to_and_addresses_the_incoming_owner(board):
    owner, (m0, m1) = await team(board)
    out = await board.board_transfer_owner(
        caller=owner, slug="hb-api", new_owner={"name": "member0"}
    )
    assert out["status"] == "success"
    by_name = {t["address"]["name"]: t for t in out["push_to"]}
    assert sorted(by_name) == ["member0", "member1"]
    assert by_name["member0"]["addressed"] is True
    assert by_name["member0"]["line"].startswith("ACTION FOR YOU: ")
    assert by_name["member1"]["addressed"] is False


async def test_claim_by_the_caller_is_not_addressed_to_anyone(board, clock):
    owner, (m0, m1) = await team(board)
    clock.advance(days=4)
    out = await board.board_transfer_owner(caller=m0, slug="hb-api", new_owner={"name": "member0"})
    assert out["status"] == "success", out
    assert sorted(t["address"]["name"] for t in out["push_to"]) == ["member1", "owner"]
    assert all(t["addressed"] is False for t in out["push_to"])


# ------------------------------------------------------------------ MED5 closer digest


async def test_closer_digest_keeps_unread_posts_of_a_board_they_closed(board):
    owner, (m0, _m1) = await team(board)
    await post(board, m0, kind="blocked", summary="need a decision")
    await board.board_close(caller=owner, slug="hb-api", summary="done")
    text = (await board.board_digest(session_uuid=owner["session_uuid"]))["digest"]
    assert '- hb-api: 1 unread, last blocked "need a decision"' in text
    await board.board_read(caller=owner, slug="hb-api")
    assert (await board.board_digest(session_uuid=owner["session_uuid"]))["digest"] == ""


# ------------------------------------------------------------------ MED6 failed carriers


async def test_failed_push_releases_the_throttle_window(board, db, clock):
    owner, (m0,) = await team(board, 1)
    first = await post(board, owner, kind="update", summary="first")
    (m0_id,) = await _member_ids(db, m0)
    await board.board_mark_pushed(caller=owner, seq=first["seq"], failed=[m0_id])
    clock.advance(minutes=1)
    second = await post(board, owner, kind="update", summary="second")
    assert [t["member_id"] for t in second["push_to"]] == [m0_id]


async def test_later_pending_push_does_not_mask_a_failed_one_for_owner_claim(board, db, clock):
    owner, (m0, m1) = await team(board)
    out = await post(board, m0)
    owner_id = next(t["member_id"] for t in out["push_to"] if t["address"]["name"] == "owner")
    await board.board_mark_pushed(caller=m0, seq=out["seq"], failed=[owner_id])
    clock.advance(minutes=1)
    # a newer delivery to the owner, still owed (not an outcome)
    later = await post(board, m1, kind="update", summary="newer")
    assert owner_id in [t["member_id"] for t in later["push_to"]]
    claim = await board.board_transfer_owner(
        caller=m1, slug="hb-api", new_owner={"name": "member1"}
    )
    assert claim["status"] == "success", claim


# ------------------------------------------------------------------ MED7 handoff replay


async def test_handoff_retry_after_the_addressee_left_replays(board):
    owner, (m0, m1) = await team(board)
    first = await post(
        board, owner, kind="handoff", summary="yours", to=[{"name": "member0"}], idempotency_key="h"
    )
    assert first["status"] == "success"
    await board.board_leave(caller=m0, slug="hb-api")
    retry = await post(
        board, owner, kind="handoff", summary="yours", to=[{"name": "member0"}], idempotency_key="h"
    )
    assert retry["status"] == "success", retry
    assert retry["replayed"] is True
    assert retry["seq"] == first["seq"]


# ------------------------------------------------------------------ MED8 delivery lease


async def test_board_owed_hands_a_delivery_to_one_caller_per_lease(board, clock):
    owner, (m0, _m1) = await team(board)
    out = await post(board, m0)
    keys = sorted(t["delivery_key"] for t in out["push_to"])
    assert all(k and k.startswith("board-push-") for k in keys)
    clock.advance(minutes=11)
    first, second = await asyncio.gather(board.board_owed(caller=m0), board.board_owed(caller=m0))
    handed = first["owed"] + second["owed"]
    assert sorted(o["delivery_key"] for o in handed) == keys  # each exactly once
    assert (await board.board_owed(caller=m0))["owed"] == []  # still leased
    clock.advance(minutes=11)
    again = (await board.board_owed(caller=m0))["owed"]
    assert sorted(o["delivery_key"] for o in again) == keys  # stable key on re-hand


# ------------------------------------------------------------------ LOW9 SQLite migration race


async def test_concurrent_sqlite_upgrades_of_an_old_database_all_succeed(tmp_path):
    # Repeat on fresh non-WAL files: the WAL switch race is timing dependent.
    for round_no in range(20):
        path = tmp_path / f"old{round_no}.db"
        conn = sqlite3.connect(path)
        conn.execute(
            "CREATE TABLE board_pushes (id INTEGER PRIMARY KEY AUTOINCREMENT, post_seq BIGINT "
            "NOT NULL, member_id BIGINT NOT NULL, state TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        conn.commit()
        conn.close()
        backends = [SQLiteBackend(str(path)) for _ in range(6)]
        try:
            await asyncio.gather(*(b.initialize() for b in backends))
        finally:
            for b in backends:
                await b.close()
        conn = sqlite3.connect(path)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(board_pushes)")]
        conn.close()
        assert cols.count("leased_until") == 1
        assert cols.count("bundled_into") == 1
