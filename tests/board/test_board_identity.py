"""Board identity regressions: ref resolution, stale live names, /clear rebinding."""

from __future__ import annotations

import asyncio
import uuid as uuidlib
from datetime import UTC, datetime, timedelta

import pytest

from core.board_engine import ACTION_PREFIX, _caller
from models.board_models import BoardAddress
from persistence.board_store import as_datetime
from persistence.postgresql import _BOARD_NAME_SEEN_MIGRATION, PostgreSQLBackend
from tests.board.conftest import make_caller, rows
from tests.board.test_board_engine import _member_ids, _member_ids_or_none, open_board, post


async def _invited_uuid(db, slug):
    found = await rows(
        db,
        "SELECT m.session_uuid FROM board_members m JOIN board_boards b ON b.id = m.board_id "
        "WHERE b.slug = ? AND m.role = 'invited'",
        slug,
    )
    return [r["session_uuid"] for r in found]


# ------------------------------------------------------------------ B: --continue + --name


async def test_continue_with_new_name_does_not_leave_a_second_live_claim(board, db, clock):
    owner = make_caller("owner")
    real = make_caller("market-connector", ref="bcc93f")
    await board.board_register(caller=real)
    clock.advance(minutes=1)
    # `claude --name pilot --continue` first registers with the inherited caller...
    pilot = {**real, "session_uuid": make_caller("x")["session_uuid"]}
    await board.board_register(caller=pilot)
    clock.advance(minutes=1)
    # ...then calls under its real name (no ref this time).
    renamed = {"session_uuid": pilot["session_uuid"], "session_name": "pilot-market-connector"}
    await board.board_register(caller=renamed)
    stored = await rows(
        db,
        "SELECT session_name, session_ref FROM board_sessions WHERE session_uuid = ?",
        pilot["session_uuid"],
    )
    # one uuid, one name: the ref inherited with the old name is dropped
    assert stored == [{"session_name": "pilot-market-connector", "session_ref": None}]

    await open_board(board, owner, "by-name", [{"name": "market-connector"}], mode="later")
    assert await _invited_uuid(db, "by-name") == [real["session_uuid"]]
    await open_board(
        board, owner, "by-ref", [{"name": "market-connector", "ref": "bcc93f"}], mode="later"
    )
    assert await _invited_uuid(db, "by-ref") == [real["session_uuid"]]


async def test_digest_heartbeat_does_not_keep_a_stale_name_claim_ahead(board, db, clock):
    owner = make_caller("owner")
    real = make_caller("market-connector", ref="bcc93f")
    await board.board_register(caller=real)
    clock.advance(minutes=1)
    # a second uuid claimed the same name+ref once, then only its digest runs
    stale = {**real, "session_uuid": make_caller("x")["session_uuid"]}
    await board.board_register(caller=stale)
    clock.advance(minutes=1)
    await board.board_register(caller=real)  # the real session keeps calling
    for _ in range(3):
        clock.advance(minutes=5)
        assert (await board.board_digest(session_uuid=stale["session_uuid"]))["status"] == (
            "success"
        )
    out = await board.board_open(
        caller=owner,
        slug="mc",
        title="t",
        contract="c",
        invitees=[{"name": "market-connector", "ref": "bcc93f"}],
        mode="later",
    )
    assert out["status"] == "success", out
    assert await _invited_uuid(db, "mc") == [real["session_uuid"]]


# ------------------------------------------------------------------ A: ref disambiguation


async def test_ref_disambiguates_and_a_newer_same_ref_claim_wins(board, db, clock):
    owner = make_caller("owner")
    a = make_caller("twin", ref="aaaaaa")
    b = make_caller("twin", ref="bbbbbb")
    await board.board_register(caller=a)
    await board.board_register(caller=b)
    clock.advance(minutes=1)

    # no ref and two different live refs: still ambiguous
    ambiguous = await board.board_open(
        caller=owner, slug="s0", title="t", contract="c", invitees=[{"name": "twin"}]
    )
    assert ambiguous["status"] == "error"
    assert ambiguous["code"] == "ambiguous_address"

    await open_board(board, owner, "s1", [{"name": "twin", "ref": "aaaaaa"}], mode="later")
    assert await _invited_uuid(db, "s1") == [a["session_uuid"]]

    # a newer uuid claiming twin/aaaaaa supersedes the older claim of that ref
    a2 = {**a, "session_uuid": make_caller("x")["session_uuid"]}
    await board.board_register(caller=a2)
    await open_board(board, owner, "s2", [{"name": "twin", "ref": "aaaaaa"}], mode="later")
    assert await _invited_uuid(db, "s2") == [a2["session_uuid"]]
    # but b's different ref still makes the bare name ambiguous
    again = await board.board_open(
        caller=owner, slug="s3", title="t", contract="c", invitees=[{"name": "twin"}]
    )
    assert again["code"] == "ambiguous_address"


async def test_two_claims_at_the_same_instant_stay_ambiguous(board, clock):
    owner = make_caller("owner")
    await board.board_register(caller=make_caller("dup"))
    await board.board_register(caller=make_caller("dup"))
    out = await board.board_open(
        caller=owner, slug="d", title="t", contract="c", invitees=[{"name": "dup"}]
    )
    assert out["code"] == "ambiguous_address"


async def test_claims_older_than_the_live_window_do_not_resolve(board, db, clock):
    owner = make_caller("owner")
    old = make_caller("sleepy", ref="r1")
    await board.board_register(caller=old)
    clock.advance(days=4)
    await board.board_digest(session_uuid=old["session_uuid"])  # heartbeat only
    await open_board(board, owner, "z", [{"name": "sleepy", "ref": "r1"}], mode="later")
    assert await _invited_uuid(db, "z") == [None]  # unresolved invite, resolves on register
    out = await board.board_register(caller=old)
    assert out["resolved"] == ["z"]
    assert await _invited_uuid(db, "z") == [old["session_uuid"]]


# ------------------------------------------------------------------ C: /clear + register


async def test_register_after_clear_restores_membership(board, db, clock):
    owner = make_caller("owner")
    member = make_caller("worker", ref="w1")
    await board.board_register(caller=member)
    await open_board(board, owner, "hb", [{"name": "worker"}], mode="later")
    assert (await board.board_join(caller=member, slug="hb"))["status"] == "success"
    (old_id,) = await _member_ids(db, member)
    pending = await post(board, owner, slug="hb", kind="update", summary="for worker")
    clock.advance(minutes=1)

    # /clear: same name and ref, new uuid
    cleared = {**member, "session_uuid": make_caller("x")["session_uuid"]}
    out = await board.board_register(caller=cleared)
    assert out["status"] == "success"
    assert out["rebound"] == ["hb"]
    assert out["resolved"] == []
    assert await _member_ids(db, cleared) == [old_id]
    assert await _member_ids_or_none(db, member) == []
    pushes = await rows(db, "SELECT member_id FROM board_pushes WHERE post_seq = ?", pending["seq"])
    assert [p["member_id"] for p in pushes] == [old_id]
    assert (await post(board, cleared, slug="hb", kind="update"))["status"] == "success"
    read = await board.board_read(caller=cleared, slug="hb")
    assert read["status"] == "success"


async def test_owner_join_after_clear_keeps_the_board(board, db, clock):
    owner = make_caller("config", ref="c0nf19")
    peer = make_caller("peer", ref="p1")
    await board.board_register(caller=peer)
    await open_board(board, owner, "cfg", [{"name": "peer"}], mode="later")
    assert (await board.board_join(caller=peer, slug="cfg"))["status"] == "success"
    (old_id,) = await _member_ids(db, owner)
    clock.advance(minutes=1)

    cleared = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    # register never moves ownership; the explicit join reclaims the board
    out = await board.board_register(caller=cleared)
    assert out["rebound"] == [] and out["merged"] == []
    assert await _owner_uuid(db, "cfg") == owner["session_uuid"]
    assert (await board.board_join(caller=cleared, slug="cfg"))["status"] == "success"
    assert await _member_ids(db, cleared) == [old_id]
    (b,) = await rows(db, "SELECT owner_uuid FROM board_boards WHERE slug = ?", "cfg")
    assert b["owner_uuid"] == cleared["session_uuid"]
    role = await rows(db, "SELECT role FROM board_members WHERE id = ?", old_id)
    assert role == [{"role": "owner"}]

    decided = await post(board, cleared, slug="cfg", kind="decided", summary="agreed")
    assert decided["status"] == "success", decided
    # the old uuid lost the board; the peer still cannot decide
    assert (await post(board, owner, slug="cfg", kind="update"))["code"] == "not_member"
    assert (await post(board, peer, slug="cfg", kind="decided"))["code"] == "not_owner"
    closed = await board.board_close(caller=cleared, slug="cfg", summary="done")
    assert closed["status"] == "success", closed


async def test_owner_join_after_clear_rebinds_the_owner_row(board, db, clock):
    owner = make_caller("config", ref="c0nf19")
    await open_board(board, owner, "cfg")
    (old_id,) = await _member_ids(db, owner)
    clock.advance(minutes=1)
    cleared = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    assert (await board.board_join(caller=cleared, slug="cfg"))["status"] == "success"
    assert await _member_ids(db, cleared) == [old_id]
    decided = await post(board, cleared, slug="cfg", kind="decided", summary="ok")
    assert decided["status"] == "success", decided


async def test_owner_row_is_never_rebound_across_different_refs(board, db, clock):
    owner = make_caller("config", ref="aaaaaa")
    await open_board(board, owner, "cfg")
    clock.advance(minutes=1)
    other = make_caller("config", ref="bbbbbb")
    out = await board.board_register(caller=other)
    assert out["rebound"] == []
    (b,) = await rows(db, "SELECT owner_uuid FROM board_boards WHERE slug = ?", "cfg")
    assert b["owner_uuid"] == owner["session_uuid"]
    joined = await board.board_join(caller=other, slug="cfg")
    assert joined["status"] == "success"
    (b,) = await rows(db, "SELECT owner_uuid FROM board_boards WHERE slug = ?", "cfg")
    assert b["owner_uuid"] == owner["session_uuid"]
    assert (await post(board, other, slug="cfg", kind="decided"))["code"] == "not_owner"


async def test_register_never_rebinds_across_different_refs(board, db, clock):
    owner = make_caller("owner")
    first = make_caller("twin", ref="aaaaaa")
    await open_board(board, owner, "hb")
    assert (await board.board_join(caller=first, slug="hb"))["status"] == "success"
    clock.advance(minutes=1)
    other = make_caller("twin", ref="bbbbbb")
    out = await board.board_register(caller=other)
    assert out["rebound"] == []
    assert len(await _member_ids_or_none(db, first)) == 1
    assert await _member_ids_or_none(db, other) == []


async def _owner_uuid(db, slug):
    (b,) = await rows(db, "SELECT owner_uuid FROM board_boards WHERE slug = ?", slug)
    return b["owner_uuid"]


# ------------------------------------------------------------------ PR #271 Codex review


async def test_omitted_ref_never_rebinds_across_stored_refs(board, db, clock):
    """HIGH1: a call without ref still carries its stored ref; conflicting refs never rebind."""
    owner = make_caller("config", ref="aaaaaa")
    await open_board(board, owner, "cfg")
    member = make_caller("twin", ref="m1")
    await board.board_register(caller=member)
    await open_board(board, owner, "hb", [{"name": "twin"}], mode="later")
    assert (await board.board_join(caller=member, slug="hb"))["status"] == "success"
    clock.advance(minutes=1)

    other = make_caller("config", ref="bbbbbb")
    await board.board_register(caller=other)
    twin2 = make_caller("twin", ref="m2")
    await board.board_register(caller=twin2)
    clock.advance(minutes=1)
    # later calls omit the ref: the stored refs (bbbbbb / m2) still conflict
    bare = {"session_uuid": other["session_uuid"], "session_name": "config"}
    out = await board.board_register(caller=bare)
    assert out["rebound"] == [] and out["merged"] == []
    joined = await board.board_join(caller=bare, slug="cfg")
    assert joined["status"] == "success"
    assert await _owner_uuid(db, "cfg") == owner["session_uuid"]
    bare_twin = {"session_uuid": twin2["session_uuid"], "session_name": "twin"}
    assert (await board.board_register(caller=bare_twin))["rebound"] == []
    assert len(await _member_ids_or_none(db, member)) == 1


async def test_caller_without_any_ref_only_rebinds_null_ref_rows(board, db, clock):
    """HIGH1: no stored ref on the caller -> a row whose stored ref is set is left alone."""
    owner = make_caller("config", ref="aaaaaa")
    await open_board(board, owner, "cfg")
    clock.advance(minutes=1)
    nameless = make_caller("config")
    assert (await board.board_join(caller=nameless, slug="cfg"))["status"] == "success"
    assert await _owner_uuid(db, "cfg") == owner["session_uuid"]
    assert len(await _member_ids_or_none(db, owner)) == 1

    plain = make_caller("plain")
    await open_board(board, make_caller("o2"), "p", [{"name": "plain"}], mode="later")
    await board.board_register(caller=plain)
    assert (await board.board_join(caller=plain, slug="p"))["status"] == "success"
    (old_id,) = await _member_ids(db, plain)
    clock.advance(minutes=1)
    reborn = make_caller("plain")
    assert (await board.board_register(caller=reborn))["rebound"] == ["p"]
    assert await _member_ids(db, reborn) == [old_id]


async def test_tied_claim_does_not_transfer_the_owner_row(board, db, clock):
    """MED3: same name+ref at the same instant is not a newer claim."""
    owner = make_caller("config", ref="c0nf19")
    await open_board(board, owner, "cfg")
    twin = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    out = await board.board_register(caller=twin)
    assert out["rebound"] == []
    assert await _owner_uuid(db, "cfg") == owner["session_uuid"]
    joined = await board.board_join(caller=twin, slug="cfg")
    assert joined["status"] == "success"
    assert await _owner_uuid(db, "cfg") == owner["session_uuid"]


async def test_older_claim_never_replaces_a_newer_owner(board, db, clock):
    """MED3: a registration whose claim is older than the holder's rebinds nothing."""
    owner = make_caller("config", ref="c0nf19")
    await open_board(board, owner, "cfg")
    late = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    # the owner re-asserts the name at t+2 ...
    clock.advance(minutes=2)
    assert (await board.board_register(caller=owner))["status"] == "success"
    # ... and `late`, stamped at t+1, gets the lock afterwards (join is the
    # only path that may rebind an owner row)
    clock.advance(minutes=-1)
    assert (await board.board_join(caller=late, slug="cfg"))["status"] == "success"
    assert await _owner_uuid(db, "cfg") == owner["session_uuid"]
    assert len(await _member_ids_or_none(db, owner)) == 1


async def test_migrated_null_claims_are_backfilled_once_not_revived(tmp_path, clock):
    """MED4: NULL name_seen_at is backfilled from last_seen_at at migration, never at read."""
    import sqlite3

    from core.board_engine import BoardEngine
    from persistence.sqlite import SQLiteBackend

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE board_sessions (session_uuid TEXT PRIMARY KEY, session_name TEXT NOT "
        "NULL, session_ref TEXT, project_path TEXT, last_seen_at TEXT NOT NULL)"
    )
    old = make_caller("sleepy", ref="r1")
    seen = clock().isoformat(timespec="microseconds")
    conn.execute(
        "INSERT INTO board_sessions VALUES (?, 'sleepy', 'r1', NULL, ?)",
        (old["session_uuid"], seen),
    )
    conn.commit()
    conn.close()

    sql = "SELECT name_seen_at FROM board_sessions WHERE session_uuid = ?"
    backend = SQLiteBackend(str(path))
    await backend.initialize()
    try:
        assert await rows(backend, sql, old["session_uuid"]) == [{"name_seen_at": seen}]
        board = BoardEngine(lambda: backend, now=clock)
        clock.advance(days=4)
        await board.board_digest(session_uuid=old["session_uuid"])  # heartbeat only
        await open_board(board, make_caller("owner"), "z", [{"name": "sleepy"}], mode="later")
        assert await _invited_uuid(backend, "z") == [None]  # expired name not revived
        async with backend.board_tx() as tx:
            await tx.execute("UPDATE board_sessions SET name_seen_at = NULL")
    finally:
        await backend.close()

    backend = SQLiteBackend(str(path))
    await backend.initialize()  # column exists: no second backfill
    try:
        assert await rows(backend, sql, old["session_uuid"]) == [{"name_seen_at": None}]
    finally:
        await backend.close()


async def test_resolve_ignores_a_null_name_claim(board, db, clock):
    """MED4: a row with no name claim is not live, however fresh its heartbeat."""
    old = make_caller("sleepy", ref="r1")
    await board.board_register(caller=old)
    async with db.board_tx() as tx:
        await tx.execute(
            "UPDATE board_sessions SET name_seen_at = NULL WHERE session_uuid = ?",
            old["session_uuid"],
        )
    await board.board_digest(session_uuid=old["session_uuid"])
    await open_board(board, make_caller("owner"), "z", [{"name": "sleepy"}], mode="later")
    assert await _invited_uuid(db, "z") == [None]


async def test_postgres_migration_backfills_name_seen_at_once(db):
    """MED4 (PG): the column add backfills; a later startup does not touch NULLs again."""
    import pytest

    from persistence.postgresql import _MIGRATIONS, PostgreSQLBackend

    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("PostgreSQL only")
    (stmt,) = [m for m in _MIGRATIONS if m.startswith("DO $$") and "name_seen_at" in m]
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    async with db.board_tx() as tx:
        await tx.execute("ALTER TABLE board_sessions DROP COLUMN name_seen_at")
        await tx.execute(
            "INSERT INTO board_sessions (session_uuid, session_name, last_seen_at) "
            "VALUES ('u-old', 'n', ?)",
            t0,
        )
        await tx.execute(stmt)
        (row,) = await tx.fetch(
            "SELECT name_seen_at = last_seen_at AS same FROM board_sessions "
            "WHERE session_uuid = 'u-old'"
        )
        assert row["same"] is True
        await tx.execute("UPDATE board_sessions SET name_seen_at = NULL")
        await tx.execute(stmt)  # column exists now: no second backfill
        (row,) = await tx.fetch("SELECT name_seen_at FROM board_sessions")
        assert row["name_seen_at"] is None


async def test_push_routes_a_renamed_member_by_its_current_name_and_ref(board, db, clock):
    """MED5: a renamed member that dropped its ref is addressed by name+ref it holds now."""
    owner = make_caller("owner")
    worker = make_caller("worker", ref="w1")
    await board.board_register(caller=worker)
    await open_board(board, owner, "hb", [{"name": "worker", "ref": "w1"}], mode="later")
    assert (await board.board_join(caller=worker, slug="hb"))["status"] == "success"
    clock.advance(minutes=1)
    renamed = {"session_uuid": worker["session_uuid"], "session_name": "pilot"}
    # ref dropped with the old name; the invite row still carries worker/w1
    await board.board_register(caller=renamed)
    (inv,) = await rows(
        db, "SELECT invite_ref FROM board_members WHERE session_uuid = ?", worker["session_uuid"]
    )
    assert inv["invite_ref"] == "w1"
    out = await post(board, owner, slug="hb", kind="update", summary="ping")
    assert out["status"] == "success", out
    (target,) = out["push_to"]
    assert target["address"]["name"] == "pilot"
    assert target["address"].get("ref") is None
    async with db.board_tx() as tx:
        assert await board._resolve(tx, BoardAddress(name="pilot"), clock()) == (
            worker["session_uuid"],
            None,
        )


async def test_merged_stale_rows_keep_the_furthest_cursor_and_are_reported(board, db, clock):
    """MED6: caller already has a row; stale rows merge into it and register says so."""
    owner = make_caller("owner")
    old = make_caller("worker", ref="w1")
    await board.board_register(caller=old)
    await open_board(board, owner, "hb", [{"name": "worker"}], mode="later")
    assert (await board.board_join(caller=old, slug="hb"))["status"] == "success"

    # a second uuid with the same name+ref joins at the same instant as old's last
    # claim (a tie, so nothing is rebound and it gets a fresh member row)...
    new = {**old, "session_uuid": make_caller("x")["session_uuid"]}
    assert (await board.board_join(caller=new, slug="hb"))["status"] == "success"
    assert len(await _member_ids_or_none(db, old)) == 1

    async def cursor_of(who):
        (row,) = await rows(
            db,
            "SELECT last_read_seq FROM board_members WHERE session_uuid = ?",
            who["session_uuid"],
        )
        return row["last_read_seq"]

    # ...posts arrive after that join and only old reads them, so old's cursor
    # is strictly ahead of new's: only cursor preservation can carry it over
    for i in range(3):
        await post(board, owner, slug="hb", kind="update", summary=f"u{i}")
    assert (await board.board_read(caller=old, slug="hb"))["status"] == "success"
    old_cursor = await cursor_of(old)
    assert old_cursor > await cursor_of(new)

    # ...then new registers later, so old's row is superseded and merges into new's
    clock.advance(minutes=1)
    out = await board.board_register(caller=new)
    assert out["rebound"] == []
    assert out["merged"] == ["hb"]
    assert await _member_ids_or_none(db, old) == []
    assert await cursor_of(new) == old_cursor


async def test_continue_with_inherited_name_does_not_take_the_board(board, db, clock):
    """HIGH2 (decided: rebind members only): register never moves ownership.

    A `--continue` fork that first registers with the live owner's inherited
    name+ref (newer claim, same ref) leaves the owner row and owner_uuid alone,
    and after its rename the original owner still holds the board.
    """
    owner = make_caller("market-connector", ref="bcc93f")
    await open_board(board, owner, "mc")
    (owner_row,) = await _member_ids(db, owner)
    clock.advance(minutes=1)
    pilot = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    out = await board.board_register(caller=pilot)
    assert out["rebound"] == [] and out["merged"] == []
    clock.advance(minutes=1)
    renamed = {"session_uuid": pilot["session_uuid"], "session_name": "pilot-market-connector"}
    await board.board_register(caller=renamed)
    assert await _owner_uuid(db, "mc") == owner["session_uuid"]
    assert await _member_ids(db, owner) == [owner_row]
    assert await _member_ids_or_none(db, pilot) == []
    assert (await post(board, owner, slug="mc", kind="decided", summary="ok"))["status"] == (
        "success"
    )


async def test_register_rebinds_member_rows_but_leaves_the_owner_row(board, db, clock):
    """HIGH2: owner of one board, member of another; register moves only the member row."""
    me = make_caller("config", ref="c0nf19")
    await open_board(board, me, "mine")
    await open_board(board, make_caller("other"), "theirs", [{"name": "config"}], mode="later")
    assert (await board.board_join(caller=me, slug="theirs"))["status"] == "success"
    (owner_row,) = await rows(
        db,
        "SELECT m.id FROM board_members m JOIN board_boards b ON b.id = m.board_id "
        "WHERE b.slug = 'mine' AND m.session_uuid = ?",
        me["session_uuid"],
    )
    clock.advance(minutes=1)
    cleared = {**me, "session_uuid": make_caller("x")["session_uuid"]}
    out = await board.board_register(caller=cleared)
    assert out["rebound"] == ["theirs"]
    assert await _owner_uuid(db, "mine") == me["session_uuid"]
    still = await rows(
        db, "SELECT session_uuid, role FROM board_members WHERE id = ?", owner_row["id"]
    )
    assert still == [{"session_uuid": me["session_uuid"], "role": "owner"}]


async def test_register_rebinds_a_row_whose_old_ref_was_null(board, db, clock):
    owner = make_caller("owner")
    first = make_caller("solo")
    await open_board(board, owner, "hb")
    assert (await board.board_join(caller=first, slug="hb"))["status"] == "success"
    (old_id,) = await _member_ids(db, first)
    clock.advance(minutes=1)
    reborn = make_caller("solo", ref="s1")
    out = await board.board_register(caller=reborn)
    assert out["rebound"] == ["hb"]
    assert await _member_ids(db, reborn) == [old_id]


# ------------------------------------------------------------------ PR #271 Codex review 2


def _pg_only(db):
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("PostgreSQL concurrency only")


async def _blocked_or_done(db, task, timeout=5.0):
    """Wait until `task` finished or some backend in this database waits on a lock."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if task.done():
            return
        (n,) = await rows(
            db,
            "SELECT COUNT(*) AS n FROM pg_stat_activity "
            "WHERE wait_event_type = 'Lock' AND datname = current_database()",
        )
        if n["n"] > 0:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("neither finished nor blocked on a lock")


async def _stale_invite(board, owner, who, slug, clock):
    """`who` claimed its name with a ref, went quiet; an invite of it stays unresolved."""
    await board.board_list(caller=who)  # stores name + ref
    clock.advance(days=4)
    await open_board(
        board,
        owner,
        slug,
        [{"name": who["session_name"], "ref": who["session_ref"]}],
        mode="later",
    )
    assert await _invited_uuid(db_of(board), slug) == [None]


def db_of(board):
    return board._get_database()


async def test_register_without_ref_resolves_an_invite_by_its_stored_ref(board, db, clock):
    """R1: unresolved invites match the STORED ref, as rebind does."""
    worker = make_caller("worker", ref="w1")
    await _stale_invite(board, make_caller("owner"), worker, "z", clock)
    bare = {"session_uuid": worker["session_uuid"], "session_name": "worker"}
    out = await board.board_register(caller=bare)
    assert out["resolved"] == ["z"]
    assert await _invited_uuid(db, "z") == [worker["session_uuid"]]


async def test_join_without_ref_claims_the_invite_instead_of_a_second_row(board, db, clock):
    """R1: join omitting the ref takes the unresolved invite row, not a fresh one."""
    worker = make_caller("worker", ref="w1")
    await _stale_invite(board, make_caller("owner"), worker, "j", clock)
    (invite,) = await rows(
        db,
        "SELECT m.id FROM board_members m JOIN board_boards b ON b.id = m.board_id "
        "WHERE b.slug = 'j' AND m.session_uuid IS NULL",
    )
    bare = {"session_uuid": worker["session_uuid"], "session_name": "worker"}
    assert (await board.board_join(caller=bare, slug="j"))["status"] == "success"
    assert await _member_ids(db, worker) == [invite["id"]]
    left = await rows(db, "SELECT id FROM board_members WHERE session_uuid IS NULL")
    assert left == []


async def test_legacy_claim_text_without_fraction_backfills_canonically(tmp_path):
    """R2: the SQLite backfill writes the canonical text form, not the legacy value."""
    import sqlite3

    from persistence.sqlite import SQLiteBackend

    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE board_sessions (session_uuid TEXT PRIMARY KEY, session_name TEXT NOT "
        "NULL, session_ref TEXT, project_path TEXT, last_seen_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO board_sessions VALUES ('u', 'n', NULL, NULL, '2026-12-06T12:00:00+00:00')"
    )
    conn.commit()
    conn.close()
    backend = SQLiteBackend(str(path))
    await backend.initialize()
    try:
        (row,) = await rows(backend, "SELECT name_seen_at FROM board_sessions")
        assert row["name_seen_at"] == "2026-12-06T12:00:00.000000+00:00"
    finally:
        await backend.close()


async def test_tie_with_a_legacy_claim_text_does_not_transfer_the_owner(board, db, clock):
    """R2: a legacy stored claim at the same instant is a tie, never an older claim."""
    owner = make_caller("config", ref="c0nf19")
    await open_board(board, owner, "cfg")
    legacy = clock() if isinstance(db, PostgreSQLBackend) else "2026-12-06T12:00:00+00:00"
    async with db.board_tx() as tx:
        await tx.execute(
            "UPDATE board_sessions SET name_seen_at = ? WHERE session_uuid = ?",
            legacy,
            owner["session_uuid"],
        )
    twin = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    assert (await board.board_join(caller=twin, slug="cfg"))["status"] == "success"
    assert await _owner_uuid(db, "cfg") == owner["session_uuid"]
    assert (await board.board_register(caller=twin))["merged"] == []
    assert len(await _member_ids_or_none(db, owner)) == 1


async def test_delayed_call_does_not_roll_back_a_newer_claim(board, db, clock):
    """R3: a call stamped earlier than the stored claim leaves the registry row alone."""
    me = make_caller("old-name", ref="r1")
    await board.board_register(caller=me)
    clock.advance(minutes=2)
    renamed = {"session_uuid": me["session_uuid"], "session_name": "new-name"}
    await board.board_register(caller=renamed)
    t2 = clock()
    clock.advance(minutes=-1)  # a call issued before the rename commits after it
    out = await board.board_register(caller=me)
    assert out["status"] == "success"
    (row,) = await rows(
        db,
        "SELECT session_name, session_ref, name_seen_at FROM board_sessions WHERE session_uuid = ?",
        me["session_uuid"],
    )
    assert (row["session_name"], row["session_ref"]) == ("new-name", None)
    assert as_datetime(row["name_seen_at"]) == t2


async def test_old_uuid_read_racing_a_rebind_leaves_the_cursor_alone(board, db, clock):
    """R4 (PG): an old uuid's read that waited on a rebind of its row advances nothing."""
    _pg_only(db)
    owner = make_caller("owner")
    old = make_caller("worker", ref="w1")
    await board.board_register(caller=old)
    await open_board(board, owner, "hb", [{"name": "worker"}], mode="later")
    assert (await board.board_join(caller=old, slug="hb"))["status"] == "success"
    for i in range(3):
        await post(board, owner, slug="hb", kind="update", summary=f"u{i}")
    (mid,) = await _member_ids(db, old)
    sql = "SELECT last_read_seq FROM board_members WHERE id = ?"
    (before,) = await rows(db, sql, mid)

    new_uuid = make_caller("x")["session_uuid"]
    async with db.board_tx() as rebind:  # the rebind of board_join, held open
        await rebind.execute(
            "UPDATE board_members SET session_uuid = ? WHERE id = ?", new_uuid, mid
        )
        reader = asyncio.create_task(board.board_read(caller=old, slug="hb"))
        await _blocked_or_done(db, reader)
        assert not reader.done()
    out = await reader
    assert out["code"] == "not_member"
    assert await rows(db, sql, mid) == [before]


async def test_register_racing_an_invite_resolves_it(board, db, clock):
    """R5 (PG): register and invite of one name serialise, so the invite resolves."""
    _pg_only(db)
    owner = make_caller("owner")
    await open_board(board, owner, "race")
    bob = make_caller("bob", ref="b1")
    original = board._resolve
    resolved = asyncio.Event()
    release = asyncio.Event()

    async def paused(tx, addr, now):
        out = await original(tx, addr, now)
        if addr.name == "bob":  # bob is unknown here: the invite will be unresolved
            resolved.set()
            await release.wait()
        return out

    board._resolve = paused
    invite = asyncio.create_task(
        board.board_invite(
            caller=owner, slug="race", invitees=[{"name": "bob", "ref": "b1"}], mode="later"
        )
    )
    await asyncio.wait_for(resolved.wait(), 5)
    register = asyncio.create_task(board.board_register(caller=bob))
    await _blocked_or_done(db, register)
    release.set()
    invited, registered = await asyncio.gather(invite, register)
    assert invited["status"] == "success", invited
    assert registered["resolved"] == ["race"]
    assert await _invited_uuid(db, "race") == [bob["session_uuid"]]


async def test_push_target_names_the_bound_member_not_a_newer_fork(board, db, clock):
    """R6: a retained owner's push targets its own member row, not a newer fork's.

    The target never carries a session_uuid (identity is self-asserted, so it must
    not be handed to other members).
    """
    owner = make_caller("lead", ref="l1")
    member = make_caller("helper")
    await board.board_register(caller=member)
    await open_board(board, owner, "hb", [{"name": "helper"}], mode="later")
    assert (await board.board_join(caller=member, slug="hb"))["status"] == "success"
    clock.advance(minutes=1)
    fork = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    assert (await board.board_register(caller=fork))["rebound"] == []
    out = await post(board, member, slug="hb", kind="update", summary="hi")
    (target,) = out["push_to"]
    assert [target["member_id"]] == await _member_ids(db, owner)
    assert "session_uuid" not in target
    assert target["address"] == {"name": "lead", "ref": "l1"}


async def test_transfer_resolves_the_target_among_members_only(board, db, clock):
    """R6: a newer non-member with the member's name+ref does not hijack a transfer."""
    owner = make_caller("lead")
    member = make_caller("helper", ref="h1")
    await board.board_register(caller=member)
    await open_board(board, owner, "hb", [{"name": "helper"}], mode="later")
    assert (await board.board_join(caller=member, slug="hb"))["status"] == "success"
    clock.advance(minutes=1)
    fork = {**member, "session_uuid": make_caller("x")["session_uuid"]}
    await board.board_list(caller=fork)  # newer claim of helper/h1, not a member
    out = await board.board_transfer_owner(
        caller=owner, slug="hb", new_owner={"name": "helper", "ref": "h1"}
    )
    assert out["status"] == "success", out
    assert await _owner_uuid(db, "hb") == member["session_uuid"]


async def test_transfer_by_name_refuses_an_expired_member(board, db, clock):
    """F1: a name-only transfer never hands the board to a member whose claim expired."""
    owner = make_caller("lead")
    member = make_caller("helper", ref="h1")
    await board.board_register(caller=member)
    await open_board(board, owner, "hb", [{"name": "helper"}], mode="later")
    assert (await board.board_join(caller=member, slug="hb"))["status"] == "success"
    clock.advance(days=4)
    # a different live session now carries the name, under another ref, off the board
    await board.board_list(caller=make_caller("helper", ref="h2"))
    out = await board.board_transfer_owner(caller=owner, slug="hb", new_owner={"name": "helper"})
    assert out["status"] == "error" and out["code"] == "stale_member", out
    assert await _owner_uuid(db, "hb") == owner["session_uuid"]
    # once the member's own session claims the name again, the transfer goes through
    await board.board_list(caller=member)
    out = await board.board_transfer_owner(
        caller=owner, slug="hb", new_owner={"name": "helper", "ref": "h1"}
    )
    assert out["status"] == "success", out
    assert await _owner_uuid(db, "hb") == member["session_uuid"]


async def _reclaim_setup(board, db, clock):
    """Owner row (config) and the /clear'd owner's scratch member row on board 'cfg'."""
    owner = make_caller("config", ref="c0nf19")
    peer = make_caller("peer", ref="p1")
    await board.board_register(caller=peer)
    await open_board(board, owner, "cfg", [{"name": "peer"}], mode="later")
    assert (await board.board_join(caller=peer, slug="cfg"))["status"] == "success"
    (owner_row,) = await _member_ids(db, owner)
    clock.advance(minutes=1)
    scratch = {"session_uuid": make_caller("x")["session_uuid"], "session_name": "scratch"}
    assert (await board.board_join(caller=scratch, slug="cfg"))["status"] == "success"
    (own_row,) = await _member_ids(db, scratch)
    return owner, peer, scratch, owner_row, own_row


async def _reclaim(board, clock, owner, scratch):
    clock.advance(minutes=1)
    reclaimed = {**owner, "session_uuid": scratch["session_uuid"]}
    assert (await board.board_join(caller=reclaimed, slug="cfg"))["status"] == "success"
    return reclaimed


_TO_BOTH = [{"name": "scratch"}, {"name": "config", "ref": "c0nf19"}]


_PUSH_COLS = (
    "SELECT id, post_seq, member_id, origin_member_id, state, bundled_into, leased_until, "
    "sent_at FROM board_pushes"
)


async def _push_snapshot(db, where="", *args):
    return await rows(db, _PUSH_COLS + where + " ORDER BY id", *args)


async def _member_snapshot(db):
    return await rows(
        db,
        "SELECT id, session_uuid, last_read_seq, last_pushed_at, last_push_id "
        "FROM board_members ORDER BY id",
    )


async def _pending_mix(board, db, clock):
    """Scratch's member row holds one push in every unsettled state before the reclaim.

    At t0+12 (after _reclaim) scratch's row holds p0 owed with its lease ended,
    p1 bundled into p2, p2 an owed carrier leased until t0+21, and p3 queued.
    The owner row holds p0 sent, p1 bundled into its own p2 carrier (leased
    until t0+21), and p3 queued.
    """
    owner, peer, scratch, owner_row, own_row = await _reclaim_setup(board, db, clock)
    t0 = clock()
    p0 = await post(board, peer, slug="cfg", kind="update", summary="p0")
    assert sorted(t["member_id"] for t in p0["push_to"]) == sorted([owner_row, own_row]), p0
    await board.board_mark_pushed(caller=peer, seq=p0["seq"], sent=[owner_row])
    clock.advance(minutes=1)
    p1 = await post(board, peer, slug="cfg", kind="update", summary="p1")
    assert p1["coalesced_count"] == 2, p1
    clock.advance(minutes=10)  # p0's lease to its post result has ended
    p2 = await post(
        board, peer, slug="cfg", kind="handoff", summary="p2", to=_TO_BOTH, idempotency_key="k2"
    )
    assert p2["status"] == "success", p2
    p3 = await post(board, peer, slug="cfg", kind="update", summary="p3")
    assert p3["coalesced_count"] == 2, p3
    seqs = {k: v["seq"] for k, v in (("p0", p0), ("p1", p1), ("p2", p2), ("p3", p3))}
    return owner, peer, scratch, owner_row, own_row, seqs, t0


def _mine(owed, member_id):
    return [o for o in owed if o["member_id"] == member_id]


async def test_reclaim_sends_every_pending_push_of_the_old_row_to_the_digest(board, db, clock):
    """(a) queued, owed, leased and bundled rows end in 'digest'; nothing offers them again."""
    owner, peer, scratch, owner_row, own_row, seqs, t0 = await _pending_mix(board, db, clock)
    mine_before = await _push_snapshot(db, " WHERE member_id = ?", own_row)
    assert sorted(r["state"] for r in mine_before) == ["bundled", "owed", "owed", "queued"]
    reclaimed = await _reclaim(board, clock, owner, scratch)
    assert await _member_ids(db, reclaimed) == [owner_row]
    assert await _push_snapshot(db, " WHERE member_id = ?", own_row) == []
    moved = await _push_snapshot(db, " WHERE origin_member_id = ?", own_row)
    assert [r["id"] for r in moved] == [r["id"] for r in mine_before]
    for r in moved:
        assert r["state"] == "digest", r
        assert r["member_id"] == owner_row, r
        assert r["bundled_into"] is None, r
    # the lease boundary (claim's <=), p0's sweep boundary (sweep's <), and past both
    for minutes in (12, 21, 30, 31, 42):
        clock.t = t0 + timedelta(minutes=minutes)
        replay = await post(
            board, peer, slug="cfg", kind="handoff", summary="p2", to=_TO_BOTH, idempotency_key="k2"
        )
        assert replay["replayed"] is True, replay
        assert own_row not in [t["member_id"] for t in replay["push_to"]], (minutes, replay)
        owed = (await board.board_owed(caller=peer))["owed"]
        assert own_row not in [o["member_id"] for o in owed], (minutes, owed)
        assert await _push_snapshot(db, " WHERE origin_member_id = ?", own_row) == moved


async def test_reclaimed_pushes_reach_the_session_through_its_digest(board, db, clock):
    """(b) the posts behind them show as unread in board_digest until they are read.

    board_join itself reads up to 20 posts (those were seen), so 20 more queued
    posts make sure some of the reclaimed rows' posts are still unread after it.
    """
    owner, peer, scratch, owner_row, own_row, seqs, _ = await _pending_mix(board, db, clock)
    fillers = [
        (await post(board, peer, slug="cfg", kind="update", summary=f"f{i}"))["seq"]
        for i in range(20)
    ]
    clock.advance(minutes=1)
    reclaimed = {**owner, "session_uuid": scratch["session_uuid"]}
    joined = await board.board_join(caller=reclaimed, slug="cfg")
    assert joined["status"] == "success", joined
    seen = {p["seq"] for p in joined["posts"]}
    assert set(seqs.values()) <= seen, joined
    unread = [s for s in fillers if s not in seen]
    assert unread, seen
    moved = await _push_snapshot(db, " WHERE origin_member_id = ?", own_row)
    assert set(unread) <= {r["post_seq"] for r in moved if r["state"] == "digest"}
    digest = (await board.board_digest(session_uuid=reclaimed["session_uuid"]))["digest"]
    assert f'- cfg: {len(unread)} unread, last update "f19"' in digest, digest
    # the author is not told it owes a push the digest now covers
    theirs = (await board.board_digest(session_uuid=peer["session_uuid"]))["digest"]
    assert f"post {seqs['p0']}:" not in theirs, theirs
    # once read, they were seen
    await board.board_read(caller=reclaimed, slug="cfg", limit=100)
    digest = (await board.board_digest(session_uuid=reclaimed["session_uuid"]))["digest"]
    assert "- cfg: " not in digest, digest


async def test_late_acks_on_reclaimed_pushes_change_nothing(board, db, clock):
    """(c) success and failure acks are accepted but touch no throttle or owner-gone state."""
    owner, peer, scratch, owner_row, own_row, seqs, _ = await _pending_mix(board, db, clock)
    await _reclaim(board, clock, owner, scratch)
    pushes = await _push_snapshot(db)
    members = await _member_snapshot(db)
    for seq in seqs.values():
        for kw in ({"sent": [own_row]}, {"failed": [own_row]}):
            out = await board.board_mark_pushed(caller=peer, seq=seq, **kw)
            assert out["status"] == "success", out
            assert (out["sent"], out["failed"]) == (0, 0), out
    assert await _push_snapshot(db) == pushes
    assert await _member_snapshot(db) == members
    theirs = (await board.board_digest(session_uuid=peer["session_uuid"]))["digest"]
    assert "owner gone" not in theirs, theirs


async def test_reclaim_leaves_the_surviving_rows_own_pushes_to_deliver(board, db, clock):
    """(d) the owner row's pending pushes are untouched and still deliver normally."""
    owner, peer, scratch, owner_row, own_row, seqs, t0 = await _pending_mix(board, db, clock)
    before = await _push_snapshot(db, " WHERE member_id = ?", owner_row)
    await _reclaim(board, clock, owner, scratch)
    after = await _push_snapshot(db, " WHERE member_id = ? AND origin_member_id IS NULL", owner_row)
    assert after == before
    clock.t = t0 + timedelta(minutes=30)  # p2's lease and the 15-min window have ended
    mine = _mine((await board.board_owed(caller=peer))["owed"], owner_row)
    assert sorted((o["seq"], o["member_id"]) for o in mine) == [
        (seqs["p2"], owner_row),
        (seqs["p3"], owner_row),
    ], mine
    (handoff,) = [o for o in mine if o["seq"] == seqs["p2"]]
    assert handoff["line"].startswith(ACTION_PREFIX), handoff
    assert f"(+1 queued: seq {seqs['p1']};" in handoff["line"], handoff
    for o in mine:
        out = await board.board_mark_pushed(caller=peer, seq=o["seq"], sent=[o["member_id"]])
        assert out["sent"] == 1, (o, out)
    left = await _push_snapshot(
        db, " WHERE member_id = ? AND state IN ('owed', 'queued', 'bundled')", owner_row
    )
    assert left == []
    (p1,) = await _push_snapshot(
        db,
        " WHERE post_seq = ? AND member_id = ? AND origin_member_id IS NULL",
        seqs["p1"],
        owner_row,
    )
    assert p1["state"] == "sent", p1


async def test_a_second_reclaim_is_harmless(board, db, clock):
    """(e) a later reclaim sends only its own row's pushes to the digest; a repeat is a no-op."""
    owner, peer, scratch, owner_row, own_row, seqs, t0 = await _pending_mix(board, db, clock)
    await _reclaim(board, clock, owner, scratch)
    first = await _push_snapshot(db)
    clock.advance(minutes=1)
    scratch2 = {"session_uuid": make_caller("y")["session_uuid"], "session_name": "scratch2"}
    assert (await board.board_join(caller=scratch2, slug="cfg"))["status"] == "success"
    (own_row2,) = await _member_ids(db, scratch2)
    p4 = await post(board, peer, slug="cfg", kind="update", summary="p4")
    assert [t["member_id"] for t in p4["push_to"]] == [own_row2], p4
    reclaimed2 = await _reclaim(board, clock, owner, scratch2)
    assert await _member_ids(db, reclaimed2) == [owner_row]
    assert await _owner_uuid(db, "cfg") == reclaimed2["session_uuid"]
    ids = [r["id"] for r in first]
    marks = ", ".join("?" for _ in ids)
    assert await _push_snapshot(db, f" WHERE id IN ({marks})", *ids) == first
    (moved,) = await _push_snapshot(db, " WHERE origin_member_id = ?", own_row2)
    assert (moved["post_seq"], moved["state"], moved["member_id"]) == (
        p4["seq"],
        "digest",
        owner_row,
    ), moved
    second = await _push_snapshot(db)
    members = await _member_snapshot(db)
    await board.board_join(caller=reclaimed2, slug="cfg")
    assert await _push_snapshot(db) == second
    assert await _member_snapshot(db) == members
    clock.t = t0 + timedelta(minutes=30)
    owed = (await board.board_owed(caller=peer))["owed"]
    assert not {own_row, own_row2} & {o["member_id"] for o in owed}, owed


async def test_reclaim_never_rewrites_settled_handoff_history(board, db, clock):
    """G4: a settled handoff to both rows keeps both recipients in board_read."""
    owner, peer, scratch, owner_row, own_row = await _reclaim_setup(board, db, clock)
    hand = await post(board, peer, slug="cfg", kind="handoff", summary="both", to=_TO_BOTH)
    assert hand["status"] == "success", hand
    await board.board_mark_pushed(caller=peer, seq=hand["seq"], sent=[own_row, owner_row])
    # something still pending for scratch, so the reclaim has pushes to send to the digest
    later = await post(board, peer, slug="cfg", kind="update", summary="later")
    assert later["coalesced_count"] == 2, later
    before = await rows(db, "SELECT to_addresses FROM board_posts WHERE seq = ?", hand["seq"])
    await _reclaim(board, clock, owner, scratch)
    after = await rows(db, "SELECT to_addresses FROM board_posts WHERE seq = ?", hand["seq"])
    assert after == before
    read = await board.board_read(caller=peer, slug="cfg")
    (view,) = [p for p in read["posts"] if p["seq"] == hand["seq"]]
    assert sorted(a["member_id"] for a in view["to"]) == sorted([own_row, owner_row])


async def _carrier_fails_after_reclaim(board, db, clock):
    """Reclaim; the retired copy's ack is a no-op; the surviving carrier then fails."""
    owner, peer, scratch, owner_row, own_row, seqs, _ = await _pending_mix(board, db, clock)
    reclaimed = await _reclaim(board, clock, owner, scratch)
    clock.advance(minutes=1)
    out = await board.board_mark_pushed(caller=peer, seq=seqs["p2"], sent=[own_row])
    assert (out["sent"], out["failed"]) == (0, 0), out
    out = await board.board_mark_pushed(caller=peer, seq=seqs["p2"], failed=[owner_row])
    assert out["failed"] == 1, out
    return reclaimed, peer


async def test_a_live_owner_is_not_gone_after_a_failed_push(board, db, clock):
    """Finding 4: any call from the owner after the failure keeps the board theirs."""
    reclaimed, peer = await _carrier_fails_after_reclaim(board, db, clock)
    clock.advance(minutes=1)
    await board.board_digest(session_uuid=reclaimed["session_uuid"])
    theirs = (await board.board_digest(session_uuid=peer["session_uuid"]))["digest"]
    assert "owner gone" not in theirs, theirs
    out = await board.board_transfer_owner(
        caller=peer, slug="cfg", new_owner={"name": "peer", "ref": "p1"}
    )
    assert out["status"] == "error" and out["code"] == "not_owner", out
    assert await _owner_uuid(db, "cfg") == reclaimed["session_uuid"]


async def test_a_delayed_heartbeat_cannot_make_a_live_owner_look_gone(board, db, clock):
    """A digest stamped before the failure, arriving late, never rolls last_seen_at back."""
    reclaimed, peer = await _carrier_fails_after_reclaim(board, db, clock)
    failed_at = clock.t
    clock.advance(minutes=1)
    await board.board_digest(session_uuid=reclaimed["session_uuid"])
    fresh = clock.t
    clock.t = failed_at - timedelta(minutes=1)
    await board.board_digest(session_uuid=reclaimed["session_uuid"])
    (row,) = await rows(
        db,
        "SELECT last_seen_at FROM board_sessions WHERE session_uuid = ?",
        reclaimed["session_uuid"],
    )
    assert as_datetime(row["last_seen_at"]) == fresh, row
    clock.t = fresh + timedelta(minutes=1)
    theirs = (await board.board_digest(session_uuid=peer["session_uuid"]))["digest"]
    assert "owner gone" not in theirs, theirs
    out = await board.board_transfer_owner(
        caller=peer, slug="cfg", new_owner={"name": "peer", "ref": "p1"}
    )
    assert out["status"] == "error" and out["code"] == "not_owner", out
    assert await _owner_uuid(db, "cfg") == reclaimed["session_uuid"]


async def test_a_legacy_format_heartbeat_is_not_rolled_back_by_a_delayed_digest(board, db, clock):
    """SQLite: stored 12:15 in legacy text, failure 12:14, delayed canonical 12:13 digest."""
    if isinstance(db, PostgreSQLBackend):
        pytest.skip("TIMESTAMPTZ compares by instant")
    reclaimed, peer = await _carrier_fails_after_reclaim(board, db, clock)
    stored = clock.t + timedelta(minutes=1)
    legacy = stored.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S+00:00")
    async with db.board_tx() as tx:
        await tx.execute(
            "UPDATE board_sessions SET last_seen_at = ? WHERE session_uuid = ?",
            legacy,
            reclaimed["session_uuid"],
        )
    clock.t = stored - timedelta(minutes=2)
    await board.board_digest(session_uuid=reclaimed["session_uuid"])
    (row,) = await rows(
        db,
        "SELECT last_seen_at FROM board_sessions WHERE session_uuid = ?",
        reclaimed["session_uuid"],
    )
    assert as_datetime(row["last_seen_at"]) == stored, row
    clock.t = stored + timedelta(minutes=1)
    out = await board.board_transfer_owner(
        caller=peer, slug="cfg", new_owner={"name": "peer", "ref": "p1"}
    )
    assert out["status"] == "error" and out["code"] == "not_owner", out
    assert await _owner_uuid(db, "cfg") == reclaimed["session_uuid"]


async def test_sqlite_migration_normalises_legacy_board_session_times(tmp_path):
    """Legacy last_seen_at/name_seen_at text is rewritten canonically, once."""
    import sqlite3

    from persistence.sqlite import SQLiteBackend

    path = tmp_path / "legacy_times.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE board_sessions (session_uuid TEXT PRIMARY KEY, session_name TEXT NOT "
        "NULL, session_ref TEXT, project_path TEXT, last_seen_at TEXT NOT NULL, "
        "name_seen_at TEXT)"
    )
    conn.execute(
        "INSERT INTO board_sessions VALUES "
        "('u', 'n', NULL, NULL, '2026-12-06 12:15:00+00:00', '2026-12-06 14:00:00+02:00')"
    )
    conn.commit()
    conn.close()
    for _ in range(2):  # the second initialize must be a no-op
        backend = SQLiteBackend(str(path))
        await backend.initialize()
        try:
            (row,) = await rows(backend, "SELECT last_seen_at, name_seen_at FROM board_sessions")
            assert row["last_seen_at"] == "2026-12-06T12:15:00.000000+00:00"
            assert row["name_seen_at"] == "2026-12-06T12:00:00.000000+00:00"
        finally:
            await backend.close()


async def test_a_silent_owner_after_a_failed_push_can_be_claimed(board, db, clock):
    """Finding 4 counterpart: with no sign of life since the failure, a member may claim."""
    reclaimed, peer = await _carrier_fails_after_reclaim(board, db, clock)
    clock.advance(minutes=1)
    theirs = (await board.board_digest(session_uuid=peer["session_uuid"]))["digest"]
    assert "owner gone" in theirs and "push failed" in theirs, theirs
    out = await board.board_transfer_owner(
        caller=peer, slug="cfg", new_owner={"name": "peer", "ref": "p1"}
    )
    assert out["status"] == "success", out
    assert await _owner_uuid(db, "cfg") == peer["session_uuid"]


async def test_drop_superseded_removes_nothing_when_the_caller_has_no_claim_on_the_name(
    board, db, clock
):
    """A rename racing the stale loop leaves `own` unresolved; the old row is not deleted."""
    owner = make_caller("lead")
    worker = make_caller("worker", ref="w1")
    await board.board_register(caller=worker)
    await open_board(board, owner, "ds", [{"name": "worker"}], mode="later")
    assert (await board.board_join(caller=worker, slug="ds"))["status"] == "success"
    clock.advance(minutes=1)
    fork = {**worker, "session_uuid": make_caller("x")["session_uuid"]}
    await board.board_list(caller=fork)  # newer claim of worker/w1, no member row
    async with board._tx() as tx:
        (bid,) = [r["id"] for r in await tx.fetch("SELECT id FROM board_boards WHERE slug = 'ds'")]
        assert await board._drop_superseded(tx, bid, _caller(fork)) is False
    assert await _member_ids(db, worker)


async def test_join_that_rebinds_a_row_leaves_no_stray_name_only_invite(board, db, clock):
    """A name-only reinvite of a rebound member must not wait for a later same-name register."""
    owner = make_caller("lead")
    member = make_caller("helper", ref="h1")
    await board.board_register(caller=member)
    await open_board(board, owner, "inv", [{"name": "helper"}], mode="later")
    assert (await board.board_join(caller=member, slug="inv"))["status"] == "success"
    clock.advance(days=4)  # the member's claim expires
    out = await board.board_invite(caller=owner, slug="inv", invitees=[{"name": "helper"}])
    assert out["status"] == "success", out
    assert await _invited_uuid(db, "inv") == [None]
    clock.advance(minutes=1)
    restarted = {**member, "session_uuid": make_caller("x")["session_uuid"]}
    assert (await board.board_join(caller=restarted, slug="inv"))["status"] == "success"
    clock.advance(minutes=1)
    other = make_caller("helper", ref="h2")
    out = await board.board_register(caller=other)
    assert out["resolved"] == [], out
    left = await rows(db, "SELECT id FROM board_members WHERE session_uuid IS NULL")
    assert left == []


async def test_concurrent_pg_migrators_backfill_once(db):
    """R7 (PG): a second migrator waits on the lock and then skips the backfill."""
    _pg_only(db)
    schema = f"r7_{uuidlib.uuid4().hex[:10]}"
    pool = db._pool
    async with pool.acquire() as first, pool.acquire() as second:
        await first.execute(f"CREATE SCHEMA {schema}")
        try:
            for conn in (first, second):
                await conn.execute(f"SET search_path TO {schema}")
            await first.execute(
                "CREATE TABLE board_sessions (session_uuid TEXT PRIMARY KEY, session_name "
                "TEXT NOT NULL, session_ref TEXT, project_path TEXT, "
                "last_seen_at TIMESTAMPTZ NOT NULL)"
            )
            await first.execute(
                "INSERT INTO board_sessions VALUES ('u-old', 'n', NULL, NULL, now())"
            )
            tx = first.transaction()
            await tx.start()
            await first.execute(_BOARD_NAME_SEEN_MIGRATION)
            # an older writer's row with no claim, committed with the column add
            await first.execute(
                "INSERT INTO board_sessions (session_uuid, session_name, last_seen_at) "
                "VALUES ('u-late', 'n', now())"
            )
            racing = asyncio.create_task(second.execute(_BOARD_NAME_SEEN_MIGRATION))
            await _blocked_or_done(db, racing)
            await tx.commit()
            await racing
            got = {
                r["session_uuid"]: r["name_seen_at"]
                for r in await first.fetch("SELECT session_uuid, name_seen_at FROM board_sessions")
            }
            assert got["u-old"] is not None
            assert got["u-late"] is None
        finally:
            for conn in (first, second):
                await conn.execute("RESET search_path")
            await first.execute(f"DROP SCHEMA {schema} CASCADE")
