"""Board identity regressions: ref resolution, stale live names, /clear rebinding."""

from __future__ import annotations

from datetime import UTC, datetime

from models.board_models import BoardAddress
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
    for i in range(3):
        await post(board, owner, slug="hb", kind="update", summary=f"u{i}")
    assert (await board.board_read(caller=old, slug="hb"))["status"] == "success"
    (cursor,) = await rows(
        db, "SELECT last_read_seq FROM board_members WHERE session_uuid = ?", old["session_uuid"]
    )
    assert cursor["last_read_seq"] > 0

    # a second uuid with the same name+ref joins at the same instant as old's last
    # claim (a tie, so nothing is rebound and it gets a fresh member row)...
    new = {**old, "session_uuid": make_caller("x")["session_uuid"]}
    assert (await board.board_join(caller=new, slug="hb"))["status"] == "success"
    assert len(await _member_ids_or_none(db, old)) == 1
    # ...then registers later, so old's row is superseded and merges into new's
    clock.advance(minutes=1)
    out = await board.board_register(caller=new)
    assert out["rebound"] == []
    assert out["merged"] == ["hb"]
    assert await _member_ids_or_none(db, old) == []
    (kept,) = await rows(
        db, "SELECT last_read_seq FROM board_members WHERE session_uuid = ?", new["session_uuid"]
    )
    assert kept["last_read_seq"] == cursor["last_read_seq"]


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
