"""Board identity regressions: ref resolution, stale live names, /clear rebinding."""

from __future__ import annotations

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


async def test_owner_register_after_clear_keeps_the_board(board, db, clock):
    owner = make_caller("config", ref="c0nf19")
    peer = make_caller("peer", ref="p1")
    await board.board_register(caller=peer)
    await open_board(board, owner, "cfg", [{"name": "peer"}], mode="later")
    assert (await board.board_join(caller=peer, slug="cfg"))["status"] == "success"
    (old_id,) = await _member_ids(db, owner)
    clock.advance(minutes=1)

    cleared = {**owner, "session_uuid": make_caller("x")["session_uuid"]}
    out = await board.board_register(caller=cleared)
    assert out["rebound"] == ["cfg"]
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
