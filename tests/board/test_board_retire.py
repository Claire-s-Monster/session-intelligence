"""Issue #277: dead same-name member rows are retired, and owners can remove rows.

Every test runs on SQLite and PostgreSQL (see conftest); the race test is PG only.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from persistence.postgresql import PostgreSQLBackend
from tests.board.conftest import make_caller, rows
from tests.board.test_board_engine import _member_ids, _member_ids_or_none, open_board, post

SLUG = "mc"


async def _joined(board, owner, who, slug=SLUG):
    """Register `who`, invite it (mode=later) on a fresh board owned by `owner`, join."""
    await board.board_register(caller=who)
    addr = {"name": who["session_name"], "ref": who.get("session_ref")}
    await open_board(board, owner, slug, [{k: v for k, v in addr.items() if v}], mode="later")
    out = await board.board_join(caller=who, slug=slug)
    assert out["status"] == "success", out


async def _superseded_setup(board, db, clock):
    """Owner + old pmc[45ebf0] member; an hour later a new pmc[0a839d] claims the name."""
    owner = make_caller("owner", ref="o1")
    old = make_caller("pmc", ref="45ebf0")
    await _joined(board, owner, old)
    (mid,) = await _member_ids(db, old)
    clock.advance(hours=1)
    new = make_caller("pmc", ref="0a839d")
    assert (await board.board_register(caller=new))["rebound"] == []
    return owner, old, new, mid


async def _decide_and_fail(board, owner, mid, summary="d"):
    out = await post(board, owner, slug=SLUG, kind="decided", summary=summary)
    assert mid in [t["member_id"] for t in out["push_to"]], out
    acked = await board.board_mark_pushed(caller=owner, seq=out["seq"], failed=[mid])
    assert acked["status"] == "success" and acked["failed"] == 1, acked
    return acked


async def _push_states(db, member_id):
    found = await rows(
        db, "SELECT post_seq, state FROM board_pushes WHERE member_id = ? ORDER BY id", member_id
    )
    return [(r["post_seq"], r["state"]) for r in found]


# ------------------------------------------------------------------ (a) superseded


async def test_failed_push_to_a_superseded_silent_row_retires_it(board, db, clock):
    owner, old, _new, mid = await _superseded_setup(board, db, clock)
    acked = await _decide_and_fail(board, owner, mid)
    assert acked["retired"] == [
        {"member_id": mid, "name": "pmc", "ref": "45ebf0", "reason": "superseded"}
    ]
    assert await _member_ids_or_none(db, old) == []


async def test_no_retire_when_the_old_session_was_seen_after_the_newer_claim(board, db, clock):
    owner, old, _new, mid = await _superseded_setup(board, db, clock)
    clock.advance(minutes=1)
    await board.board_digest(session_uuid=old["session_uuid"])
    clock.advance(minutes=1)
    acked = await _decide_and_fail(board, owner, mid)
    assert acked["retired"] == []
    assert await _member_ids(db, old) == [mid]


async def test_no_retire_when_the_old_session_was_seen_after_the_failure(board, db, clock):
    """A heartbeat stamped after the failure (a delayed ack) is a sign of life."""
    owner, old, _new, mid = await _superseded_setup(board, db, clock)
    out = await post(board, owner, slug=SLUG, kind="decided", summary="d")
    failed_at = clock.t
    clock.advance(minutes=1)
    await board.board_digest(session_uuid=old["session_uuid"])
    clock.t = failed_at
    acked = await board.board_mark_pushed(caller=owner, seq=out["seq"], failed=[mid])
    assert (acked["failed"], acked["retired"]) == (1, []), acked
    assert await _member_ids(db, old) == [mid]


async def test_no_retire_without_a_newer_same_name_claim(board, db, clock):
    owner = make_caller("owner", ref="o1")
    old = make_caller("pmc", ref="45ebf0")
    await _joined(board, owner, old)
    (mid,) = await _member_ids(db, old)
    clock.advance(hours=1)
    other = make_caller("someone-else")
    await board.board_register(caller=other)
    acked = await _decide_and_fail(board, owner, mid)
    assert acked["retired"] == []
    assert await _member_ids(db, old) == [mid]


async def test_owner_row_is_never_retired(board, db, clock):
    owner = make_caller("pmc", ref="45ebf0")
    peer = make_caller("peer", ref="p1")
    await _joined(board, owner, peer)
    (owner_row,) = await _member_ids(db, owner)
    clock.advance(hours=1)
    await board.board_register(caller=make_caller("pmc", ref="0a839d"))
    for i in range(3):
        clock.advance(minutes=16)
        out = await post(board, peer, slug=SLUG, kind="update", summary=f"u{i}")
        assert owner_row in [t["member_id"] for t in out["push_to"]], out
        acked = await board.board_mark_pushed(caller=peer, seq=out["seq"], failed=[owner_row])
        assert (acked["failed"], acked["retired"]) == (1, []), acked
    assert await _member_ids(db, owner) == [owner_row]


# ------------------------------------------------------------------ (b) repeated failure


async def _lone_member(board, db, clock):
    owner = make_caller("owner", ref="o1")
    worker = make_caller("worker", ref="w1")
    await _joined(board, owner, worker)
    (mid,) = await _member_ids(db, worker)
    clock.advance(minutes=1)
    return owner, worker, mid


async def test_three_consecutive_failures_retire_the_row(board, db, clock):
    owner, worker, mid = await _lone_member(board, db, clock)
    for i in range(2):
        acked = await _decide_and_fail(board, owner, mid, f"d{i}")
        assert acked["retired"] == [], acked
        clock.advance(minutes=1)
    acked = await _decide_and_fail(board, owner, mid, "d2")
    assert acked["retired"] == [
        {"member_id": mid, "name": "worker", "ref": "w1", "reason": "repeated_failure"}
    ]
    assert await _member_ids_or_none(db, worker) == []


async def test_two_failures_do_not_retire(board, db, clock):
    owner, worker, mid = await _lone_member(board, db, clock)
    for i in range(2):
        assert (await _decide_and_fail(board, owner, mid, f"d{i}"))["retired"] == []
        clock.advance(minutes=1)
    assert await _member_ids(db, worker) == [mid]


async def test_a_success_in_between_resets_the_count(board, db, clock):
    owner, worker, mid = await _lone_member(board, db, clock)
    await _decide_and_fail(board, owner, mid, "f1")
    clock.advance(minutes=1)
    await _decide_and_fail(board, owner, mid, "f2")
    clock.advance(minutes=1)
    ok = await post(board, owner, slug=SLUG, kind="decided", summary="ok")
    assert (await board.board_mark_pushed(caller=owner, seq=ok["seq"], sent=[mid]))["sent"] == 1
    clock.advance(minutes=1)
    assert (await _decide_and_fail(board, owner, mid, "f3"))["retired"] == []
    clock.advance(minutes=1)
    assert (await _decide_and_fail(board, owner, mid, "f4"))["retired"] == []
    clock.advance(minutes=1)
    acked = await _decide_and_fail(board, owner, mid, "f5")
    assert [r["reason"] for r in acked["retired"]] == ["repeated_failure"]


async def test_a_sighting_after_the_first_of_three_failures_keeps_the_row(board, db, clock):
    owner, worker, mid = await _lone_member(board, db, clock)
    await _decide_and_fail(board, owner, mid, "f1")
    clock.advance(minutes=1)
    await board.board_digest(session_uuid=worker["session_uuid"])
    clock.advance(minutes=1)
    await _decide_and_fail(board, owner, mid, "f2")
    clock.advance(minutes=1)
    assert (await _decide_and_fail(board, owner, mid, "f3"))["retired"] == []
    assert await _member_ids(db, worker) == [mid]


# ------------------------------------------------------------------ (c) + (d)


async def test_retired_row_gets_no_pushes_and_its_pending_pushes_are_cancelled(board, db, clock):
    owner, old, new, mid = await _superseded_setup(board, db, clock)
    first = await post(board, owner, slug=SLUG, kind="update", summary="first")
    assert [t["member_id"] for t in first["push_to"]] == [mid], first
    queued = await post(board, owner, slug=SLUG, kind="update", summary="queued")
    assert queued["coalesced_count"] == 1, queued
    acked = await board.board_mark_pushed(caller=owner, seq=first["seq"], failed=[mid])
    assert [r["member_id"] for r in acked["retired"]] == [mid], acked
    # as on board_leave: the failed push stays settled, the queued one is cancelled
    assert await _push_states(db, mid) == [
        (first["seq"], "failed"),
        (queued["seq"], "cancelled"),
    ]
    later = await post(board, owner, slug=SLUG, kind="decided", summary="later")
    assert mid not in [t["member_id"] for t in later["push_to"]], later
    clock.advance(minutes=31)
    owed = (await board.board_owed(caller=owner))["owed"]
    assert mid not in [o["member_id"] for o in owed], owed
    status = await board.board_status()
    (entry,) = status["boards"]
    assert mid not in [m["member_id"] for m in entry["members"]]


async def test_a_retired_session_can_rejoin(board, db, clock):
    owner, old, _new, mid = await _superseded_setup(board, db, clock)
    await _decide_and_fail(board, owner, mid)
    clock.advance(minutes=1)
    joined = await board.board_join(caller=old, slug=SLUG)
    assert joined["status"] == "success", joined
    (again,) = await _member_ids(db, old)
    assert again != mid
    out = await post(board, owner, slug=SLUG, kind="decided", summary="back")
    assert again in [t["member_id"] for t in out["push_to"]], out


# ------------------------------------------------------------------ (e) board_remove_member


async def _two_pmc_rows(board, db, clock):
    owner, old, new, mid = await _superseded_setup(board, db, clock)
    assert (await board.board_join(caller=new, slug=SLUG))["status"] == "success"
    (new_mid,) = await _member_ids(db, new)
    return owner, old, new, mid, new_mid


async def test_owner_removes_a_member_by_name_and_ref(board, db, clock):
    owner, old, new, mid, new_mid = await _two_pmc_rows(board, db, clock)
    queued_for = await post(board, owner, slug=SLUG, kind="update", summary="u")
    assert mid in [t["member_id"] for t in queued_for["push_to"]]
    out = await board.board_remove_member(
        caller=owner, slug=SLUG, member={"name": "pmc", "ref": "45ebf0"}
    )
    assert out == {
        "status": "success",
        "removed": {"member_id": mid, "name": "pmc", "ref": "45ebf0"},
    }
    assert await _member_ids_or_none(db, old) == []
    assert await _member_ids(db, new) == [new_mid]
    assert await _push_states(db, mid) == [(queued_for["seq"], "cancelled")]


async def test_owner_removes_a_member_by_member_id(board, db, clock):
    owner, old, _new, mid, _ = await _two_pmc_rows(board, db, clock)
    out = await board.board_remove_member(caller=owner, slug=SLUG, member_id=mid)
    assert out["status"] == "success" and out["removed"]["member_id"] == mid, out
    assert await _member_ids_or_none(db, old) == []


async def test_non_owner_cannot_remove_members(board, db, clock):
    owner, old, new, mid, _ = await _two_pmc_rows(board, db, clock)
    out = await board.board_remove_member(caller=new, slug=SLUG, member_id=mid)
    assert out["status"] == "error" and out["code"] == "not_owner", out
    assert await _member_ids(db, old) == [mid]


async def test_the_owner_row_cannot_be_removed(board, db, clock):
    owner, *_ = await _two_pmc_rows(board, db, clock)
    (owner_row,) = await _member_ids(db, owner)
    for kw in ({"member_id": owner_row}, {"member": {"name": "owner"}}):
        out = await board.board_remove_member(caller=owner, slug=SLUG, **kw)
        assert out["status"] == "error" and out["code"] == "cannot_remove_owner", out
    assert await _member_ids(db, owner) == [owner_row]


async def test_a_name_matching_several_rows_is_ambiguous(board, db, clock):
    owner, old, new, mid, new_mid = await _two_pmc_rows(board, db, clock)
    out = await board.board_remove_member(caller=owner, slug=SLUG, member={"name": "pmc"})
    assert out["status"] == "error" and out["code"] == "ambiguous_address", out
    assert out["matches"] == [
        {"member_id": mid, "ref": "45ebf0"},
        {"member_id": new_mid, "ref": "0a839d"},
    ]
    assert await _member_ids(db, old, new) == [mid, new_mid]


async def test_removing_an_unknown_member_is_not_member(board, db, clock):
    owner, *_ = await _two_pmc_rows(board, db, clock)
    for kw in ({"member_id": 999999}, {"member": {"name": "nobody"}}):
        out = await board.board_remove_member(caller=owner, slug=SLUG, **kw)
        assert out["status"] == "error" and out["code"] == "not_member", out
    out = await board.board_remove_member(caller=owner, slug=SLUG)
    assert out["code"] == "invalid_params", out


# ------------------------------------------------------------------ (f) board_status


async def test_board_status_reports_member_id_ref_and_live(board, db, clock):
    owner = make_caller("owner", ref="o1")
    worker = make_caller("worker", ref="w1")
    await _joined(board, owner, worker)
    await board.board_invite(
        caller=owner, slug=SLUG, invitees=[{"name": "ghost", "ref": "g1"}], mode="later"
    )
    (owner_row, worker_row) = await _member_ids(db, owner, worker)
    (ghost,) = await rows(db, "SELECT id FROM board_members WHERE session_uuid IS NULL")

    def view(status):
        (entry,) = status["boards"]
        return {
            m["member_id"]: (m["name"], m["ref"], m["role"], m["live"]) for m in entry["members"]
        }

    assert view(await board.board_status()) == {
        owner_row: ("owner", "o1", "owner", True),
        worker_row: ("worker", "w1", "member", True),
        ghost["id"]: ("ghost", "g1", "invited", False),
    }
    clock.advance(days=4)
    await board.board_list(caller=owner)  # only the owner re-claims its name
    assert view(await board.board_status()) == {
        owner_row: ("owner", "o1", "owner", True),
        worker_row: ("worker", "w1", "member", False),
        ghost["id"]: ("ghost", "g1", "invited", False),
    }


# ------------------------------------------------------------------ (g) PG race


async def test_retire_racing_a_heartbeat_leaves_the_row(board, db, clock):
    """(PG) a sighting holding the session row while the ack runs keeps the row.

    The retire takes the session row with SKIP LOCKED: it never waits (which
    could deadlock against that session's own post path) and abstains instead.
    """
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("PostgreSQL concurrency only")
    owner, old, _new, mid = await _superseded_setup(board, db, clock)
    out = await post(board, owner, slug=SLUG, kind="decided", summary="d")
    async with db.board_tx() as heartbeat:  # board_digest's UPDATE, held open
        await heartbeat.execute(
            "UPDATE board_sessions SET last_seen_at = ? WHERE session_uuid = ?",
            clock.t + timedelta(seconds=1),
            old["session_uuid"],
        )
        acking = asyncio.create_task(
            board.board_mark_pushed(caller=owner, seq=out["seq"], failed=[mid])
        )
        acked = await asyncio.wait_for(acking, timeout=5.0)
    assert (acked["failed"], acked["retired"]) == (1, []), acked
    assert await _member_ids(db, old) == [mid]


async def test_retire_racing_a_claimant_rename_leaves_the_row(board, db, clock):
    """(PG) the newer claimant's session row is locked: a rename in flight keeps the row."""
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("PostgreSQL concurrency only")
    owner, old, new, mid = await _superseded_setup(board, db, clock)
    out = await post(board, owner, slug=SLUG, kind="decided", summary="d")
    async with db.board_tx() as renaming:  # the claimant's name change, held open
        await renaming.execute(
            "UPDATE board_sessions SET session_name = ? WHERE session_uuid = ?",
            "someone-else",
            new["session_uuid"],
        )
        acking = asyncio.create_task(
            board.board_mark_pushed(caller=owner, seq=out["seq"], failed=[mid])
        )
        acked = await asyncio.wait_for(acking, timeout=5.0)
    assert (acked["failed"], acked["retired"]) == (1, []), acked
    assert await _member_ids(db, old) == [mid]


# ------------------------------------------------------------------ (h) no uuid leak


async def test_push_to_and_owed_never_expose_a_recipient_session_uuid(board, db, clock):
    owner, old, _new, _mid = await _superseded_setup(board, db, clock)
    out = await post(board, old, slug=SLUG, kind="update", summary="u")
    assert out["push_to"], out
    clock.advance(minutes=20)
    owed = (await board.board_owed(caller=old))["owed"]
    for payload in (out["push_to"], owed):
        text = repr(payload)
        assert owner["session_uuid"] not in text and "session_uuid" not in text, payload
