"""Caller identity (#280): per-session secrets and proof-based rebind."""

from __future__ import annotations

import asyncio
import hashlib
import json

from tests.board.conftest import make_caller, rows
from tests.board.test_board_engine import open_board, post


async def reg(board, name, ref=None):
    """Register a fresh session; returns its caller dict carrying the issued secret."""
    caller = make_caller(name, ref=ref)
    out = await board.board_register(caller=caller)
    assert out["status"] == "success", out
    return {**caller, "secret": out["secret"]}


async def members_of(db, uuid):
    found = await rows(db, "SELECT id, role FROM board_members WHERE session_uuid = ?", uuid)
    return sorted((r["id"], r["role"]) for r in found)


async def owner_of(db, slug):
    found = await rows(db, "SELECT owner_uuid FROM board_boards WHERE slug = ?", slug)
    return found[0]["owner_uuid"]


# ------------------------------------------------------------------ minting


async def test_register_mints_once_and_stores_only_a_hash(raw_board, db):
    caller = make_caller("minter")
    first = await raw_board.board_register(caller=caller)
    assert first["status"] == "success"
    secret = first["secret"]
    stored = await rows(
        db, "SELECT secret_hash FROM board_sessions WHERE session_uuid = ?", caller["session_uuid"]
    )
    assert stored == [{"secret_hash": hashlib.sha256(secret.encode()).hexdigest()}]

    again = await raw_board.board_register(caller={**caller, "secret": secret})
    assert again["status"] == "success"
    assert "secret" not in again  # returned only on the minting call
    unchanged = await rows(
        db, "SELECT secret_hash FROM board_sessions WHERE session_uuid = ?", caller["session_uuid"]
    )
    assert unchanged == stored


async def test_register_without_or_with_a_wrong_secret_is_rejected_and_not_reminted(raw_board, db):
    caller = await reg(raw_board, "minter")
    bare = {k: v for k, v in caller.items() if k != "secret"}
    for attempt in (bare, {**bare, "secret": "wrong"}):
        out = await raw_board.board_register(caller=attempt)
        assert out["status"] == "error"
        assert out["code"] == "invalid_secret"
        assert "secret" not in out
    assert len(await rows(db, "SELECT 1 AS x FROM board_sessions")) == 1


async def test_concurrent_registers_mint_exactly_one_secret(raw_board, db):
    caller = make_caller("racer")
    results = await asyncio.gather(*(raw_board.board_register(caller=caller) for _ in range(5)))
    # Exactly one call mints. Each other call either registered before the mint
    # (success, no secret) or was refused with invalid_secret after it; nothing
    # else (no other error code) may be hiding behind the filter.
    for r in results:
        assert r["status"] == "success" or r.get("code") == "invalid_secret", r
    assert [r["status"] for r in results if "secret" in r] == ["success"]
    minted = [r["secret"] for r in results if "secret" in r]
    assert len(minted) == 1
    stored = await rows(
        db, "SELECT secret_hash FROM board_sessions WHERE session_uuid = ?", caller["session_uuid"]
    )
    assert stored == [{"secret_hash": hashlib.sha256(minted[0].encode()).hexdigest()}]


# ------------------------------------------------------------------ verification


async def test_wrong_secret_is_rejected_on_owner_only_ops_and_digest(raw_board, db):
    owner = await reg(raw_board, "owner")
    await open_board(raw_board, owner)
    forged = {**owner, "secret": "not-the-secret"}
    for call in (
        raw_board.board_close(caller=forged, slug="hb-api", summary="x"),
        raw_board.board_post(caller=forged, slug="hb-api", kind="decided", summary="s"),
        raw_board.board_digest(session_uuid=owner["session_uuid"], secret="not-the-secret"),
        raw_board.board_digest(session_uuid=owner["session_uuid"]),
    ):
        out = await call
        assert out["status"] == "error"
        assert out["code"] == "invalid_secret"
    status = await rows(db, "SELECT status FROM board_boards WHERE slug = 'hb-api'")
    assert status == [{"status": "open"}]

    ok = await raw_board.board_digest(session_uuid=owner["session_uuid"], secret=owner["secret"])
    assert ok["status"] == "success"
    closed = await raw_board.board_close(caller=owner, slug="hb-api", summary="done")
    assert closed["status"] == "success"


async def test_rows_without_a_hash_are_accepted_unless_the_flag_is_on(raw_board, monkeypatch):
    legacy = make_caller("legacy")
    monkeypatch.delenv("BOARD_REQUIRE_SECRET", raising=False)
    await open_board(raw_board, legacy)  # no row yet, no hash: accepted as before
    assert (await raw_board.board_digest(session_uuid=legacy["session_uuid"]))["status"] == (
        "success"
    )

    monkeypatch.setenv("BOARD_REQUIRE_SECRET", "1")
    out = await post(raw_board, legacy, kind="update")
    assert (out["status"], out["code"]) == ("error", "secret_required")
    digest = await raw_board.board_digest(session_uuid=legacy["session_uuid"])
    assert digest["code"] == "secret_required"

    # register still mints under the flag, and the minted secret then works
    minted = await raw_board.board_register(caller=legacy)
    assert minted["status"] == "success"
    authed = {**legacy, "secret": minted["secret"]}
    assert (await post(raw_board, authed, kind="update"))["status"] == "success"


# ------------------------------------------------------------------ proof rebind


async def test_proof_rebind_moves_ownership_and_membership_despite_a_different_ref(
    raw_board, db, clock
):
    old_owner = await reg(raw_board, "lead", ref="aaaaaa")
    old_member = await reg(raw_board, "worker", ref="bbbbbb")
    await open_board(raw_board, old_owner, invitees=[{"name": "worker"}], mode="later")
    assert (await raw_board.board_join(caller=old_member, slug="hb-api"))["status"] == "success"
    (member_row,) = await members_of(db, old_member["session_uuid"])
    clock.advance(minutes=1)

    new_owner = make_caller("lead", ref="cccccc")  # /clear: new uuid, different ref
    out = await raw_board.board_register(
        caller={
            **new_owner,
            "previous_session_uuid": old_owner["session_uuid"],
            "previous_secret": old_owner["secret"],
        }
    )
    assert out["status"] == "success"
    assert out["proof_rebound"] == ["hb-api"]
    assert "warnings" not in out
    new_owner["secret"] = out["secret"]

    assert await owner_of(db, "hb-api") == new_owner["session_uuid"]
    assert await members_of(db, old_owner["session_uuid"]) == []
    assert [role for _, role in await members_of(db, new_owner["session_uuid"])] == ["owner"]

    # the old uuid is no push target for the new session's posts
    posted = await post(raw_board, new_owner, kind="update")
    assert [t["member_id"] for t in posted["push_to"]] == [member_row[0]]

    clock.advance(minutes=1)
    new_member = make_caller("worker", ref="dddddd")
    registered = await raw_board.board_register(caller=new_member)
    joined = await raw_board.board_join(
        caller={
            **new_member,
            "secret": registered["secret"],
            "previous_session_uuid": old_member["session_uuid"],
            "previous_secret": old_member["secret"],
        },
        slug="hb-api",
    )
    assert joined["status"] == "success"
    assert "warnings" not in joined
    assert await members_of(db, new_member["session_uuid"]) == [member_row]
    assert await members_of(db, old_member["session_uuid"]) == []


async def test_proof_rebind_revokes_the_old_secret_and_moves_conflicting_posts(
    raw_board, db, clock
):
    old = await reg(raw_board, "lead", ref="aaaaaa")
    await open_board(raw_board, old)
    first = await post(raw_board, old, kind="update", idempotency_key="k1")
    assert first["status"] == "success"
    clock.advance(minutes=1)

    new = make_caller("lead", ref="cccccc")
    out = await raw_board.board_register(
        caller={
            **new,
            "previous_session_uuid": old["session_uuid"],
            "previous_secret": old["secret"],
        }
    )
    assert out["proof_rebound"] == ["hb-api"]
    new["secret"] = out["secret"]
    # the new session already used the same key on that board: no constraint error
    again = await post(raw_board, new, kind="update", idempotency_key="k1")
    assert again["status"] == "success"
    left = await rows(
        db, "SELECT 1 AS x FROM board_posts WHERE author_uuid = ?", old["session_uuid"]
    )
    assert left == []

    # the replaced session cannot authenticate any more
    refused = await post(raw_board, old, kind="update")
    assert refused["status"] == "error"
    assert refused["code"] == "invalid_secret"


async def test_bad_proof_warns_and_leaves_the_high2_behaviour(raw_board, db, clock):
    owner = make_caller("owner")
    first = await reg(raw_board, "twin", ref="aaaaaa")
    await open_board(raw_board, owner)
    assert (await raw_board.board_join(caller=first, slug="hb-api"))["status"] == "success"
    clock.advance(minutes=1)

    second = make_caller("twin", ref="bbbbbb")
    registered = await raw_board.board_register(
        caller={
            **second,
            "previous_session_uuid": first["session_uuid"],
            "previous_secret": "wrong",
        }
    )
    assert registered["status"] == "success"
    assert registered["warnings"] == ["previous_secret_invalid"]
    assert "proof_rebound" not in registered
    joined = await raw_board.board_join(
        caller={
            **second,
            "secret": registered["secret"],
            "previous_session_uuid": first["session_uuid"],
        },
        slug="hb-api",
    )
    assert joined["status"] == "success"
    assert joined["warnings"] == ["previous_secret_invalid"]
    # both same-name, different-ref sessions are still members
    assert len(await members_of(db, first["session_uuid"])) == 1
    assert len(await members_of(db, second["session_uuid"])) == 1


# ------------------------------------------------------------------ admin reset


async def test_admin_reset_clears_the_hash_and_register_mints_again(raw_board, db):
    caller = await reg(raw_board, "forgetful")
    assert await raw_board.admin_reset_secret(caller["session_uuid"]) == {"reset": True}
    stored = await rows(
        db, "SELECT secret_hash FROM board_sessions WHERE session_uuid = ?", caller["session_uuid"]
    )
    assert stored == [{"secret_hash": None}]
    bare = {k: v for k, v in caller.items() if k != "secret"}
    fresh = await raw_board.board_register(caller=bare)
    assert fresh["status"] == "success"
    assert fresh["secret"] != caller["secret"]
    stale = await raw_board.board_register(caller=caller)
    assert stale["code"] == "invalid_secret"


async def test_admin_reset_of_an_unknown_uuid_reports_false(raw_board):
    assert await raw_board.admin_reset_secret("no-such-uuid") == {"reset": False}


def test_admin_reset_is_not_a_board_tool(raw_board):
    from board_tools import build_board_registry

    registry = build_board_registry(raw_board, lambda fn: fn)
    assert not any("reset" in name or "admin" in name for name in registry)


# ------------------------------------------------------------------ no leaks


async def test_the_secret_never_appears_in_board_outputs(raw_board):
    owner = await reg(raw_board, "owner")
    member = await reg(raw_board, "member")
    await open_board(raw_board, owner, invitees=[{"name": "member"}], mode="later")
    outputs = [
        await raw_board.board_join(caller=member, slug="hb-api"),
        await post(raw_board, owner, kind="update", summary="hello"),
        await raw_board.board_read(caller=member, slug="hb-api"),
        await raw_board.board_list(caller=member),
        await raw_board.board_owed(caller=owner),
        await raw_board.board_status(),
        await raw_board.board_digest(session_uuid=member["session_uuid"], secret=member["secret"]),
    ]
    blob = json.dumps(outputs, default=str)
    for who in (owner, member):
        assert who["secret"] not in blob
        assert hashlib.sha256(who["secret"].encode()).hexdigest() not in blob
