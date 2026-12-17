"""Round-table board engine tests (SQLite and PostgreSQL via the `db` fixture)."""

from __future__ import annotations

import asyncio

import pytest

from core.board_engine import BoardEngine
from tests.board.conftest import Clock, make_caller, rows


async def open_board(board, owner, slug="hb-api", invitees=(), mode="now", contract="contract"):
    out = await board.board_open(
        caller=owner,
        slug=slug,
        title="Title",
        contract=contract,
        invitees=list(invitees),
        mode=mode,
    )
    assert out["status"] == "success", out
    return out


async def team(board, n=2, slug="hb-api"):
    """Owner plus n joined members; invites use mode=later so no push slot is spent."""
    owner = make_caller("owner")
    members = [make_caller(f"member{i}") for i in range(n)]
    for m in members:
        assert (await board.board_register(caller=m))["status"] == "success"
    await open_board(
        board, owner, slug, [{"name": m["session_name"]} for m in members], mode="later"
    )
    for m in members:
        joined = await board.board_join(caller=m, slug=slug)
        assert joined["status"] == "success", joined
    return owner, members


async def post(board, who, slug="hb-api", kind="blocked", summary="s", **kw):
    return await board.board_post(caller=who, slug=slug, kind=kind, summary=summary, **kw)


async def push_states(db, seq):
    out = await rows(db, "SELECT member_id, state FROM board_pushes WHERE post_seq = ?", seq)
    return sorted(r["state"] for r in out)


# ------------------------------------------------------------------ schema


def test_ddl_lives_in_schema_and_migrations_without_comments():
    from persistence import board_store
    from persistence.postgresql import _MIGRATIONS, PostgreSQLBackend
    from persistence.sqlite import SQLiteBackend

    for stmt in board_store.PG_BOARD_DDL:
        assert stmt in _MIGRATIONS
        assert "--" not in stmt
        assert ";" not in stmt
    for table in board_store.BOARD_TABLES:
        assert f"CREATE TABLE IF NOT EXISTS {table} " in PostgreSQLBackend.SCHEMA
        assert f"CREATE TABLE IF NOT EXISTS {table} " in SQLiteBackend.SCHEMA
    assert "BIGSERIAL PRIMARY KEY" in PostgreSQLBackend.SCHEMA
    assert "INTEGER PRIMARY KEY AUTOINCREMENT" in SQLiteBackend.SCHEMA


async def test_tables_exist(db):
    for table in ("board_sessions", "board_boards", "board_members", "board_posts", "board_pushes"):
        assert await rows(db, f"SELECT COUNT(*) AS n FROM {table}")  # noqa: S608


# ------------------------------------------------------------------ open / identity


async def test_open_creates_owner_and_invite_post(board, db):
    owner = make_caller("owner")
    b = make_caller("peer")
    await board.board_register(caller=b)
    out = await open_board(board, owner, invitees=[{"name": "peer"}], mode="now")
    assert out["seq"] is not None
    assert len(out["push_to"]) == 1
    target = out["push_to"][0]
    assert target["address"]["name"] == "peer"
    assert target["line"] == "Round-table invite: hb-api, contract. Join with /board join hb-api"
    members = await rows(db, "SELECT role, session_uuid FROM board_members ORDER BY id")
    assert [m["role"] for m in members] == ["owner", "invited"]
    assert members[0]["session_uuid"] == owner["session_uuid"]
    assert members[1]["session_uuid"] == b["session_uuid"]
    posts = await rows(db, "SELECT kind FROM board_posts")
    assert [p["kind"] for p in posts] == ["invite"]


async def test_slug_taken_and_contract_length(board, db):
    owner = make_caller("owner")
    await open_board(board, owner)
    again = await board.board_open(
        caller=owner, slug="hb-api", title="t", contract="c", invitees=[], mode="now"
    )
    assert again["status"] == "error"
    assert again["code"] == "slug_taken"

    too_long = await board.board_open(
        caller=owner, slug="x", title="t", contract="c" * 101, invitees=[], mode="now"
    )
    assert too_long["code"] == "over_length"
    assert not await rows(db, "SELECT 1 AS x FROM board_boards WHERE slug = ?", "x")
    exactly = await board.board_open(
        caller=owner, slug="y", title="t", contract="c" * 100, invitees=[], mode="now"
    )
    assert exactly["status"] == "success"


async def test_later_invitees_get_no_push_rows(board, db):
    owner = make_caller("owner")
    peer = make_caller("peer")
    await board.board_register(caller=peer)
    out = await open_board(board, owner, invitees=[{"name": "peer"}], mode="later")
    assert out["push_to"] == []
    assert await rows(db, "SELECT 1 AS x FROM board_pushes") == []


async def test_invite_resolution_unique_ambiguous_and_register_later(board, db):
    owner = make_caller("owner")
    twin_a = make_caller("twin", ref="aaaaaa")
    twin_b = make_caller("twin", ref="bbbbbb")
    await board.board_register(caller=twin_a)
    await board.board_register(caller=twin_b)

    ambiguous = await board.board_open(
        caller=owner,
        slug="s1",
        title="t",
        contract="c",
        invitees=[{"name": "twin"}],
        mode="now",
    )
    assert ambiguous["code"] == "ambiguous_address"
    # the ref disambiguates, and the unique match resolves to the uuid
    await open_board(board, owner, "s2", [{"name": "twin", "ref": "bbbbbb"}], mode="later")
    member = (await rows(db, "SELECT session_uuid FROM board_members WHERE role = 'invited'"))[0]
    assert member["session_uuid"] == twin_b["session_uuid"]

    # unknown name: row stays unresolved until that session registers
    await open_board(board, owner, "s3", [{"name": "latecomer"}], mode="later")
    pending = await rows(
        db, "SELECT session_uuid, invite_name FROM board_members WHERE invite_name = 'latecomer'"
    )
    assert pending[0]["session_uuid"] is None
    late = make_caller("latecomer")
    registered = await board.board_register(caller=late)
    assert registered["resolved"] == ["s3"]
    after = await rows(db, "SELECT session_uuid FROM board_members WHERE invite_name = 'latecomer'")
    assert after[0]["session_uuid"] == late["session_uuid"]


async def test_join_matches_unresolved_invite_by_name(board, db):
    owner = make_caller("owner")
    await open_board(board, owner, invitees=[{"name": "ghost"}], mode="later")
    ghost = make_caller("ghost")
    joined = await board.board_join(caller=ghost, slug="hb-api")
    assert joined["status"] == "success"
    members = await rows(db, "SELECT role, session_uuid FROM board_members WHERE role = 'member'")
    assert [m["session_uuid"] for m in members] == [ghost["session_uuid"]]
    assert len(await rows(db, "SELECT id FROM board_members")) == 2


async def test_join_unknown_and_closed_board(board):
    c = make_caller("x")
    assert (await board.board_join(caller=c, slug="nope"))["code"] == "unknown_board"
    owner = make_caller("owner")
    await open_board(board, owner)
    await board.board_close(caller=owner, slug="hb-api", summary="done")
    assert (await board.board_join(caller=c, slug="hb-api"))["code"] == "board_closed"


async def test_registry_row_is_refreshed_and_session_name_untouched(board, db):
    c = make_caller("old-name")
    await board.board_register(caller=c)
    renamed = {**c, "session_name": "new-name"}
    await board.board_register(caller=renamed)
    stored = await rows(db, "SELECT session_name FROM board_sessions")
    assert [r["session_name"] for r in stored] == ["new-name"]


# ------------------------------------------------------------------ post rules


async def test_post_permissions_and_validation(board, db):
    owner, (m0, _m1) = await team(board)
    outsider = make_caller("outsider")
    assert (await post(board, outsider))["code"] == "not_member"
    assert (await post(board, m0, kind="decided"))["code"] == "not_owner"
    assert (await post(board, owner, kind="decided"))["status"] == "success"
    assert (await post(board, owner, kind="close"))["code"] == "invalid_kind"
    assert (await post(board, owner, slug="nope"))["code"] == "unknown_board"
    bad_refs = await post(board, owner, refs=[{"type": "bogus", "value": "x"}])
    assert bad_refs["code"] == "invalid_refs"


async def test_invited_row_cannot_post(board):
    owner = make_caller("owner")
    peer = make_caller("peer")
    await board.board_register(caller=peer)
    await open_board(board, owner, invitees=[{"name": "peer"}], mode="later")
    assert (await post(board, peer))["code"] == "not_member"
    assert (await board.board_read(caller=peer, slug="hb-api"))["code"] == "not_member"


async def test_summary_over_100_rejected_not_truncated(board, db):
    owner, _ = await team(board, 1)
    before = len(await rows(db, "SELECT seq FROM board_posts"))
    rejected = await post(board, owner, kind="update", summary="s" * 101)
    assert rejected["status"] == "error"
    assert rejected["code"] == "over_length"
    assert len(await rows(db, "SELECT seq FROM board_posts")) == before
    ok = await post(board, owner, kind="update", summary="s" * 100)
    assert ok["status"] == "success"
    stored = await rows(db, "SELECT summary FROM board_posts WHERE seq = ?", ok["seq"])
    assert len(stored[0]["summary"]) == 100


async def test_seq_is_global_across_boards(board):
    owner, _ = await team(board, 1, slug="board-a")
    await open_board(board, owner, slug="board-b")
    seqs = [
        (await post(board, owner, slug="board-a", kind="update"))["seq"],
        (await post(board, owner, slug="board-b", kind="update"))["seq"],
        (await post(board, owner, slug="board-a", kind="update"))["seq"],
    ]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == 3


# ------------------------------------------------------------------ throttle


async def test_every_kind_pushes_to_all_but_the_author(board, db):
    owner, (m0, m1) = await team(board)
    out = await post(board, m0, kind="update")
    assert sorted(t["address"]["name"] for t in out["push_to"]) == ["member1", "owner"]
    assert out["coalesced_count"] == 0
    assert await push_states(db, out["seq"]) == ["owed", "owed"]
    assert all(t["addressed"] is None for t in out["push_to"])


async def test_needs_user_posts_push_too(board):
    owner, (m0, m1) = await team(board)
    out = await post(board, m0, kind="update", needs_user=True)
    assert len(out["push_to"]) == 2


async def test_decided_inside_the_window_still_pushes_immediately(board, db, clock):
    owner, (m0, m1) = await team(board)
    await post(board, m0, kind="update", summary="first")
    clock.advance(minutes=1)
    out = await post(board, owner, kind="decided", summary="done")
    assert sorted(t["address"]["name"] for t in out["push_to"]) == ["member0", "member1"]
    assert await push_states(db, out["seq"]) == ["owed", "owed"]


async def test_normal_post_inside_window_is_queued_then_bundled_into_next_push(board, db, clock):
    owner, (m0, m1) = await team(board)
    await post(board, m0, kind="update", summary="first")
    clock.advance(minutes=1)
    second = await post(board, m0, kind="blocked", summary="second")
    clock.advance(minutes=1)
    third = await post(board, m0, kind="update", summary="third")
    for queued in (second, third):
        assert queued["push_to"] == []
        assert queued["coalesced_count"] == 2
        assert await push_states(db, queued["seq"]) == ["queued", "queued"]

    clock.advance(minutes=16)
    fourth = await post(board, m0, kind="update", summary="fourth")
    assert len(fourth["push_to"]) == 2
    suffix = f" (+2 queued: seq {second['seq']}, {third['seq']}; /board read hb-api)"
    assert all(t["line"].endswith(suffix) for t in fourth["push_to"])
    assert await push_states(db, second["seq"]) == ["bundled", "bundled"]
    own = await rows(db, "SELECT id FROM board_pushes WHERE post_seq = ?", fourth["seq"])
    carriers = {r["id"] for r in own}
    bundled = await rows(db, "SELECT bundled_into FROM board_pushes WHERE state = 'bundled'")
    assert len(bundled) == 4
    assert {r["bundled_into"] for r in bundled} == carriers


def _coalesced_names(out):
    return sorted((c["address"]["name"], c["reason"]) for c in out["coalesced"])


async def test_throttled_post_lists_who_was_coalesced(board, clock):
    owner, (m0, m1) = await team(board)
    await post(board, m0, kind="update", summary="first")
    clock.advance(minutes=1)
    second = await post(board, m0, kind="blocked", summary="second")
    assert second["push_to"] == []
    assert second["coalesced_count"] == len(second["coalesced"]) == 2
    assert _coalesced_names(second) == [("member1", "throttled"), ("owner", "throttled")]
    assert all("session_uuid" not in c for c in second["coalesced"])


async def test_urgent_and_addressed_members_are_not_coalesced(board, clock):
    owner, (m0, m1) = await team(board)
    await post(board, m0, kind="update", summary="first")
    clock.advance(minutes=1)
    out = await post(board, m0, kind="handoff", summary="over", to=[{"name": "member1"}])
    assert [t["address"]["name"] for t in out["push_to"]] == ["member1"]
    assert _coalesced_names(out) == [("owner", "throttled")]
    urgent = await post(board, owner, kind="decided", summary="done")
    assert urgent["coalesced"] == []
    assert urgent["coalesced_count"] == 0
    assert {t["address"]["name"] for t in urgent["push_to"]} == {"member0", "member1"}


async def test_replay_lists_the_same_throttled_members(board, clock):
    owner, (m0, m1) = await team(board)
    await post(board, m0, kind="update", summary="first")
    clock.advance(minutes=1)
    first = await post(board, m0, summary="second", idempotency_key="k")
    retry = await post(board, m0, summary="second", idempotency_key="k")
    assert retry["replayed"] is True
    assert retry["coalesced"] == first["coalesced"]
    assert retry["coalesced_count"] == first["coalesced_count"] == 2
    assert retry["leased_count"] == 0


async def test_replay_by_former_member_hides_coalesced_names_but_keeps_counts(board, clock):
    owner, (m0, m1) = await team(board)
    await post(board, m0, kind="update", summary="first")
    clock.advance(minutes=1)
    first = await post(board, m0, summary="second", idempotency_key="k")
    assert first["coalesced_count"] == 2
    assert (await board.board_leave(caller=m0, slug="hb-api"))["status"] == "success"
    retry = await post(board, m0, summary="second", idempotency_key="k")
    assert retry["replayed"] is True
    assert retry["coalesced"] == []
    assert retry["coalesced_count"] == 2


async def _member_ids(db, *callers):
    out = []
    for c in callers:
        row = await rows(
            db, "SELECT id FROM board_members WHERE session_uuid = ?", c["session_uuid"]
        )
        out.append(row[0]["id"])
    return out


async def test_board_owed_promotes_queued_rows_once_the_window_ended(board, db, clock):
    owner, (m0, m1) = await team(board)
    first = await post(board, m0, kind="update", summary="first")
    ids = await _member_ids(db, owner, m1)
    await board.board_mark_pushed(caller=m0, seq=first["seq"], sent=ids)
    clock.advance(minutes=1)
    second = await post(board, m0, kind="update", summary="second")
    third = await post(board, m0, kind="update", summary="third")
    assert second["push_to"] == third["push_to"] == []

    clock.advance(minutes=5)
    assert (await board.board_owed(caller=m0))["owed"] == []  # window still open

    clock.advance(minutes=11)
    owed = (await board.board_owed(caller=m0))["owed"]
    assert sorted(o["member_id"] for o in owed) == sorted(ids)
    assert {o["seq"] for o in owed} == {third["seq"]}
    suffix = f" (+1 queued: seq {second['seq']}; /board read hb-api)"
    assert all(o["line"].endswith(suffix) for o in owed)
    assert await push_states(db, second["seq"]) == ["bundled", "bundled"]
    assert await push_states(db, third["seq"]) == ["owed", "owed"]
    stamped = await rows(db, "SELECT last_pushed_at FROM board_members WHERE id = ?", ids[0])
    assert stamped[0]["last_pushed_at"] is not None


async def test_mark_pushed_on_the_carrier_resolves_bundled_rows(board, db, clock):
    owner, (m0, m1) = await team(board)
    first = await post(board, m0, kind="update", summary="first")
    ids = await _member_ids(db, owner, m1)
    await board.board_mark_pushed(caller=m0, seq=first["seq"], sent=ids)
    clock.advance(minutes=1)
    second = await post(board, m0, kind="update", summary="second")
    clock.advance(minutes=16)
    carrier = await post(board, m0, kind="update", summary="carrier")
    out = await board.board_mark_pushed(
        caller=m0, seq=carrier["seq"], sent=[ids[0]], failed=[ids[1]]
    )
    assert (out["sent"], out["failed"]) == (1, 1)
    states = {
        r["member_id"]: r["state"]
        for r in await rows(
            db, "SELECT member_id, state FROM board_pushes WHERE post_seq = ?", second["seq"]
        )
    }
    assert states == {ids[0]: "sent", ids[1]: "failed"}


async def test_queued_rows_older_than_30_minutes_fall_back_to_the_digest(board, db, clock):
    owner, (m0, m1) = await team(board)
    first = await post(board, m0, kind="update", summary="first")
    second = await post(board, m0, kind="update", summary="second")
    clock.advance(minutes=31)
    await board.board_digest(session_uuid=owner["session_uuid"])
    assert await push_states(db, first["seq"]) == ["digest", "digest"]
    assert await push_states(db, second["seq"]) == ["digest", "digest"]


async def test_superseded_same_name_member_gets_no_push(board, db, clock):
    owner, (m0,) = await team(board, 1)
    clock.advance(minutes=1)  # a rebind needs a strictly newer name claim
    reborn = make_caller("member0")
    joined = await board.board_join(caller=reborn, slug="hb-api")
    assert joined["status"] == "success"
    out = await post(board, owner, kind="update")
    assert [t["address"]["name"] for t in out["push_to"]] == ["member0"]
    assert out["push_to"][0]["member_id"] == (await _member_ids(db, reborn))[0]
    assert await _member_ids_or_none(db, m0) == []


async def _member_ids_or_none(db, caller):
    found = await rows(
        db, "SELECT id FROM board_members WHERE session_uuid = ?", caller["session_uuid"]
    )
    return [r["id"] for r in found]


async def test_member_who_left_gets_no_push(board):
    owner, (m0, m1) = await team(board)
    assert (await board.board_leave(caller=m1, slug="hb-api"))["status"] == "success"
    out = await post(board, owner, kind="update")
    assert [t["address"]["name"] for t in out["push_to"]] == ["member0"]


async def test_push_line_carries_unread_suffix_only_when_unread(board, clock):
    owner, (m0, m1) = await team(board)
    await post(board, m0, kind="update", summary="u1")
    queued = await post(board, m0, kind="update", summary="u2")
    out = await post(board, owner, kind="decided", summary="d")
    lines = {t["address"]["name"]: t["line"] for t in out["push_to"]}
    assert lines["member0"] == "[board hb-api] decided: d"
    suffix = f" (+1 queued: seq {queued['seq']}; /board read hb-api)"
    assert lines["member1"] == "[board hb-api] decided: d (+2 unread)" + suffix
    # after reading, the next push carries no unread suffix
    await board.board_read(caller=m1, slug="hb-api")
    clock.advance(minutes=20)
    out2 = await post(board, owner, kind="decided", summary="again")
    lines2 = {t["address"]["name"]: t["line"] for t in out2["push_to"]}
    assert lines2["member1"] == "[board hb-api] decided: again"
    assert lines2["member0"] == "[board hb-api] decided: again (+1 unread)"


async def test_close_pushes_like_decided(board):
    owner, _ = await team(board)
    out = await board.board_close(caller=owner, slug="hb-api", summary="agreed")
    assert out["status"] == "success"
    assert len(out["push_to"]) == 2
    assert out["push_to"][0]["line"].startswith("[board hb-api] close: agreed")


async def test_concurrent_posts_produce_one_owed_and_one_queued(board, db):
    owner, (m0,) = await team(board, 1)
    a, b = await asyncio.gather(
        post(board, owner, summary="one"), post(board, owner, summary="two")
    )
    states = await rows(
        db,
        "SELECT post_seq, state FROM board_pushes WHERE member_id = "
        "(SELECT id FROM board_members WHERE session_uuid = ?)",
        m0["session_uuid"],
    )
    assert sorted(r["state"] for r in states) == ["owed", "queued"]
    assert len(a["push_to"]) + len(b["push_to"]) == 1
    assert a["coalesced_count"] + b["coalesced_count"] == 1


# ------------------------------------------------------------------ idempotency


async def test_idempotent_retry_returns_original_and_does_not_repush(board, db, clock):
    owner, (m0, m1) = await team(board)
    first = await post(board, m0, summary="once", idempotency_key="k1")
    pushes_before = len(await rows(db, "SELECT id FROM board_pushes"))
    retry = await post(board, m0, summary="once", idempotency_key="k1")
    assert retry["seq"] == first["seq"]
    assert retry["replayed"] is True
    # the deliveries are still leased to the first hand-out
    assert retry["push_to"] == []
    assert retry["leased_count"] == 2
    clock.advance(minutes=11)
    retry = await post(board, m0, summary="once", idempotency_key="k1")
    assert sorted(t["member_id"] for t in retry["push_to"]) == sorted(
        t["member_id"] for t in first["push_to"]
    )
    assert [t["delivery_key"] for t in retry["push_to"]] == [
        t["delivery_key"] for t in first["push_to"]
    ]
    assert len(await rows(db, "SELECT id FROM board_pushes")) == pushes_before
    assert len(await rows(db, "SELECT seq FROM board_posts WHERE kind = 'blocked'")) == 1
    other = await post(board, m0, summary="twice", idempotency_key="k2")
    assert other["seq"] != first["seq"]
    # same key from a different author is a different post
    theirs = await post(board, m1, summary="mine", idempotency_key="k1")
    assert theirs["seq"] not in (first["seq"], other["seq"])


async def test_retry_after_unsent_push_still_lists_owed_receivers(board, clock):
    owner, (m0, _m1) = await team(board)
    first = await post(board, m0, summary="x", idempotency_key="k")
    sent = [first["push_to"][0]["member_id"]]
    await board.board_mark_pushed(caller=m0, seq=first["seq"], sent=sent, failed=[])
    clock.advance(minutes=11)  # past the first hand-out's lease
    retry = await post(board, m0, summary="x", idempotency_key="k")
    assert [t["member_id"] for t in retry["push_to"]] == [first["push_to"][1]["member_id"]]


async def test_replay_lists_leased_members_with_reason_leased(board):
    owner, (m0, _m1) = await team(board)
    first = await post(board, m0, summary="x", idempotency_key="k")
    retry = await post(board, m0, summary="x", idempotency_key="k")
    assert retry["push_to"] == []
    assert retry["leased_count"] == len(retry["coalesced"]) == 2
    assert retry["coalesced_count"] == 0
    assert {c["reason"] for c in retry["coalesced"]} == {"leased"}
    assert sorted(c["member_id"] for c in retry["coalesced"]) == sorted(
        t["member_id"] for t in first["push_to"]
    )
    assert all("session_uuid" not in c for c in retry["coalesced"])


# ------------------------------------------------------------------ read cursor


async def test_read_advances_cursor_in_seq_order_with_paging(board, db):
    owner, (m0, _m1) = await team(board)
    seqs = [(await post(board, owner, kind="update", summary=f"p{i}"))["seq"] for i in range(5)]
    first = await board.board_read(caller=m0, slug="hb-api", limit=2)
    assert [p["seq"] for p in first["posts"]] == seqs[:2]
    assert first["more"] is True
    second = await board.board_read(caller=m0, slug="hb-api", limit=20)
    assert [p["seq"] for p in second["posts"]] == seqs[2:]
    assert second["more"] is False
    assert second["owner"] == "owner"
    third = await board.board_read(caller=m0, slug="hb-api")
    assert third["posts"] == []
    cursor = await rows(
        db, "SELECT last_read_seq FROM board_members WHERE session_uuid = ?", m0["session_uuid"]
    )
    assert cursor[0]["last_read_seq"] == seqs[-1]


async def test_read_returns_refs_as_native_list(board):
    owner, (m0, _) = await team(board)
    refs = [{"type": "pr", "value": "42"}, {"type": "commit", "value": "abc123"}]
    await post(board, owner, kind="update", refs=refs)
    out = await board.board_read(caller=m0, slug="hb-api")
    assert out["posts"][0]["refs"] == refs
    assert out["posts"][0]["author"] == "owner"


# ------------------------------------------------------------------ pushes lifecycle


async def test_mark_pushed_sent_failed_and_author_only(board, db):
    owner, (m0, m1) = await team(board)
    out = await post(board, m0)
    ids = {t["address"]["name"]: t["member_id"] for t in out["push_to"]}
    stranger = await board.board_mark_pushed(
        caller=owner, seq=out["seq"], sent=[ids["owner"]], failed=[]
    )
    assert stranger["code"] == "not_author"
    done = await board.board_mark_pushed(
        caller=m0, seq=out["seq"], sent=[ids["owner"]], failed=[ids["member1"]]
    )
    assert (done["sent"], done["failed"]) == (1, 1)
    states = {
        r["member_id"]: r["state"]
        for r in await rows(db, "SELECT member_id, state FROM board_pushes")
    }
    assert states[ids["owner"]] == "sent"
    assert states[ids["member1"]] == "failed"
    again = await board.board_mark_pushed(caller=m0, seq=out["seq"], sent=[ids["owner"]], failed=[])
    assert again["sent"] == 0
    missing = await board.board_mark_pushed(caller=m0, seq=999999, sent=[], failed=[])
    assert missing["code"] == "unknown_post"
    sent_rows = await rows(db, "SELECT sent_at FROM board_pushes WHERE state = 'sent'")
    assert sent_rows[0]["sent_at"] is not None


async def test_owed_shows_after_10_minutes_and_sweeps_to_digest_after_30(board, db, clock):
    owner, (m0, _m1) = await team(board)
    out = await post(board, m0)
    assert (await board.board_owed(caller=m0))["owed"] == []
    clock.advance(minutes=11)
    owed = (await board.board_owed(caller=m0))["owed"]
    assert sorted(o["address"]["name"] for o in owed) == ["member1", "owner"]
    assert {o["seq"] for o in owed} == {out["seq"]}
    assert all(o["slug"] == "hb-api" and o["line"].startswith("[board hb-api]") for o in owed)
    # other sessions never see someone else's owed rows
    assert (await board.board_owed(caller=owner))["owed"] == []

    clock.advance(minutes=20)
    swept = await board.board_owed(caller=m0)
    assert swept["owed"] == []
    assert await push_states(db, out["seq"]) == ["digest", "digest"]
    late = await board.board_mark_pushed(
        caller=m0, seq=out["seq"], sent=[o["member_id"] for o in owed], failed=[]
    )
    assert late["sent"] == 0


async def test_lazy_sweep_runs_on_post_and_digest(board, db, clock):
    owner, (m0, _m1) = await team(board)
    first = await post(board, m0)
    clock.advance(minutes=31)
    await board.board_digest(session_uuid=owner["session_uuid"])
    assert await push_states(db, first["seq"]) == ["digest", "digest"]
    second = await post(board, m0)
    clock.advance(minutes=31)
    await post(board, m0, kind="update")
    assert await push_states(db, second["seq"]) == ["digest", "digest"]


# ------------------------------------------------------------------ digest


async def test_digest_empty_when_nothing_to_say(board):
    owner, (m0, _) = await team(board)
    assert (await board.board_digest(session_uuid=owner["session_uuid"]))["digest"] == ""
    assert (await board.board_digest(session_uuid="never-seen"))["digest"] == ""


async def test_digest_pending_invite_line_only_when_unresolved_invites_exist(board):
    owner = make_caller("owner")
    await open_board(board, owner)
    stranger = "stranger-uuid"
    assert (await board.board_digest(session_uuid=stranger))["digest"] == ""
    await board.board_invite(
        caller=owner, slug="hb-api", invitees=[{"name": "ghost"}], mode="later"
    )
    text = (await board.board_digest(session_uuid=stranger))["digest"]
    assert text == f"[round-table] invite pending, run /board register (session {stranger})"
    # once registered, the unresolved invite resolves and the line is gone
    ghost = {"session_uuid": stranger, "session_name": "ghost"}
    await board.board_register(caller=ghost)
    text = (await board.board_digest(session_uuid=stranger))["digest"]
    assert "invite pending" not in text
    assert "- invite: hb-api from owner (later) -> /board join hb-api" in text


async def test_digest_unread_does_not_advance_cursor(board, db):
    owner, (m0, _) = await team(board)
    cursor_sql = "SELECT last_read_seq FROM board_members WHERE session_uuid = ?"
    cursor_before = (await rows(db, cursor_sql, m0["session_uuid"]))[0]["last_read_seq"]
    await post(board, owner, kind="decided", summary="EventBus.publish takes Envelope")
    text = (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"]
    lines = text.split("\n")
    assert lines[0] == "[round-table] 1 board"
    assert lines[1] == (
        '- hb-api: 1 unread, last decided "EventBus.publish takes Envelope" -> /board read hb-api'
    )
    again = (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"]
    assert again == text
    cursor = await rows(db, cursor_sql, m0["session_uuid"])
    assert cursor[0]["last_read_seq"] == cursor_before
    await board.board_read(caller=m0, slug="hb-api")
    assert (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"] == ""


async def test_digest_ignores_own_posts(board):
    owner, _ = await team(board)
    await post(board, owner, kind="update")
    assert (await board.board_digest(session_uuid=owner["session_uuid"]))["digest"] == ""


async def test_digest_owed_lines_after_10_minutes(board, clock):
    owner, (m0, _m1) = await team(board)
    out = await post(board, m0)
    assert (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"] == ""
    clock.advance(minutes=11)
    text = (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"]
    lines = text.split("\n")
    assert lines[0] == "[round-table] 1 push owed"
    assert lines[1].startswith(f"- you owe pushes for post {out['seq']}: ")
    assert lines[1].endswith(f" -> /board pushed {out['seq']}")
    clock.advance(minutes=30)
    assert (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"] == ""


async def test_digest_stale_and_owner_gone(board, clock):
    owner, (m0, m1) = await team(board)
    await post(board, owner, kind="update")
    await board.board_read(caller=m0, slug="hb-api")
    await board.board_read(caller=m1, slug="hb-api")
    clock.advance(days=8)
    # members were also unseen for 8 days; refresh member sessions only
    await board.board_register(caller=m0)
    # member first: the owner's own digest refreshes the owner's last_seen_at
    member_digest = (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"]
    assert "- hb-api: owner gone (owner, 8d) -> /board claim hb-api" in member_digest
    assert "stale" not in member_digest
    owner_digest = (await board.board_digest(session_uuid=owner["session_uuid"]))["digest"]
    assert "- hb-api: stale 8d (you own it) -> post or /board close" in owner_digest
    assert "owner gone" not in owner_digest


async def test_digest_is_at_most_8_lines_of_160_chars(board):
    owner = make_caller("owner")
    member = make_caller("member")
    await board.board_register(caller=member)
    slugs = [f"board-with-a-fairly-long-slug-{i}" for i in range(10)]
    for slug in slugs:
        await open_board(board, owner, slug, [{"name": "member"}], mode="later")
        await board.board_join(caller=member, slug=slug)
        await post(board, owner, slug=slug, kind="decided", summary="d" * 100)
    text = (await board.board_digest(session_uuid=member["session_uuid"]))["digest"]
    lines = text.split("\n")
    assert len(lines) == 8
    assert all(len(line) <= 160 for line in lines)
    assert lines[0] == "[round-table] 10 boards"
    assert lines[-1] == "+4 more -> /board list"
    for line, slug in zip(lines[1:7], slugs, strict=False):
        assert line.endswith(f"-> /board read {slug}")


async def test_digest_orders_blocked_and_decided_first(board):
    owner, (m0,) = await team(board, 1, slug="quiet")
    await open_board(board, owner, slug="loud", invitees=[{"name": "member0"}], mode="later")
    await board.board_join(caller=m0, slug="loud")
    await post(board, owner, slug="quiet", kind="update", summary="a")
    await post(board, owner, slug="quiet", kind="update", summary="b")
    await post(board, owner, slug="loud", kind="decided", summary="c")
    lines = (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"].split("\n")
    assert lines[1].startswith("- loud: 1 unread")
    assert lines[2].startswith("- quiet: 2 unread")


# ------------------------------------------------------------------ ownership


async def test_transfer_by_owner_writes_handoff(board, db):
    owner, (m0, _) = await team(board)
    out = await board.board_transfer_owner(
        caller=owner, slug="hb-api", new_owner={"name": "member0"}
    )
    assert out["status"] == "success"
    assert out["owner"] == "member0"
    assert out["coalesced"] == []
    roles = {
        r["session_uuid"]: r["role"]
        for r in await rows(db, "SELECT session_uuid, role FROM board_members")
    }
    assert roles[m0["session_uuid"]] == "owner"
    assert roles[owner["session_uuid"]] == "member"
    kinds = [r["kind"] for r in await rows(db, "SELECT kind FROM board_posts ORDER BY seq")]
    assert kinds[-1] == "handoff"
    # only the new owner may decide now
    assert (await post(board, owner, kind="decided"))["code"] == "not_owner"


async def test_transfer_permissions(board):
    owner, (m0, m1) = await team(board)
    other = await board.board_transfer_owner(
        caller=m0, slug="hb-api", new_owner={"name": "member1"}
    )
    assert other["code"] == "not_owner"
    claim_active = await board.board_transfer_owner(
        caller=m0, slug="hb-api", new_owner={"name": "member0"}
    )
    assert claim_active["code"] == "not_owner"
    nonmember = await board.board_transfer_owner(
        caller=owner, slug="hb-api", new_owner={"name": "nobody"}
    )
    assert nonmember["code"] == "unknown_address"
    outsider = make_caller("outsider")
    await board.board_register(caller=outsider)
    not_member = await board.board_transfer_owner(
        caller=owner, slug="hb-api", new_owner={"name": "outsider"}
    )
    assert not_member["code"] == "not_member"


async def test_claim_when_owner_unseen_for_3_days(board, clock):
    owner, (m0, m1) = await team(board)
    clock.advance(days=4)
    claim = await board.board_transfer_owner(
        caller=m0, slug="hb-api", new_owner={"name": "member0"}
    )
    assert claim["status"] == "success", claim
    assert claim["owner"] == "member0"


async def test_claim_when_last_push_to_owner_failed(board):
    owner, (m0, m1) = await team(board)
    out = await post(board, m0)
    owner_member = next(t["member_id"] for t in out["push_to"] if t["address"]["name"] == "owner")
    other = next(t["member_id"] for t in out["push_to"] if t["address"]["name"] == "member1")
    await board.board_mark_pushed(caller=m0, seq=out["seq"], sent=[other], failed=[owner_member])
    claim = await board.board_transfer_owner(
        caller=m1, slug="hb-api", new_owner={"name": "member1"}
    )
    assert claim["status"] == "success", claim


async def test_leave_rules(board, db):
    owner, (m0, _) = await team(board)
    assert (await board.board_leave(caller=owner, slug="hb-api"))["code"] == "owner_must_transfer"
    assert (await board.board_leave(caller=make_caller("zz"), slug="hb-api"))[
        "code"
    ] == "not_member"
    assert (await board.board_leave(caller=m0, slug="hb-api"))["status"] == "success"
    assert (await post(board, m0))["code"] == "not_member"
    assert len(await rows(db, "SELECT id FROM board_members")) == 2


async def test_close_rules(board, db):
    owner, (m0, _) = await team(board)
    assert (await board.board_close(caller=m0, slug="hb-api", summary="x"))["code"] == "not_owner"
    assert (await board.board_close(caller=owner, slug="hb-api", summary="x" * 101))["code"] == (
        "over_length"
    )
    done = await board.board_close(caller=owner, slug="hb-api", summary="agreed")
    assert done["status"] == "success"
    stored = await rows(db, "SELECT status, close_reason, closed_at FROM board_boards")
    assert stored[0]["status"] == "closed"
    assert stored[0]["close_reason"] == "agreed"
    assert stored[0]["closed_at"] is not None
    assert (await post(board, owner))["code"] == "board_closed"
    again = await board.board_close(caller=owner, slug="hb-api", summary="again")
    assert again["code"] == "board_closed"
    # a closed board shows its unread close post in the digest until it is read
    unread = (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"]
    assert "hb-api" in unread and "close" in unread
    assert (await board.board_read(caller=m0, slug="hb-api"))["status"] == "success"
    assert (await board.board_digest(session_uuid=m0["session_uuid"]))["digest"] == ""


def test_fit_caps_whole_line_even_with_long_slug():
    from core.board_engine import DIGEST_LINE_MAX_CHARS, _fit

    line = _fit(f"- {'s' * 200}: 3 unread, last update ", "summary", " -> /board read x")
    assert len(line) <= DIGEST_LINE_MAX_CHARS


# ------------------------------------------------------------------ user view


async def test_status_members_include_project_path(board):
    owner = make_caller("owner") | {"project_path": "/work/owner-tree"}
    await open_board(board, owner, invitees=[{"name": "ghost"}], mode="later")
    entry = (await board.board_status())["boards"][0]
    paths = {m["name"]: m["project_path"] for m in entry["members"]}
    assert paths == {"owner": "/work/owner-tree", "ghost": None}
    assert {"name", "role", "unread", "project_path"} <= set(entry["members"][0])


async def test_needs_user_resolution_and_status(board):
    owner, (m0, m1) = await team(board)
    flagged = await post(board, m0, kind="update", summary="need a call", needs_user=True)
    await post(board, m1, kind="blocked", summary="stuck on api")
    status = await board.board_status()
    assert status["needs_user_open"] == 1
    assert [p["seq"] for p in status["needs_user"]] == [flagged["seq"]]
    assert [p["summary"] for p in status["blocked"]] == ["stuck on api"]
    entry = status["boards"][0]
    assert entry["slug"] == "hb-api"
    assert entry["owner"] == "owner"
    assert {m["name"] for m in entry["members"]} == {"owner", "member0", "member1"}
    unread = {m["name"]: m["unread"] for m in entry["members"]}
    assert unread["owner"] == 2
    assert unread["member1"] == 1

    assert (await board.board_resolve_needs_user(caller=m1, seq=flagged["seq"]))["code"] == (
        "not_owner"
    )
    assert (await board.board_resolve_needs_user(caller=m0, seq=flagged["seq"]))["status"] == (
        "success"
    )
    assert (await board.board_status())["needs_user_open"] == 0
    plain = await post(board, owner, kind="update")
    assert (await board.board_resolve_needs_user(caller=owner, seq=plain["seq"]))["code"] == (
        "not_needs_user"
    )
    assert (await board.board_resolve_needs_user(caller=owner, seq=999999))[
        "code"
    ] == "unknown_post"


async def test_decided_clears_blocked_in_status(board):
    owner, (m0, _) = await team(board)
    await post(board, m0, kind="blocked", summary="b")
    await post(board, owner, kind="decided", summary="d")
    assert (await board.board_status())["blocked"] == []


async def test_list_mine_and_all(board):
    owner, (m0, _) = await team(board)
    await open_board(board, make_caller("other"), slug="elsewhere")
    await post(board, owner, kind="update")
    mine = (await board.board_list(caller=m0, mine=True))["boards"]
    assert [b["slug"] for b in mine] == ["hb-api"]
    assert mine[0]["my_role"] == "member"
    assert mine[0]["unread"] == 1
    everything = (await board.board_list(caller=m0, mine=False))["boards"]
    assert {b["slug"] for b in everything} == {"hb-api", "elsewhere"}
    assert next(b for b in everything if b["slug"] == "elsewhere")["my_role"] is None


async def test_invalid_caller(board):
    out = await board.board_post(caller={"session_name": "x"}, slug="a", kind="update", summary="s")
    assert out["status"] == "error"
    assert out["code"] == "invalid_caller"


async def test_engine_without_database_raises():
    engine = BoardEngine(lambda: None, now=Clock())
    with pytest.raises(RuntimeError):
        await engine.board_status()
