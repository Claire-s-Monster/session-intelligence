"""Sub-boards: parent link, reports, briefs, anchored first read, cascading close (#293)."""

from __future__ import annotations

import sqlite3

import pytest

from persistence.postgresql import _MIGRATIONS, PostgreSQLBackend
from persistence.sqlite import SQLiteBackend
from tests.board.conftest import make_caller, rows
from tests.board.test_board_engine import open_board, post, push_states, team

SUB = "hb-sub"


async def open_sub(board, who, slug=SUB, parent="hb-api", **kw):
    return await board.board_open(
        caller=who, slug=slug, title="Sub", contract="sub contract", parent=parent, **kw
    )


async def setup(board):
    """Parent hb-api (owner, member0, member1); member0 owns sub hb-sub with member1 joined."""
    owner, (m0, m1) = await team(board)
    out = await open_sub(board, m0)
    assert out["status"] == "success", out
    assert (await board.board_join(caller=m1, slug=SUB))["status"] == "success"
    return owner, m0, m1


async def report(board, who, slug=SUB, summary="progress", **kw):
    return await post(board, who, slug=slug, kind="report", summary=summary, **kw)


def names(out):
    return sorted(t["address"]["name"] for t in out["push_to"])


# ------------------------------------------------------------------ open validation


async def test_open_parent_unknown_closed_nonmember_depth_self(board):
    owner, m0, m1 = await setup(board)
    outsider = make_caller("outsider")
    assert (await open_sub(board, m0, slug="a", parent="nope"))["code"] == "unknown_board"
    assert (await open_sub(board, outsider, slug="b"))["code"] == "not_member"
    deep = await open_sub(board, m0, slug="c", parent=SUB)
    assert deep["code"] == "invalid_params"
    assert "one level" in deep["error"]
    assert (await open_sub(board, m0, slug="d", parent="d"))["code"] == "invalid_params"
    await open_board(board, owner, "other")
    assert (await board.board_close(caller=owner, slug="other", summary="done"))["status"] == (
        "success"
    )
    assert (await open_sub(board, owner, slug="e", parent="other"))["code"] == "board_closed"


async def test_sub_board_does_not_invite_parent_members(board, db):
    owner, (m0, m1) = await team(board)
    assert (await open_sub(board, m0))["status"] == "success"
    sql = (
        "SELECT m.role FROM board_members m JOIN board_boards b ON b.id = m.board_id "
        "WHERE b.slug = ? ORDER BY m.id"
    )
    # checked before anyone joins: parent members are not auto-invited
    assert [m["role"] for m in await rows(db, sql, SUB)] == ["owner"]
    assert (await board.board_join(caller=m1, slug=SUB))["status"] == "success"
    assert [m["role"] for m in await rows(db, sql, SUB)] == ["owner", "member"]


# ------------------------------------------------------------------ report


async def test_report_lands_on_parent_with_board_ref_and_normal_push(board, db):
    owner, m0, m1 = await setup(board)
    out = await report(board, m0, refs=[{"type": "pr", "value": "7"}])
    assert out["status"] == "success", out
    assert names(out) == ["member1", "owner"]
    assert out["push_to"][0]["line"].startswith("[board hb-api] report: progress")
    parent_posts = await rows(
        db,
        "SELECT p.seq, p.author_uuid, p.refs FROM board_posts p JOIN board_boards b "
        "ON b.id = p.board_id WHERE b.slug = 'hb-api' AND p.kind = 'report'",
    )
    assert [p["seq"] for p in parent_posts] == [out["seq"]]
    assert parent_posts[0]["author_uuid"] == m0["session_uuid"]
    read = await board.board_read(caller=owner, slug="hb-api")
    refs = [p["refs"] for p in read["posts"] if p["kind"] == "report"][0]
    assert refs == [{"type": "pr", "value": "7"}, {"type": "board", "value": SUB}]
    sub_copy = await rows(
        db,
        "SELECT p.seq FROM board_posts p JOIN board_boards b ON b.id = p.board_id "
        "WHERE b.slug = ? AND p.kind = 'report'",
        SUB,
    )
    assert len(sub_copy) == 1
    assert await push_states(db, sub_copy[0]["seq"]) == []  # the anchor copy never pushes
    # a second report inside the 15-minute window is queued, not pushed
    again = await report(board, m0, summary="more")
    assert again["push_to"] == []
    assert again["coalesced_count"] == 2


async def test_report_replay_returns_original(board, db):
    owner, m0, m1 = await setup(board)
    first = await report(board, m0, idempotency_key="k1")
    retry = await report(board, m0, idempotency_key="k1")
    assert retry["replayed"] is True
    assert retry["seq"] == first["seq"]
    count = await rows(db, "SELECT COUNT(*) AS n FROM board_posts WHERE kind = 'report'")
    assert count[0]["n"] == 2  # one on the parent, one anchor on the sub-board


async def test_report_rejections(board):
    owner, m0, m1 = await setup(board)
    assert (await report(board, m1))["code"] == "not_owner"
    assert (await report(board, owner, slug="hb-api"))["code"] == "invalid_params"
    assert (await board.board_leave(caller=m0, slug="hb-api"))["status"] == "success"
    assert (await report(board, m0))["code"] == "not_member"


async def test_report_needs_open_boards(board):
    owner, m0, m1 = await setup(board)
    assert (await board.board_close(caller=m0, slug=SUB, summary="done"))["status"] == "success"
    assert (await report(board, m0))["code"] == "board_closed"


# ------------------------------------------------------------------ brief


async def test_brief_is_owner_only_and_never_pushes(board, db):
    owner, m0, m1 = await setup(board)
    assert (await post(board, m1, slug=SUB, kind="brief", summary="b"))["code"] == "not_owner"
    out = await post(board, m0, slug=SUB, kind="brief", summary="b")
    assert out["status"] == "success"
    assert out["push_to"] == []
    assert await push_states(db, out["seq"]) == []
    stored = await rows(db, "SELECT kind, summary FROM board_posts WHERE seq = ?", out["seq"])
    assert [(r["kind"], r["summary"]) for r in stored] == [("brief", "b")]


async def test_report_key_does_not_collide_with_ordinary_posts(board, db):
    owner, m0, m1 = await setup(board)
    # empty-string key is a real key: the retry replays
    first = await report(board, m0, idempotency_key="")
    retry = await report(board, m0, idempotency_key="")
    assert retry["replayed"] is True and retry["seq"] == first["seq"]
    # an ordinary post can neither use the reserved prefix nor be replayed by a report
    bad = await post(board, m0, slug=SUB, kind="update", summary="u", idempotency_key="\x1fx")
    assert bad["code"] == "invalid_params"
    await post(board, m0, slug=SUB, kind="update", summary="u", idempotency_key="k9")
    rep = await report(board, m0, summary="r", idempotency_key="k9")
    assert rep.get("replayed") is not True
    anchors = await rows(
        db,
        "SELECT COUNT(*) AS n FROM board_posts p JOIN board_boards b ON b.id = p.board_id "
        "WHERE b.slug = ? AND p.kind = 'report'",
        SUB,
    )
    assert anchors[0]["n"] == 2


async def test_report_replay_by_former_parent_member_hands_out_nothing(board):
    owner, m0, m1 = await setup(board)
    first = await report(board, m0, idempotency_key="k1")
    assert (await board.board_leave(caller=m0, slug="hb-api"))["status"] == "success"
    retry = await report(board, m0, idempotency_key="k1")
    assert retry["seq"] == first["seq"]
    assert retry["push_to"] == [] and retry["coalesced"] == []


# ------------------------------------------------------------------ anchored read


async def test_first_read_starts_at_anchor_and_pages_back(board):
    owner, m0, m1 = await setup(board)
    u1 = await post(board, m0, slug=SUB, kind="update", summary="u1")
    u2 = await post(board, m0, slug=SUB, kind="update", summary="u2")
    brief = await post(board, m0, slug=SUB, kind="brief", summary="brief")
    await post(board, m0, slug=SUB, kind="update", summary="u3")
    late = make_caller("late")
    joined = await board.board_join(caller=late, slug=SUB)
    assert [p["summary"] for p in joined["posts"]] == ["brief", "u3"]
    assert joined["earlier_before_seq"] == brief["seq"]
    # cursor advanced to the last returned post
    assert (await board.board_read(caller=late, slug=SUB))["posts"] == []
    page = await board.board_read(caller=late, slug=SUB, before_seq=brief["seq"], limit=1)
    assert [p["summary"] for p in page["posts"]] == ["u2"]
    assert page["earlier_before_seq"] == u2["seq"]
    page = await board.board_read(caller=late, slug=SUB, before_seq=u2["seq"], limit=5)
    assert [p["seq"] for p in page["posts"]] == [u1["seq"]]
    assert page["earlier_before_seq"] is None
    # paging back left the cursor alone
    await post(board, m0, slug=SUB, kind="update", summary="u4")
    assert [p["summary"] for p in (await board.board_read(caller=late, slug=SUB))["posts"]] == [
        "u4"
    ]


async def test_anchor_without_older_posts_and_cursor_above_zero_unchanged(board):
    owner, m0, m1 = await setup(board)
    first = await report(board, m0)
    joined = await board.board_join(caller=make_caller("x"), slug=SUB)
    assert joined["posts"][0]["seq"] == first["seq"] + 1  # the silent anchor copy
    assert joined["earlier_before_seq"] is None
    # member1 reads (cursor 0, anchor = the copy), then posts arrive: normal cursor reads
    await board.board_read(caller=m1, slug=SUB)
    await post(board, m0, slug=SUB, kind="brief", summary="b")
    await post(board, m0, slug=SUB, kind="update", summary="after")
    again = await board.board_join(caller=m1, slug=SUB)
    assert [p["summary"] for p in again["posts"]] == ["b", "after"]
    assert again["earlier_before_seq"] is None


async def test_no_anchor_reads_everything(board):
    owner, m0, m1 = await setup(board)
    await post(board, m0, slug=SUB, kind="update", summary="u1")
    await post(board, m0, slug=SUB, kind="update", summary="u2")
    joined = await board.board_join(caller=make_caller("y"), slug=SUB)
    assert [p["summary"] for p in joined["posts"]] == ["u1", "u2"]
    assert joined["earlier_before_seq"] is None


# ------------------------------------------------------------------ listings


async def test_sub_boards_and_parent_in_join_list_status(board):
    owner, m0, m1 = await setup(board)
    joined = await board.board_join(caller=owner, slug="hb-api")
    assert joined["sub_boards"] == [{"slug": SUB, "title": "Sub", "owner": "member0"}]
    listing = {b["slug"]: b for b in (await board.board_list(caller=owner, mine=False))["boards"]}
    assert listing["hb-api"]["open_sub_boards"] == 1
    assert listing["hb-api"]["parent"] is None
    assert listing[SUB]["parent"] == "hb-api"
    assert listing[SUB]["open_sub_boards"] == 0
    status = {b["slug"]: b for b in (await board.board_status())["boards"]}
    assert status[SUB]["parent"] == "hb-api"
    assert [s["slug"] for s in status["hb-api"]["sub_boards"]] == [SUB]
    await board.board_close(caller=m0, slug=SUB, summary="done")
    assert (await board.board_read(caller=owner, slug="hb-api"))["sub_boards"] == []


# ------------------------------------------------------------------ close


async def test_parent_close_blocked_by_open_subs_then_cascade(board, db):
    owner, m0, m1 = await setup(board)
    blocked = await board.board_close(caller=owner, slug="hb-api", summary="bye")
    assert blocked["code"] == "open_sub_boards"
    assert blocked["sub_boards"] == [SUB]
    assert (await rows(db, "SELECT status FROM board_boards WHERE slug = 'hb-api'"))[0][
        "status"
    ] == "open"
    out = await board.board_close(caller=owner, slug="hb-api", summary="bye", cascade=True)
    assert out["status"] == "success", out
    (cascaded,) = out["cascaded"]
    assert cascaded["slug"] == SUB
    assert names(cascaded) == ["member0", "member1"]
    sub = (await rows(db, "SELECT status, close_reason FROM board_boards WHERE slug = ?", SUB))[0]
    assert sub["status"] == "closed"
    assert sub["close_reason"] == "parent closed: hb-api"
    assert "parent_report" not in out


async def test_closing_a_sub_leaves_the_parent_open(board, db):
    owner, m0, m1 = await setup(board)
    out = await board.board_close(caller=m0, slug=SUB, summary="done")
    assert out["status"] == "success"
    assert "parent_report" not in out
    assert (await rows(db, "SELECT status FROM board_boards WHERE slug = 'hb-api'"))[0][
        "status"
    ] == "open"


async def test_close_with_report_is_atomic_and_urgent(board, db):
    owner, m0, m1 = await setup(board)
    await report(board, m0, summary="mid-way")  # opens the 15-minute throttle on the parent
    out = await board.board_close(
        caller=m0,
        slug=SUB,
        summary="all done",
        report_to_parent=True,
        what_changed="detail that stays off the line",
        refs=[{"type": "pr", "value": "9"}],
    )
    assert out["status"] == "success", out
    assert names(out) == ["member1"]  # the sub-board close push
    parent_report = out["parent_report"]
    assert parent_report["slug"] == "hb-api"
    assert names(parent_report) == ["member1", "owner"]  # urgent: not throttled
    for target in parent_report["push_to"]:
        assert target["line"].startswith("[board hb-api] report: all done")
        assert "detail" not in target["line"]
    final = await rows(
        db, "SELECT what_changed FROM board_posts WHERE seq = ?", parent_report["seq"]
    )
    assert final[0]["what_changed"] == "detail that stays off the line"
    assert (await rows(db, "SELECT status FROM board_boards WHERE slug = ?", SUB))[0][
        "status"
    ] == "closed"


async def test_close_with_report_rolls_back_when_report_is_rejected(board, db):
    owner, m0, m1 = await setup(board)
    await board.board_leave(caller=m0, slug="hb-api")
    out = await board.board_close(caller=m0, slug=SUB, summary="done", report_to_parent=True)
    assert out["code"] == "not_member"
    assert (await rows(db, "SELECT status FROM board_boards WHERE slug = ?", SUB))[0][
        "status"
    ] == "open"
    assert not await rows(db, "SELECT 1 AS x FROM board_posts WHERE kind IN ('report', 'close')")
    top = await board.board_close(caller=owner, slug="hb-api", summary="x", report_to_parent=True)
    assert top["code"] == "invalid_params"


# ------------------------------------------------------------------ migration


async def test_sqlite_migration_adds_parent_column(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE board_boards (id INTEGER PRIMARY KEY AUTOINCREMENT, slug TEXT NOT NULL "
        "UNIQUE, title TEXT NOT NULL, contract TEXT NOT NULL, owner_uuid TEXT NOT NULL, "
        "status TEXT NOT NULL DEFAULT 'open', created_by_uuid TEXT NOT NULL, "
        "created_at TEXT NOT NULL, closed_at TEXT, close_reason TEXT)"
    )
    conn.commit()
    conn.close()
    for _ in range(2):
        backend = SQLiteBackend(str(path))
        await backend.initialize()
        await backend.close()
    conn = sqlite3.connect(path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(board_boards)")}
    conn.close()
    assert "parent_board_id" in cols


async def test_postgres_migration_adds_parent_column(db):
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("PostgreSQL only")
    stmts = [m for m in _MIGRATIONS if "parent_board_id" in m and not m.startswith("CREATE TABLE")]
    assert len(stmts) == 2
    async with db.board_tx() as tx:
        await tx.execute("ALTER TABLE board_boards DROP COLUMN parent_board_id")
        for stmt in stmts:
            await tx.execute(stmt)
        found = await tx.fetch(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'board_boards' AND column_name = 'parent_board_id'"
        )
    assert len(found) == 1
