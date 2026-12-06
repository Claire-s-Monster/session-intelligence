"""Post creation is serialised per board on PostgreSQL (row lock before the INSERT)."""

from __future__ import annotations

import asyncpg
import pytest

from persistence.postgresql import PostgreSQLBackend
from tests.board.conftest import make_caller, rows


async def test_open_post_transaction_holds_board_row_lock(board, db):
    if not isinstance(db, PostgreSQLBackend):
        pytest.skip("board row lock is PostgreSQL-specific; SQLite uses BEGIN IMMEDIATE")
    owner = make_caller("owner")
    opened = await board.board_open(
        caller=owner, slug="lock-api", title="T", contract="c", invitees=[], mode="now"
    )
    assert opened["status"] == "success", opened
    (board_row,) = await rows(db, "SELECT * FROM board_boards WHERE slug = ?", "lock-api")

    async with db.board_tx() as tx:
        result = await board._insert_post(
            tx,
            board_row,
            author_uuid=owner["session_uuid"],
            kind="blocked",
            summary="first",
            what_changed=None,
            needs_user=False,
            refs=[],
            idempotency_key=None,
            now=board.now(),
        )
        assert result.seq > 0

        # Same transaction still open: a second connection cannot take the board row.
        async with db.board_tx() as other:
            with pytest.raises(asyncpg.exceptions.LockNotAvailableError):
                await other.fetch(
                    "SELECT id FROM board_boards WHERE id = ? FOR UPDATE NOWAIT", board_row["id"]
                )

    # Committed: the lock is released and the next post can proceed.
    async with db.board_tx() as other:
        got = await other.fetch(
            "SELECT id FROM board_boards WHERE id = ? FOR UPDATE NOWAIT", board_row["id"]
        )
        assert got
