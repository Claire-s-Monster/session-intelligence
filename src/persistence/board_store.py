"""Shared storage plumbing for the round-table board (both backends).

One DDL template renders to PostgreSQL and SQLite, and a thin transaction
adapter lets the board engine write its SQL once with ``?`` placeholders.
DDL statements carry no comments: PostgreSQLBackend._apply_schema splits SCHEMA
on ';', so a ';' inside a comment would silently drop the next statement.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

# Rendered per dialect. {PK} is an auto-increment primary key, {TS} a timestamp,
# {BOOL} a boolean and {JSON} a JSON document column (JSONB on PG, TEXT JSON on
# SQLite).
_DDL_TEMPLATE: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS board_sessions ("
    "session_uuid TEXT PRIMARY KEY, "
    "session_name TEXT NOT NULL, "
    "session_ref TEXT, "
    "project_path TEXT, "
    "last_seen_at {TS} NOT NULL, "
    "name_seen_at {TS}, "
    "secret_hash TEXT)",
    "CREATE INDEX IF NOT EXISTS idx_board_sessions_name ON board_sessions(session_name)",
    "CREATE TABLE IF NOT EXISTS board_boards ("
    "id {PK}, "
    "slug TEXT NOT NULL UNIQUE, "
    "title TEXT NOT NULL, "
    "contract TEXT NOT NULL, "
    "owner_uuid TEXT NOT NULL, "
    "status TEXT NOT NULL DEFAULT 'open', "
    "created_by_uuid TEXT NOT NULL, "
    "created_at {TS} NOT NULL, "
    "closed_at {TS}, "
    "close_reason TEXT, "
    "parent_board_id BIGINT)",
    "CREATE TABLE IF NOT EXISTS board_members ("
    "id {PK}, "
    "board_id BIGINT NOT NULL, "
    "session_uuid TEXT, "
    "invite_name TEXT, "
    "invite_ref TEXT, "
    "role TEXT NOT NULL, "
    "invite_mode TEXT, "
    "invited_by_uuid TEXT, "
    "joined_at {TS}, "
    "last_read_seq BIGINT NOT NULL DEFAULT 0, "
    "last_pushed_at {TS}, "
    "last_push_id BIGINT, "
    "UNIQUE (board_id, session_uuid))",
    "CREATE INDEX IF NOT EXISTS idx_board_members_session ON board_members(session_uuid)",
    "CREATE INDEX IF NOT EXISTS idx_board_members_board ON board_members(board_id)",
    "CREATE TABLE IF NOT EXISTS board_posts ("
    "seq {SEQ}, "
    "board_id BIGINT NOT NULL, "
    "author_uuid TEXT NOT NULL, "
    "kind TEXT NOT NULL, "
    "summary TEXT NOT NULL, "
    "what_changed TEXT, "
    "needs_user {BOOL} NOT NULL DEFAULT {FALSE}, "
    "needs_user_resolved {BOOL} NOT NULL DEFAULT {FALSE}, "
    "refs {JSON}, "
    "to_addresses {JSON}, "
    "idempotency_key TEXT, "
    "created_at {TS} NOT NULL, "
    "UNIQUE (board_id, author_uuid, idempotency_key))",
    "CREATE INDEX IF NOT EXISTS idx_board_posts_board_seq ON board_posts(board_id, seq)",
    "CREATE TABLE IF NOT EXISTS board_pushes ("
    "id {PK}, "
    "post_seq BIGINT NOT NULL, "
    "member_id BIGINT NOT NULL, "
    "state TEXT NOT NULL, "
    "created_at {TS} NOT NULL, "
    "sent_at {TS}, "
    "bundled_into BIGINT, "
    "leased_until {TS}, "
    "origin_member_id BIGINT)",
    "CREATE INDEX IF NOT EXISTS idx_board_pushes_member_state ON board_pushes(member_id, state)",
    "CREATE INDEX IF NOT EXISTS idx_board_pushes_state_created ON board_pushes(state, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_board_pushes_post ON board_pushes(post_seq)",
)


def _render(
    pk: str, seq: str, ts: str, boolean: str, json_type: str, false: str
) -> tuple[str, ...]:
    return tuple(
        stmt.format(PK=pk, SEQ=seq, TS=ts, BOOL=boolean, JSON=json_type, FALSE=false)
        for stmt in _DDL_TEMPLATE
    )


PG_BOARD_DDL: tuple[str, ...] = _render(
    pk="BIGSERIAL PRIMARY KEY",
    seq="BIGSERIAL PRIMARY KEY",
    ts="TIMESTAMPTZ",
    boolean="BOOLEAN",
    json_type="JSONB",
    false="FALSE",
)

SQLITE_BOARD_DDL: tuple[str, ...] = _render(
    pk="INTEGER PRIMARY KEY AUTOINCREMENT",
    seq="INTEGER PRIMARY KEY AUTOINCREMENT",
    ts="TEXT",
    boolean="INTEGER",
    json_type="TEXT",
    false="0",
)

BOARD_TABLES = (
    "board_sessions",
    "board_boards",
    "board_members",
    "board_posts",
    "board_pushes",
)


def pg_board_schema() -> str:
    """The PG DDL joined for embedding in SCHEMA (statements split on ';')."""
    return "\n".join(f"    {stmt};" for stmt in PG_BOARD_DDL)


def sqlite_board_schema() -> str:
    return "\n".join(f"    {stmt};" for stmt in SQLITE_BOARD_DDL)


def as_datetime(value: Any) -> datetime | None:
    """Normalise a DB timestamp (datetime on PG, ISO string on SQLite)."""
    if value is None or isinstance(value, datetime):
        return value
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def sqlite_ts(value: Any) -> str | None:
    """A timestamp in the one text form SQLite board rows are written in.

    UTC with microseconds, as SqliteBoardTx binds datetimes: text comparison of
    two values in this form orders them by instant. Legacy values (no
    fractional part, other offsets) do not, so migrations normalise them.
    """
    parsed = as_datetime(value)
    return parsed.astimezone(UTC).isoformat(timespec="microseconds") if parsed else None


def as_iso(value: Any) -> str | None:
    parsed = as_datetime(value)
    return parsed.isoformat() if parsed else None


_PLACEHOLDER = re.compile(r"\?")


class BoardTx:
    """Backend-neutral transaction handle used by BoardEngine.

    SQL uses ``?`` placeholders. ``for_update`` is " FOR UPDATE" on PostgreSQL
    (row locks serialise the throttle decision) and "" on SQLite (BEGIN
    IMMEDIATE already serialises all writers).
    """

    for_update = ""
    board_lock = ""
    # Appended to a SELECT: lock its rows but skip those another tx holds.
    skip_locked = ""
    json_in = "?"
    # Scalar max of two values; canonical text on SQLite orders by instant.
    greatest = "MAX"
    # True where timestamps are text (SQLite): SQL MAX would compare strings, so
    # callers take the monotonic max on parsed datetimes under the write lock.
    text_timestamps = False

    async def newest(self, sql: str, args: tuple[Any, ...], column: str, now: datetime) -> datetime:
        """max(now, stored) for one row, compared chronologically across text formats."""
        row = await self.fetchrow(sql, *args)
        stored = as_datetime(row[column]) if row else None
        return max(now, stored) if stored else now

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        raise NotImplementedError

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        rows = await self.fetch(sql, *args)
        return rows[0] if rows else None

    async def execute(self, sql: str, *args: Any) -> int:
        """Run a statement and return the affected row count."""
        raise NotImplementedError

    async def lock_names(self, names: Any) -> None:
        """Serialise this tx with others touching the same session names.

        No-op on SQLite (BEGIN IMMEDIATE already serialises every writer).
        """
        return None


class PgBoardTx(BoardTx):
    # OF m: the member select LEFT JOINs board_sessions, and PG refuses to lock
    # the nullable side of an outer join.
    for_update = " FOR UPDATE OF m"
    # Taken before the post INSERT so seq allocation and commit follow board order.
    board_lock = " FOR UPDATE"
    skip_locked = " FOR UPDATE SKIP LOCKED"
    json_in = "CAST(? AS JSONB)"
    greatest = "GREATEST"

    @staticmethod
    def _convert(sql: str) -> str:
        counter = iter(range(1, 10_000))
        return _PLACEHOLDER.sub(lambda _m: f"${next(counter)}", sql)

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        rows = await self._conn.fetch(self._convert(sql), *args)
        return [dict(r) for r in rows]

    async def execute(self, sql: str, *args: Any) -> int:
        status = await self._conn.execute(self._convert(sql), *args)
        tail = str(status).rsplit(" ", 1)[-1]
        return int(tail) if tail.isdigit() else 0

    async def lock_names(self, names: Any) -> None:
        """Transaction-scoped advisory lock per name, in sorted order.

        Register (claim, then match unresolved invites) and invite (resolve the
        name, then insert an unresolved invite) each read what the other writes;
        under READ COMMITTED both could miss the other's uncommitted row. Holding
        the name lock across both steps serialises them.
        """
        for name in sorted({str(n) for n in names}):
            await self._conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext('board_session_name'), hashtext($1))",
                name,
            )


class SqliteBoardTx(BoardTx):
    text_timestamps = True

    @staticmethod
    def _args(args: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(sqlite_ts(a) if isinstance(a, datetime) else a for a in args)

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        cursor = await self._conn.execute(sql, self._args(args))
        rows = await cursor.fetchall()
        await cursor.close()
        return [dict(r) for r in rows]

    async def execute(self, sql: str, *args: Any) -> int:
        cursor = await self._conn.execute(sql, self._args(args))
        count = cursor.rowcount
        await cursor.close()
        return max(count, 0)
