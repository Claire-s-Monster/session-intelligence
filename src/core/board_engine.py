"""Round-table board engine: cross-session boards, throttled pushes, digest.

All SQL is written once with ``?`` placeholders and runs through the backend's
``board_tx()`` (PostgreSQL: pooled connection + transaction with row locks;
SQLite: BEGIN IMMEDIATE on a dedicated connection). The push-throttle decision
and the owed-row inserts happen in the same transaction as the post insert.

PostgreSQL lock order, on every write path: the caller's board_sessions row,
then session-name advisory locks (sorted; register and invite only), then
board rows (ascending id), then member rows (ascending id), then push rows.
The lazy sweep runs in its own short transaction and skips locked rows, so it
never holds push-row locks while another statement waits. The one lock taken
out of that order, another session's board_sessions row when an ack retires a
dead member row, is SKIP LOCKED: it never waits, and a row it cannot take is
left in place.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any

from pydantic import ValidationError

from models.board_models import (
    BOARD_POST_KINDS,
    MAX_TO_ADDRESSES,
    PUSHING_KINDS,
    URGENT_KINDS,
    BoardAddress,
    BoardCaller,
    BoardRef,
    CoalescedMember,
    OpenResult,
    PostResult,
    PostView,
    PushTarget,
    ReadResult,
    error_result,
    over_length_error,
)
from persistence.board_store import BoardTx, as_datetime, as_iso

logger = logging.getLogger(__name__)

PUSH_THROTTLE = timedelta(minutes=15)
ACTION_PREFIX = "ACTION FOR YOU: "
OWED_TO_DIGEST = timedelta(minutes=30)
OWED_VISIBLE_AFTER = timedelta(minutes=10)
OWNER_GONE_AFTER = timedelta(days=3)
STALE_AFTER = timedelta(days=7)
LIVE_SESSION_WINDOW = timedelta(days=3)
# A non-owner member row whose last this many settled pushes all failed, with
# no sign of life from its session since the first of them, is retired.
RETIRE_AFTER_FAILURES = 3
# A handed-out delivery is leased to that hand-out; replay and board_owed skip it
# until the lease ends (the same 10 minutes after which board_owed lists it).
PUSH_LEASE = OWED_VISIBLE_AFTER

DIGEST_MAX_LINES = 8
DIGEST_MAX_DETAIL_LINES = DIGEST_MAX_LINES - 2  # header + "+N more" line
DIGEST_LINE_MAX_CHARS = 160
READ_LIMIT_MAX = 100
LIST_LIMIT = 100
STATUS_LIMIT = 50

# A member's address: its CURRENT registry name+ref when the uuid is
# registered, else the invite's name+ref. Never a mix: a renamed session that
# dropped its ref must not be paired with the ref it was invited under, an
# address _resolve could never match.
_MEMBER_NAME = "CASE WHEN s.session_uuid IS NULL THEN m.invite_name ELSE s.session_name END"
_MEMBER_REF = "CASE WHEN s.session_uuid IS NULL THEN m.invite_ref ELSE s.session_ref END"

_MEMBER_SELECT = (
    "SELECT m.id, m.board_id, m.session_uuid, m.role, m.invite_mode, m.invite_name, "
    "m.invite_ref, m.invited_by_uuid, m.last_read_seq, m.last_pushed_at, "
    f"{_MEMBER_NAME} AS name, "
    f"{_MEMBER_REF} AS ref, "
    "s.name_seen_at AS claimed_at "
    "FROM board_members m LEFT JOIN board_sessions s ON s.session_uuid = m.session_uuid "
)

# A delivery's ack key: the member row it was created for. A reclaim re-homes
# the deleted row's pending pushes (as 'digest') on the surviving row but records
# that origin, so the key (like delivery_key) never changes after a hand-out.
_ACK_KEY = "COALESCE(origin_member_id, member_id)"

_PUSH_ROWS_SELECT = (
    "SELECT pu.id AS push_id, pu.post_seq, pu.member_id, pu.created_at AS pushed_at, "
    "COALESCE(pu.origin_member_id, pu.member_id) AS ack_id, "
    "po.kind, po.summary, po.to_addresses, b.slug, b.contract, po.board_id, "
    "m.session_uuid AS member_uuid, m.last_read_seq, "
    f"{_MEMBER_NAME} AS name, "
    f"{_MEMBER_REF} AS ref "
    "FROM board_pushes pu "
    "JOIN board_posts po ON po.seq = pu.post_seq "
    "JOIN board_boards b ON b.id = po.board_id "
    "JOIN board_members m ON m.id = pu.member_id "
    "LEFT JOIN board_sessions s ON s.session_uuid = m.session_uuid "
    "WHERE pu.state = 'owed' AND "
)

# Owner-gone evidence, shared by the claim check and the digest query: the
# outcome of the most recently delivered carrier push to the owner. Pending
# (owed/queued), expired and bundled rows are not outcomes and never mask one.
# {col} is the state or the outcome time: sent_at holds the ack time of a sent
# or a failed carrier; failed rows from before that fall back to created_at.
_OWNER_PUSH_SQL = (
    "SELECT {col} FROM board_pushes pu JOIN board_members om ON om.id = pu.member_id "
    "WHERE om.board_id = {board} AND om.session_uuid = {owner} "
    "AND pu.state IN ('sent', 'failed') AND pu.bundled_into IS NULL "
    "ORDER BY pu.created_at DESC, pu.id DESC LIMIT 1"
)
_OWNER_PUSH_AT = "COALESCE(pu.sent_at, pu.created_at)"


def _seen_since(seen_at: datetime | None, failed_at: datetime | None) -> bool:
    """True when a session's last_seen_at is strictly after a push outcome time.

    The outcome time is _OWNER_PUSH_AT (a failed ack's sent_at, else the legacy
    created_at); an unknown time on either side is no sign of life.
    """
    return seen_at is not None and failed_at is not None and seen_at > failed_at


def _owner_gone_reason(
    seen_at: datetime | None, push_state: str | None, push_at: datetime | None, now: datetime
) -> str:
    """Why the owner counts as gone ("" if not): unseen for 3 days, or a failed
    last push with no sign of life from the owner's session since that failure."""
    if seen_at is not None and now - seen_at > OWNER_GONE_AFTER:
        return f"{_days(now - seen_at)}d"
    if push_state == "failed" and not _seen_since(seen_at, push_at):
        return "push failed"
    return ""


_READ_POSTS_SELECT = (
    "SELECT p.seq, p.kind, p.summary, p.what_changed, p.needs_user, p.refs, "
    "p.to_addresses, p.created_at, "
    "COALESCE(s.session_name, SUBSTR(p.author_uuid, 1, 8)) AS author "
    "FROM board_posts p LEFT JOIN board_sessions s ON s.session_uuid = p.author_uuid "
    "WHERE p.board_id = ? AND "
)

_DIGEST_SQL = (
    "SELECT m.id AS member_id, m.role, m.invite_mode, m.last_read_seq, "
    "b.id AS board_id, b.slug, b.status AS board_status, b.owner_uuid, "
    "b.created_at AS board_created, "
    "(SELECT COUNT(*) FROM board_posts p WHERE p.board_id = b.id "
    "AND p.seq > m.last_read_seq AND p.author_uuid <> ?) AS unread, "
    "(SELECT COUNT(*) FROM board_posts p WHERE p.board_id = b.id "
    "AND p.seq > m.last_read_seq AND p.author_uuid <> ? "
    "AND p.kind IN ('blocked', 'decided')) AS hot, "
    "(SELECT MAX(p.created_at) FROM board_posts p WHERE p.board_id = b.id) AS newest, "
    "(SELECT p.kind FROM board_posts p WHERE p.board_id = b.id "
    "AND p.seq > m.last_read_seq AND p.author_uuid <> ? ORDER BY p.seq DESC LIMIT 1) "
    "AS last_kind, "
    "(SELECT p.summary FROM board_posts p WHERE p.board_id = b.id "
    "AND p.seq > m.last_read_seq AND p.author_uuid <> ? ORDER BY p.seq DESC LIMIT 1) "
    "AS last_summary, "
    "(SELECT s.session_name FROM board_sessions s WHERE s.session_uuid = m.invited_by_uuid) "
    "AS inviter, "
    "(SELECT s.session_name FROM board_sessions s WHERE s.session_uuid = b.owner_uuid) "
    "AS owner_name, "
    "(SELECT s.last_seen_at FROM board_sessions s WHERE s.session_uuid = b.owner_uuid) "
    "AS owner_seen, ("
    + _OWNER_PUSH_SQL.format(col="pu.state", board="b.id", owner="b.owner_uuid")
    + ") AS owner_push_state, ("
    + _OWNER_PUSH_SQL.format(col=_OWNER_PUSH_AT, board="b.id", owner="b.owner_uuid")
    + ") AS owner_push_at "
    "FROM board_members m JOIN board_boards b ON b.id = m.board_id "
    "WHERE m.session_uuid = ? AND (b.status = 'open' OR (b.status = 'closed' "
    "AND m.role IN ('owner', 'member') AND EXISTS (SELECT 1 FROM board_posts c "
    "WHERE c.board_id = b.id AND c.seq > m.last_read_seq AND c.author_uuid <> ?)))"
)
_DIGEST_PARAMS = 6


class BoardError(Exception):
    """A tool-level failure that becomes {status: error, code: ...}."""

    def __init__(self, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code = code
        self.extra = extra

    def to_result(self) -> dict[str, Any]:
        return error_result(self.code, str(self), **self.extra)


def _guard(
    fn: Callable[..., Awaitable[dict[str, Any]]],
) -> Callable[..., Awaitable[dict[str, Any]]]:
    """Turn BoardError / validation failures into the inner error envelope."""

    @wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return await fn(*args, **kwargs)
        except BoardError as exc:
            return exc.to_result()
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"])
            return error_result("invalid_params", f"{where}: {first['msg']}")

    return wrapper


def _caller(raw: Any) -> BoardCaller:
    if not isinstance(raw, dict):
        raise BoardError("invalid_caller", "caller must be {session_uuid, session_name}")
    try:
        return BoardCaller.model_validate(raw)
    except ValidationError as exc:
        raise BoardError("invalid_caller", f"invalid caller: {exc.errors()[0]['msg']}") from exc


def _hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def _secret_matches(stored: str | None, presented: str | None) -> bool:
    if not stored or not presented:
        return False
    return hmac.compare_digest(stored.encode(), _hash_secret(presented).encode())


#: Stored in place of a hash once a proof rebind replaced the session: never equals
#: a sha256 hex digest, so the replaced uuid cannot authenticate again.
_REVOKED_HASH = "revoked"


def _secret_required() -> bool:
    """BOARD_REQUIRE_SECRET truthy: rows without a secret hash are refused too."""
    return os.environ.get("BOARD_REQUIRE_SECRET", "").strip().lower() in ("1", "true", "yes")


def _addresses(raw: Any) -> list[BoardAddress]:
    if not isinstance(raw, list):
        raise BoardError("invalid_params", "invitees must be a list of {name, ref?}")
    return [BoardAddress.model_validate(item) for item in raw]


def _to_addresses(kind: str, raw: Any) -> list[BoardAddress] | None:
    """Validate the handoff `to` list shape; None for every other kind."""
    if kind != "handoff":
        if raw is not None:
            raise BoardError("invalid_params", "to is only allowed on kind=handoff")
        return None
    if not isinstance(raw, list) or not raw:
        raise BoardError("invalid_params", "handoff requires to: a list of {name, ref?}")
    if len(raw) > MAX_TO_ADDRESSES:
        raise BoardError("invalid_params", f"to may name at most {MAX_TO_ADDRESSES} sessions")
    return _addresses(raw)


# Idempotency keys the engine writes for reports start with this control char;
# board_post rejects caller keys that do, so a report never replays a post.
_INTERNAL_KEY = "\x1f"


def _report_key(sub_id: int, key: str | None) -> str | None:
    return None if key is None else f"{_INTERNAL_KEY}report:{sub_id}:{key}"


def _refs(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise BoardError("invalid_refs", "refs must be a list of {type, value}")
    try:
        return [BoardRef.model_validate(item).model_dump() for item in raw]
    except ValidationError as exc:
        raise BoardError("invalid_refs", f"invalid refs: {exc.errors()[0]['msg']}") from exc


def _short(uuid: str | None) -> str:
    return (uuid or "?")[:8]


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(limit - 1, 0)] + "…"


def _address(name: str | None, ref: str | None) -> BoardAddress:
    return BoardAddress(name=name or "?", ref=ref)


def _label(addr: BoardAddress) -> str:
    return f"{addr.name} [{addr.ref}]" if addr.ref else addr.name


def _fit(prefix: str, quoted: str | None, suffix: str) -> str:
    """Join prefix + "quoted" + suffix within 160 chars by shortening the quote."""
    if quoted is None:
        return _clip(prefix + suffix, DIGEST_LINE_MAX_CHARS)
    room = DIGEST_LINE_MAX_CHARS - len(prefix) - len(suffix) - 2
    return _clip(f'{prefix}"{_clip(quoted, max(room, 0))}"{suffix}', DIGEST_LINE_MAX_CHARS)


def _days(delta: timedelta) -> int:
    return max(int(delta.total_seconds() // 86400), 0)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _push_line(slug: str, contract: str, kind: str, summary: str, unread: int) -> str:
    if kind == "invite":
        return f"Round-table invite: {slug}, {contract}. Join with /board join {slug}"
    line = f"[board {slug}] {kind}: {summary}"
    return f"{line} (+{unread} unread)" if unread > 0 else line


def _queued_suffix(slug: str, seqs: list[int]) -> str:
    return f" (+{len(seqs)} queued: seq {', '.join(str(s) for s in seqs)}; /board read {slug})"


def _json_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return value if isinstance(value, list) else []


def _addressed_ids(to_addresses: Any) -> set[int]:
    """Member ids a handoff's `to` list names (the history as posted, never rewritten)."""
    out: set[int] = set()
    for addr in _json_list(to_addresses):
        member_id = addr.get("member_id") if isinstance(addr, dict) else None
        if member_id is not None:
            out.add(int(member_id))
    return out


def _older_claim(claimed_at: Any, mine: datetime) -> bool:
    """True when a stored name claim is strictly older than `mine` (no claim counts).

    Compared as instants in Python, never as stored text: a legacy SQLite value
    without fractional seconds sorts before a new value for the same instant,
    and a tie must never transfer anything.
    """
    at = as_datetime(claimed_at)
    return at is None or at < mine


def _current_claims(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop live name claims that a newer claim by another uuid supersedes.

    Rows all carry one session_name. A row is superseded by a strictly newer
    claim (claimed_at) that does not conflict with it: the same ref, or any
    newer claim when the row itself has no ref. Two different non-null refs
    never supersede each other (the HIGH2 rule of #270), and equal timestamps
    are left for the caller to report as ambiguous. Evaluated at read time, so
    an older claim is live again once the newer uuid renames itself.
    """
    stamped = [(r, as_datetime(r["claimed_at"])) for r in rows]
    kept: list[dict[str, Any]] = []
    for row, at in stamped:
        superseded = any(
            other is not row
            and other_at is not None
            and at is not None
            and other_at > at
            and (row["session_ref"] is None or other["session_ref"] == row["session_ref"])
            for other, other_at in stamped
        )
        if not superseded:
            kept.append(row)
    return kept


class BoardEngine:
    """Implements the board_* tools over a backend exposing ``board_tx()``."""

    def __init__(
        self,
        get_database: Callable[[], Any],
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._get_database = get_database
        # Overridable clock: tests move time instead of rewriting rows.
        self.now: Callable[[], datetime] = now or (lambda: datetime.now(UTC))

    # ----------------------------------------------------------------- plumbing

    def _tx(self) -> Any:
        database = self._get_database()
        if database is None or not hasattr(database, "board_tx"):
            raise RuntimeError("board tools require a database backend (none configured)")
        return database.board_tx()

    async def _touch(self, tx: BoardTx, caller: BoardCaller, now: datetime) -> None:
        """Refresh the caller's registry row to its CURRENT name and ref.

        A uuid has exactly one name. A renamed session (e.g. `--name` on a
        `--continue`d conversation) drops the ref it carried under the old name
        instead of keeping it, and name_seen_at records when this uuid last
        claimed the name (the digest heartbeat only moves last_seen_at).

        Monotonic: a delayed call stamped earlier than the stored claim leaves
        the row alone, so it cannot roll back a rename or a newer claim time.
        """
        seen = now
        seen_sql = (
            f"{tx.greatest}(COALESCE(board_sessions.last_seen_at, excluded.last_seen_at), "
            "excluded.last_seen_at)"
        )
        if tx.text_timestamps:
            seen = await tx.newest(
                "SELECT last_seen_at FROM board_sessions WHERE session_uuid = ?",
                (caller.session_uuid,),
                "last_seen_at",
                now,
            )
            seen_sql = "excluded.last_seen_at"
        await tx.execute(
            "INSERT INTO board_sessions "
            "(session_uuid, session_name, session_ref, project_path, last_seen_at, "
            "name_seen_at) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (session_uuid) DO UPDATE SET "
            "session_ref = CASE WHEN excluded.session_name = board_sessions.session_name "
            "THEN COALESCE(excluded.session_ref, board_sessions.session_ref) "
            "ELSE excluded.session_ref END, "
            "session_name = excluded.session_name, "
            "project_path = COALESCE(excluded.project_path, board_sessions.project_path), "
            f"last_seen_at = {seen_sql}, "
            "name_seen_at = excluded.name_seen_at "
            "WHERE board_sessions.name_seen_at IS NULL "
            "OR board_sessions.name_seen_at <= excluded.name_seen_at",
            caller.session_uuid,
            caller.session_name,
            caller.session_ref,
            caller.project_path,
            seen,
            now,
        )

    async def _sweep(self, tx: BoardTx, now: datetime) -> None:
        """Lazy sweep: owed or queued pushes older than 30 min fall back to the digest.

        Runs in its own transaction (see _session) and, on PG, skips rows another
        transaction holds, so it never waits on a push row; a skipped row is
        swept by a later call.
        """
        await tx.execute(
            "UPDATE board_pushes SET state = 'digest' WHERE id IN (SELECT id FROM board_pushes "
            "WHERE state IN ('owed', 'queued') AND created_at < ?" + tx.skip_locked + ")",
            now - OWED_TO_DIGEST,
        )
        await tx.execute(
            "UPDATE board_pushes SET state = 'digest' WHERE id IN (SELECT id FROM board_pushes "
            "WHERE state = 'bundled' AND bundled_into IN "
            "(SELECT id FROM board_pushes WHERE state = 'digest')" + tx.skip_locked + ")"
        )

    @asynccontextmanager
    async def _session(
        self,
        caller: BoardCaller | None,
        now: datetime,
        *,
        digest_auth: tuple[str, str | None] | None = None,
    ) -> AsyncIterator[BoardTx]:
        """Authenticate, sweep in a short transaction of its own, then open the tool's.

        The sweep used to share the tool's transaction, which on PG held push-row
        locks while the tool waited for board and member rows: the reverse of
        the post path's order, so the two could deadlock.

        An unauthenticated request is refused by a read-only check BEFORE the
        sweep, so it changes no delivery state. The tool's transaction verifies
        again under a row lock, which closes the race with a concurrent register.
        """
        if caller is not None:
            async with self._tx() as auth_tx:
                await self._authed_caller(auth_tx, caller)
        elif digest_auth is not None:
            async with self._tx() as auth_tx:
                await self._verify_secret(auth_tx, *digest_auth)
        async with self._tx() as sweep_tx:
            await self._sweep(sweep_tx, now)
        async with self._tx() as tx:
            if caller is not None:
                await self._authed_caller(tx, caller)
                await self._touch(tx, caller, now)
            yield tx

    async def _verify_secret(
        self, tx: BoardTx, uuid: str, secret: str | None, *, minting: bool = False
    ) -> None:
        """Raise unless `secret` proves the caller owns `uuid` (see _authed_caller).

        The row is read FOR UPDATE (PG): a concurrent register that is minting the
        first secret holds that lock to commit, so a secretless caller waits for it
        and then sees the hash instead of passing on the pre-mint state.
        """
        row = await tx.fetchrow(
            "SELECT secret_hash FROM board_sessions WHERE session_uuid = ?" + tx.board_lock,
            uuid,
        )
        stored = row["secret_hash"] if row else None
        if stored:
            if not _secret_matches(stored, secret):
                raise BoardError("invalid_secret", "invalid or missing session secret")
        elif _secret_required() and not minting:
            raise BoardError("secret_required", "this server requires a session secret")

    async def _authed_caller(
        self, tx: BoardTx, caller: BoardCaller, *, minting: bool = False
    ) -> BoardCaller:
        """Verify the caller's secret inside the transaction.

        A row with a secret_hash needs the matching secret (also for register,
        which then never re-mints). A row without one is accepted as before
        unless BOARD_REQUIRE_SECRET is set; register (minting=True) is exempt
        from that because it is where the secret is issued.
        """
        await self._verify_secret(tx, caller.session_uuid, caller.secret, minting=minting)
        return caller

    async def admin_reset_secret(self, session_uuid: str) -> dict[str, bool]:
        """Operator recovery for a lost secret: clear the hash so register mints anew.

        Deliberately NOT a board tool (no registry entry, no _guard): only
        scripts/board_admin.py calls it.
        """
        async with self._tx() as tx:
            changed = await tx.execute(
                "UPDATE board_sessions SET secret_hash = NULL WHERE session_uuid = ?",
                session_uuid,
            )
        return {"reset": bool(changed)}

    @staticmethod
    async def _mint_secret(tx: BoardTx, uuid: str) -> str | None:
        """Issue a secret if the row has none; None when it already had one.

        The conditional UPDATE is the arbiter: of two concurrent registers only
        the one that changes a row (secret_hash IS NULL) gets a secret back.
        """
        secret = secrets.token_urlsafe(32)
        changed = await tx.execute(
            "UPDATE board_sessions SET secret_hash = ? "
            "WHERE session_uuid = ? AND secret_hash IS NULL",
            _hash_secret(secret),
            uuid,
        )
        return secret if changed else None

    async def _proof_rebind(
        self, tx: BoardTx, c: BoardCaller, *, join_slug: str | None = None
    ) -> tuple[list[str], list[str]]:
        """Take over a previous session's rows when its secret is proven.

        Returns (slugs moved, warnings). No previous_* fields: nothing happens.
        Bad or missing proof: warning only, no move. With proof every board
        membership, owned board, authored post (owed pushes follow the author)
        and invite of previous_session_uuid moves to the caller regardless of
        ref. The old registry row loses its name claim and its secret is revoked
        (an operator reset can clear it), so the replaced session cannot act or
        re-claim the name afterwards.

        The old registry row is locked first, which serializes the rebind with
        any in-flight call of the old session (those hold that row to commit);
        the snapshot of its boards is taken only after that. `join_slug` puts
        the board a join is about to lock into the same ascending lock order.
        """
        old = c.previous_session_uuid
        if old is None and c.previous_secret is None:
            return [], []
        if old == c.session_uuid:
            return [], []
        row = None
        if old is not None:
            row = await tx.fetchrow(
                "SELECT secret_hash FROM board_sessions WHERE session_uuid = ?" + tx.board_lock,
                old,
            )
        if old is None or row is None or not _secret_matches(row["secret_hash"], c.previous_secret):
            return [], ["previous_secret_invalid"]
        member_boards = await tx.fetch(
            "SELECT board_id FROM board_members WHERE session_uuid = ?", old
        )
        owned = await tx.fetch("SELECT id FROM board_boards WHERE owner_uuid = ?", old)
        # Posts can sit on boards the old session no longer belongs to; the
        # author update below must not race a concurrent insert there.
        posted = await tx.fetch(
            "SELECT DISTINCT board_id FROM board_posts WHERE author_uuid = ?", old
        )
        lock_ids = (
            [r["board_id"] for r in member_boards]
            + [r["id"] for r in owned]
            + [r["board_id"] for r in posted]
        )
        if join_slug is not None:
            target = await tx.fetchrow("SELECT id FROM board_boards WHERE slug = ?", join_slug)
            if target is not None:
                lock_ids.append(target["id"])
        await self._lock_boards(tx, lock_ids)
        moved: list[str] = []
        for board_id in sorted({int(r["board_id"]) for r in member_boards}):
            slug = await self._move_membership(tx, board_id, old, c.session_uuid)
            if slug is not None:
                moved.append(slug)
        await tx.execute(
            "UPDATE board_boards SET owner_uuid = ? WHERE owner_uuid = ?", c.session_uuid, old
        )
        await tx.execute(
            "UPDATE board_boards SET created_by_uuid = ? WHERE created_by_uuid = ?",
            c.session_uuid,
            old,
        )
        await tx.execute(
            "UPDATE board_members SET invited_by_uuid = ? WHERE invited_by_uuid = ?",
            c.session_uuid,
            old,
        )
        # An old post whose idempotency key the caller already used would break
        # the (board, author, key) unique constraint: it loses its key (the
        # caller's post keeps answering retries) and still moves to the caller.
        await tx.execute(
            "UPDATE board_posts SET idempotency_key = NULL WHERE author_uuid = ? "
            "AND idempotency_key IS NOT NULL AND EXISTS "
            "(SELECT 1 FROM board_posts q WHERE q.board_id = board_posts.board_id "
            "AND q.author_uuid = ? AND q.idempotency_key = board_posts.idempotency_key)",
            old,
            c.session_uuid,
        )
        await tx.execute(
            "UPDATE board_posts SET author_uuid = ? WHERE author_uuid = ?", c.session_uuid, old
        )
        await tx.execute(
            "UPDATE board_sessions SET name_seen_at = NULL, secret_hash = ? WHERE session_uuid = ?",
            _REVOKED_HASH,
            old,
        )
        return moved, []

    async def _move_membership(self, tx: BoardTx, board_id: int, old: str, new: str) -> str | None:
        """Re-home old's member row on one board; merge into new's own row if any."""
        prior = await self._member(tx, board_id, old, lock=True)
        if prior is None:
            return None
        board = await tx.fetchrow("SELECT slug FROM board_boards WHERE id = ?", board_id)
        rank = {"owner": 3, "member": 2, "invited": 1}
        own = await self._member(tx, board_id, new, lock=True)
        if own is None:
            await tx.execute(
                "UPDATE board_members SET session_uuid = ? WHERE id = ?", new, prior["id"]
            )
        else:
            cursor = max(int(prior["last_read_seq"]), int(own["last_read_seq"]))
            keep, drop = (own, prior) if rank[own["role"]] >= rank[prior["role"]] else (prior, own)
            await self._pushes_to_digest(tx, int(drop["id"]), int(keep["id"]))
            await self._remove_member(tx, int(drop["id"]))
            await tx.execute(
                "UPDATE board_members SET session_uuid = ?, last_read_seq = ? WHERE id = ?",
                new,
                cursor,
                keep["id"],
            )
        return board["slug"] if board else None

    async def _lock_boards(self, tx: BoardTx, board_ids: Any) -> None:
        """PG: take board-row locks in ascending id order (no-op on SQLite)."""
        if not tx.board_lock:
            return
        for board_id in sorted({int(b) for b in board_ids}):
            await tx.fetch("SELECT id FROM board_boards WHERE id = ?" + tx.board_lock, board_id)

    async def _remove_member(self, tx: BoardTx, member_id: int) -> None:
        """Delete a member row and cancel the deliveries still pending for it.

        A cancelled row never keeps bundled_into, so no carrier points at it.
        """
        await tx.execute(
            "UPDATE board_pushes SET state = 'cancelled', bundled_into = NULL "
            "WHERE member_id = ? AND state IN ('owed', 'queued', 'bundled')",
            member_id,
        )
        await tx.execute("DELETE FROM board_members WHERE id = ?", member_id)

    async def _board(self, tx: BoardTx, slug: str, *, lock: bool = False) -> dict[str, Any]:
        """Fetch a board; lock=True takes the PG board-row lock before any validation.

        Every write path locks the board row first (then member rows), so status,
        ownership and membership checks are made on the state the write sees.
        """
        sql = "SELECT * FROM board_boards WHERE slug = ?" + (tx.board_lock if lock else "")
        row = await tx.fetchrow(sql, slug)
        if row is None:
            raise BoardError("unknown_board", f"no board with slug '{slug}'")
        return row

    @staticmethod
    def _open(board: dict[str, Any]) -> None:
        if board["status"] != "open":
            raise BoardError("board_closed", f"board '{board['slug']}' is closed")

    async def _member(
        self, tx: BoardTx, board_id: int, uuid: str, *, lock: bool = False
    ) -> dict[str, Any] | None:
        sql = _MEMBER_SELECT + "WHERE m.board_id = ? AND m.session_uuid = ?"
        return await tx.fetchrow(sql + (tx.for_update if lock else ""), board_id, uuid)

    async def _active_member(self, tx: BoardTx, board: dict[str, Any], uuid: str) -> dict[str, Any]:
        member = await self._member(tx, board["id"], uuid)
        if member is None or member["role"] not in ("owner", "member"):
            raise BoardError("not_member", f"not a member of board '{board['slug']}'")
        return member

    async def _name_of(self, tx: BoardTx, uuid: str | None) -> str:
        if uuid is None:
            return "?"
        row = await tx.fetchrow(
            "SELECT session_name FROM board_sessions WHERE session_uuid = ?", uuid
        )
        return row["session_name"] if row else _short(uuid)

    async def _resolve(
        self, tx: BoardTx, addr: BoardAddress, now: datetime
    ) -> tuple[str | None, str | None]:
        """Address -> (uuid, ref). Unique live claim resolves, none -> (None, None).

        A claim is live when its uuid asserted the name within the live window
        (name_seen_at only; the uuid-only digest heartbeat never counts, and the
        migration that added the column backfilled it once from last_seen_at, so
        there is no read-time fallback a heartbeat could revive). Among live
        claims, see _current_claims: an older claim of the same name+ref by
        another uuid is superseded, so only two different refs stay ambiguous.
        """
        sql = (
            "SELECT session_uuid, session_ref, "
            "name_seen_at AS claimed_at "
            "FROM board_sessions WHERE session_name = ? "
        )
        args: list[Any] = [addr.name]
        if addr.ref:
            sql += "AND session_ref = ? "
            args.append(addr.ref)
        sql += "AND name_seen_at > ?"
        args.append(now - LIVE_SESSION_WINDOW)
        rows = _current_claims(await tx.fetch(sql, *args))
        if len(rows) > 1:
            raise BoardError(
                "ambiguous_address",
                f"{len(rows)} live sessions are named '{addr.name}'; pass ref to disambiguate",
                name=addr.name,
            )
        if rows:
            return rows[0]["session_uuid"], rows[0]["session_ref"]
        return None, None

    async def _unread_count(
        self,
        tx: BoardTx,
        board_id: int,
        after_seq: int,
        before_seq: int | None,
        member_uuid: str | None,
    ) -> int:
        sql = "SELECT COUNT(*) AS n FROM board_posts WHERE board_id = ? AND seq > ?"
        args: list[Any] = [board_id, after_seq]
        if before_seq is not None:
            sql += " AND seq < ?"
            args.append(before_seq)
        if member_uuid is not None:
            sql += " AND author_uuid <> ?"
            args.append(member_uuid)
        row = await tx.fetchrow(sql, *args)
        return int(row["n"]) if row else 0

    # --------------------------------------------------------------- push logic

    async def _claim(self, tx: BoardTx, push_ids: list[int], now: datetime) -> set[int]:
        """Lease owed deliveries to this hand-out; returns the ids actually claimed.

        A row still leased to an earlier hand-out (the post result, a replay or a
        previous board_owed) is skipped, so one delivery has one sender at a time.
        On PG rows another transaction is claiming are skipped, not waited on.
        """
        if not push_ids:
            return set()
        marks = ", ".join("?" for _ in push_ids)
        free = await tx.fetch(
            f"SELECT id FROM board_pushes WHERE id IN ({marks}) AND state = 'owed' "  # noqa: S608
            "AND (leased_until IS NULL OR leased_until <= ?) ORDER BY id" + tx.skip_locked,
            *push_ids,
            now,
        )
        ids = [int(r["id"]) for r in free]
        if ids:
            marks = ", ".join("?" for _ in ids)
            await tx.execute(
                f"UPDATE board_pushes SET leased_until = ? WHERE id IN ({marks})",  # noqa: S608
                now + PUSH_LEASE,
                *ids,
            )
        return set(ids)

    async def _push_targets(
        self,
        tx: BoardTx,
        where: str,
        args: tuple[Any, ...],
        *,
        claim_at: datetime | None = None,
    ) -> list[tuple[dict[str, Any], PushTarget]]:
        """Owed deliveries matching `where`; claim_at leases them and drops leased ones."""
        rows = await tx.fetch(_PUSH_ROWS_SELECT + where + " ORDER BY pu.post_seq, pu.id", *args)
        if claim_at is not None:
            claimed = await self._claim(tx, [int(r["push_id"]) for r in rows], claim_at)
            rows = [r for r in rows if int(r["push_id"]) in claimed]
        out: list[tuple[dict[str, Any], PushTarget]] = []
        for row in rows:
            unread = 0
            if row["kind"] != "invite":
                unread = await self._unread_count(
                    tx, row["board_id"], row["last_read_seq"], row["post_seq"], row["member_uuid"]
                )
            line = _push_line(row["slug"], row["contract"], row["kind"], row["summary"], unread)
            addressed: bool | None = None
            if row["kind"] == "handoff":
                addressed = int(row["ack_id"]) in _addressed_ids(row["to_addresses"])
                if addressed:
                    line = ACTION_PREFIX + line
            bundled = await tx.fetch(
                "SELECT post_seq FROM board_pushes WHERE bundled_into = ? AND state = 'bundled' "
                "ORDER BY post_seq",
                row["push_id"],
            )
            if bundled:
                line += _queued_suffix(row["slug"], [int(b["post_seq"]) for b in bundled])
            target = PushTarget(
                address=_address(row["name"], row["ref"]),
                member_id=row["ack_id"],
                line=line,
                addressed=addressed,
                delivery_key=f"board-push-{row['push_id']}",
            )
            out.append((row, target))
        return out

    async def _eligible(
        self,
        tx: BoardTx,
        board: dict[str, Any],
        kind: str,
        author_uuid: str,
        invite_member_ids: list[int],
    ) -> list[dict[str, Any]]:
        """Receivers a post of this kind may push to, row-locked on PG."""
        if kind == "invite":
            if not invite_member_ids:
                return []
            marks = ", ".join("?" for _ in invite_member_ids)
            sql = _MEMBER_SELECT + f"WHERE m.id IN ({marks}) ORDER BY m.id"  # noqa: S608
            return await tx.fetch(sql + tx.for_update, *invite_member_ids)
        if kind not in PUSHING_KINDS:
            return []
        sql = (
            _MEMBER_SELECT + "WHERE m.board_id = ? AND m.role IN ('owner', 'member') "
            "AND (m.session_uuid IS NULL OR m.session_uuid <> ?) ORDER BY m.id"
        )
        return await tx.fetch(sql + tx.for_update, board["id"], author_uuid)

    async def _insert_post(
        self,
        tx: BoardTx,
        board: dict[str, Any],
        *,
        author_uuid: str,
        kind: str,
        summary: str,
        what_changed: str | None,
        needs_user: bool,
        refs: list[dict[str, Any]],
        idempotency_key: str | None,
        now: datetime,
        invite_member_ids: list[int] | None = None,
        to: list[dict[str, Any]] | None = None,
        silent: bool = False,
        urgent: bool = False,
    ) -> PostResult:
        """Insert a post and apply the push transition table in the same tx.

        Every post path goes through here. On PG the board row is locked first
        (then member rows in _eligible), so posts to one board take their seq
        and commit in the same order and a reader cursor never skips a seq.
        """
        if tx.board_lock:
            await tx.fetch("SELECT id FROM board_boards WHERE id = ?" + tx.board_lock, board["id"])
        inserted = await tx.fetch(
            "INSERT INTO board_posts (board_id, author_uuid, kind, summary, what_changed, "
            "needs_user, needs_user_resolved, refs, to_addresses, idempotency_key, created_at) "
            f"VALUES (?, ?, ?, ?, ?, ?, ?, {tx.json_in}, {tx.json_in}, ?, ?) "
            "ON CONFLICT (board_id, author_uuid, idempotency_key) DO NOTHING RETURNING seq",
            board["id"],
            author_uuid,
            kind,
            summary,
            what_changed,
            needs_user,
            False,
            json.dumps(refs),
            json.dumps(to) if to is not None else None,
            idempotency_key,
            now,
        )
        if not inserted:
            return await self._replay(tx, board, author_uuid, idempotency_key, now)
        seq = int(inserted[0]["seq"])

        queued: list[CoalescedMember] = []
        cutoff = now - PUSH_THROTTLE
        addressed_ids = {a["member_id"] for a in (to or [])}
        receivers = (
            []
            if silent
            else await self._eligible(tx, board, kind, author_uuid, invite_member_ids or [])
        )
        for member in receivers:
            last = as_datetime(member["last_pushed_at"])
            immediate = (
                urgent or kind in URGENT_KINDS or kind == "invite" or member["id"] in addressed_ids
            )
            if not immediate and last is not None and last > cutoff:
                queued.append(
                    CoalescedMember(
                        address=_address(member["name"], member["ref"]),
                        member_id=int(member["id"]),
                        reason="throttled",
                    )
                )
                await tx.execute(
                    "INSERT INTO board_pushes (post_seq, member_id, state, created_at) "
                    "VALUES (?, ?, 'queued', ?)",
                    seq,
                    member["id"],
                    now,
                )
                continue
            # Leased to this post result: a replay or board_owed hands it out
            # again only once the lease has ended.
            created = await tx.fetch(
                "INSERT INTO board_pushes (post_seq, member_id, state, created_at, leased_until) "
                "VALUES (?, ?, 'owed', ?, ?) RETURNING id",
                seq,
                member["id"],
                now,
                now + PUSH_LEASE,
            )
            if kind != "invite":
                await tx.execute(
                    "UPDATE board_pushes SET state = 'bundled', bundled_into = ? "
                    "WHERE member_id = ? AND state = 'queued'",
                    int(created[0]["id"]),
                    member["id"],
                )
            await tx.execute(
                "UPDATE board_members SET last_pushed_at = ?, last_push_id = ? WHERE id = ?",
                now,
                int(created[0]["id"]),
                member["id"],
            )
        owed = await self._push_targets(tx, "pu.post_seq = ?", (seq,))
        return PostResult(
            seq=seq,
            push_to=[t for _, t in owed],
            coalesced_count=len(queued),
            coalesced=sorted(queued, key=lambda m: (m.address.name, m.address.ref or "")),
        )

    async def _replay(
        self,
        tx: BoardTx,
        board: dict[str, Any],
        author_uuid: str,
        key: str | None,
        now: datetime,
    ) -> PostResult:
        """Original result of an idempotent retry; creates no new push rows.

        Only deliveries whose lease has ended are handed out again (and leased
        to this retry); leased_count says how many an earlier hand-out holds.
        """
        post = await tx.fetchrow(
            "SELECT seq FROM board_posts WHERE board_id = ? AND author_uuid = ? "
            "AND idempotency_key = ?",
            board["id"],
            author_uuid,
            key,
        )
        if post is None:  # pragma: no cover - conflict implies the row exists
            raise BoardError("conflict", "post conflicted but the original was not found")
        seq = int(post["seq"])
        owed = await self._push_targets(tx, "pu.post_seq = ?", (seq,), claim_at=now)
        handed = {int(r["push_id"]) for r, _ in owed}
        rows = await tx.fetch(
            "SELECT pu.id AS push_id, pu.state, "
            "COALESCE(pu.origin_member_id, pu.member_id) AS ack_id, "
            f"{_MEMBER_NAME} AS name, {_MEMBER_REF} AS ref "
            "FROM board_pushes pu JOIN board_members m ON m.id = pu.member_id "
            "LEFT JOIN board_sessions s ON s.session_uuid = m.session_uuid "
            "WHERE pu.post_seq = ? AND pu.state IN ('coalesced', 'queued', 'bundled', 'owed') "
            f"ORDER BY {_MEMBER_NAME}, COALESCE({_MEMBER_REF}, ''), pu.id",
            seq,
        )
        throttled = [
            CoalescedMember(
                address=_address(r["name"], r["ref"]),
                member_id=int(r["ack_id"]),
                reason="throttled",
            )
            for r in rows
            if r["state"] != "owed"
        ]
        leased = [
            CoalescedMember(
                address=_address(r["name"], r["ref"]),
                member_id=int(r["ack_id"]),
                reason="leased",
            )
            for r in rows
            if r["state"] == "owed" and int(r["push_id"]) not in handed
        ]
        return PostResult(
            seq=seq,
            push_to=[t for _, t in owed],
            coalesced_count=len(throttled),
            replayed=True,
            leased_count=len(leased),
            coalesced=throttled + leased,
        )

    # -------------------------------------------------------------------- tools

    @_guard
    async def board_register(self, caller: dict[str, Any]) -> dict[str, Any]:
        c = _caller(caller)
        now = self.now()
        async with self._tx() as tx:
            await self._authed_caller(tx, c, minting=True)
            await self._touch(tx, c, now)
            minted = await self._mint_secret(tx, c.session_uuid)
            # Held to commit: an invite of this name either committed before the
            # select below (and is matched) or resolves against this claim.
            await tx.lock_names([c.session_name])
            proof_moved, warnings = await self._proof_rebind(tx, c)
            me = await self._stored_claim(tx, c)
            resolved: list[str] = []
            candidates: list[dict[str, Any]] = []
            if me is not None:
                # Matched on the STORED ref (as rebind is): a call that omits its
                # ref must not leave its invite unresolved.
                ref_sql, ref_args = self._invite_ref_clause(me["session_ref"], "m.invite_ref")
                candidates = await tx.fetch(
                    "SELECT m.id, m.board_id, b.slug FROM board_members m "
                    "JOIN board_boards b ON b.id = m.board_id "
                    "WHERE m.session_uuid IS NULL AND m.invite_name = ?"
                    + ref_sql
                    + " ORDER BY m.board_id, m.id",
                    c.session_name,
                    *ref_args,
                )
            # Boards where an older uuid with this name (no conflicting stored
            # ref, older name claim) still holds a non-owner member row: a /clear
            # or restart gave this session a new uuid, so take those rows over.
            # Owner rows are never moved here (only an explicit board_join or
            # board_transfer_owner moves ownership). Re-checked per board under
            # the locks (_superseded).
            stale: list[dict[str, Any]] = []
            clause = await self._supersede_clause(tx, c)
            if clause is not None:
                found = await tx.fetch(
                    "SELECT m.board_id, b.slug, s.name_seen_at AS claimed_at "
                    "FROM board_members m "
                    "JOIN board_boards b ON b.id = m.board_id "
                    "JOIN board_sessions s ON s.session_uuid = m.session_uuid "
                    "WHERE m.session_uuid <> ? AND s.session_name = ? AND m.role <> 'owner'"
                    + clause[0]
                    + " ORDER BY m.board_id",
                    c.session_uuid,
                    c.session_name,
                    *clause[1],
                )
                for r in found:
                    if _older_claim(r["claimed_at"], clause[2]) and all(
                        s["board_id"] != r["board_id"] for s in stale
                    ):
                        stale.append({"board_id": r["board_id"], "slug": r["slug"]})
            # Lock order: boards, then the invite rows (re-checked under the lock,
            # so two matching sessions cannot both claim one invite).
            await self._lock_boards(
                tx, [r["board_id"] for r in candidates] + [r["board_id"] for r in stale]
            )
            rebound: list[str] = []
            # Boards where the caller already had its own row and the old rows
            # were merged into it (furthest read cursor kept, old pushes cancelled).
            merged: list[str] = []

            def note_merge(slug: str) -> None:
                if slug not in rebound and slug not in merged:
                    merged.append(slug)

            for row in stale:
                own = await self._member(tx, row["board_id"], c.session_uuid, lock=True)
                if await self._rebind_superseded(tx, row["board_id"], c, own) is not None:
                    rebound.append(row["slug"])
                if await self._drop_superseded(tx, row["board_id"], c):
                    note_merge(row["slug"])
            for row in candidates:
                locked = await tx.fetchrow(
                    "SELECT id FROM board_members WHERE id = ? AND session_uuid IS NULL"
                    + tx.board_lock,
                    row["id"],
                )
                if locked is None:
                    continue
                existing = await self._member(tx, row["board_id"], c.session_uuid)
                if existing is None:
                    existing = await self._rebind_superseded(tx, row["board_id"], c, None)
                if existing is not None:
                    await self._remove_member(tx, row["id"])
                else:
                    await tx.execute(
                        "UPDATE board_members SET session_uuid = ? "
                        "WHERE id = ? AND session_uuid IS NULL",
                        c.session_uuid,
                        row["id"],
                    )
                if await self._drop_superseded(tx, row["board_id"], c):
                    note_merge(row["slug"])
                resolved.append(row["slug"])
        result: dict[str, Any] = {
            "status": "success",
            "session_uuid": c.session_uuid,
            "resolved": resolved,
            "rebound": rebound,
            "merged": merged,
        }
        if minted is not None:
            result["secret"] = minted
        if proof_moved:
            result["proof_rebound"] = proof_moved
        if warnings:
            result["warnings"] = warnings
        return result

    @_guard
    async def board_open(
        self,
        caller: dict[str, Any],
        slug: str,
        title: str,
        contract: str,
        invitees: list[dict[str, Any]] | None = None,
        mode: str = "now",
        parent: str | None = None,
    ) -> dict[str, Any]:
        c = _caller(caller)
        if not slug.strip() or not title.strip():
            raise BoardError("invalid_params", "slug and title are required")
        if parent is not None and parent == slug:
            raise BoardError("invalid_params", "a board cannot be its own parent")
        if (err := over_length_error("contract", contract)) is not None:
            return err
        if not contract.strip():
            raise BoardError("invalid_params", "contract is required")
        if mode not in ("now", "later"):
            raise BoardError("invalid_params", "mode must be 'now' or 'later'")
        addrs = _addresses(invitees or [])
        now = self.now()
        async with self._session(c, now) as tx:
            await tx.lock_names([a.name for a in addrs])  # see board_register
            parent_id = None
            if parent is not None:
                parent_board = await self._board(tx, parent, lock=True)
                self._open(parent_board)
                await self._active_member(tx, parent_board, c.session_uuid)
                if parent_board["parent_board_id"] is not None:
                    raise BoardError(
                        "invalid_params",
                        f"'{parent}' is itself a sub-board; sub-boards nest one level only",
                    )
                parent_id = int(parent_board["id"])
            if await tx.fetchrow("SELECT id FROM board_boards WHERE slug = ?", slug):
                raise BoardError("slug_taken", f"a board with slug '{slug}' already exists")
            created = await tx.fetch(
                "INSERT INTO board_boards (slug, title, contract, owner_uuid, status, "
                "created_by_uuid, created_at, parent_board_id) "
                "VALUES (?, ?, ?, ?, 'open', ?, ?, ?) "
                "ON CONFLICT (slug) DO NOTHING RETURNING id",
                slug,
                title,
                contract.strip(),
                c.session_uuid,
                c.session_uuid,
                now,
                parent_id,
            )
            if not created:  # lost a concurrent open on the same slug
                raise BoardError("slug_taken", f"a board with slug '{slug}' already exists")
            board_id = int(created[0]["id"])
            await tx.execute(
                "INSERT INTO board_members (board_id, session_uuid, role, joined_at, "
                "last_read_seq) VALUES (?, ?, 'owner', ?, 0)",
                board_id,
                c.session_uuid,
                now,
            )
            board = await self._board(tx, slug)
            post, skipped = await self._invite(tx, board, c, addrs, mode, now)
        return OpenResult(
            board_id=board_id,
            seq=post.seq if post else None,
            push_to=post.push_to if post else [],
            coalesced_count=post.coalesced_count if post else 0,
            coalesced=post.coalesced if post else [],
            skipped=skipped,
        ).model_dump() | {"status": "success"}

    async def _invite(
        self,
        tx: BoardTx,
        board: dict[str, Any],
        caller: BoardCaller,
        addrs: list[BoardAddress],
        mode: str,
        now: datetime,
    ) -> tuple[PostResult | None, list[BoardAddress]]:
        """Create `invited` rows and ONE invite post (shared by open and invite)."""
        created_ids: list[int] = []
        invited: list[BoardAddress] = []
        skipped: list[BoardAddress] = []
        for addr in addrs:
            uuid, ref = await self._resolve(tx, addr, now)
            if uuid == caller.session_uuid:
                skipped.append(addr)
                continue
            if uuid is not None:
                dup = await self._member(tx, board["id"], uuid)
            else:
                dup = await tx.fetchrow(
                    "SELECT id FROM board_members WHERE board_id = ? AND session_uuid IS NULL "
                    "AND invite_name = ? AND COALESCE(invite_ref, '') = ?",
                    board["id"],
                    addr.name,
                    addr.ref or "",
                )
            if dup is not None:
                skipped.append(addr)
                continue
            row = await tx.fetch(
                "INSERT INTO board_members (board_id, session_uuid, invite_name, invite_ref, "
                "role, invite_mode, invited_by_uuid, last_read_seq) "
                "VALUES (?, ?, ?, ?, 'invited', ?, ?, 0) RETURNING id",
                board["id"],
                uuid,
                addr.name,
                addr.ref or ref,
                mode,
                caller.session_uuid,
            )
            created_ids.append(int(row[0]["id"]))
            invited.append(addr)
        if not invited:
            return None, skipped
        names = [_label(a) for a in invited]
        summary = "Invited: " + ", ".join(names)
        if len(summary) > 100:
            summary = _clip("Invited: " + ", ".join(names[:2]), 88) + f" +{len(names) - 2} more"
            summary = _clip(summary, 100)
        post = await self._insert_post(
            tx,
            board,
            author_uuid=caller.session_uuid,
            kind="invite",
            summary=summary,
            what_changed=f"mode={mode}; invited: " + ", ".join(names),
            needs_user=False,
            refs=[],
            idempotency_key=None,
            now=now,
            invite_member_ids=created_ids if mode == "now" else [],
        )
        return post, skipped

    @_guard
    async def board_invite(
        self,
        caller: dict[str, Any],
        slug: str,
        invitees: list[dict[str, Any]],
        mode: str = "now",
    ) -> dict[str, Any]:
        c = _caller(caller)
        if mode not in ("now", "later"):
            raise BoardError("invalid_params", "mode must be 'now' or 'later'")
        addrs = _addresses(invitees)
        now = self.now()
        async with self._session(c, now) as tx:
            # Before the board lock (lock order); see board_register.
            await tx.lock_names([a.name for a in addrs])
            board = await self._board(tx, slug, lock=True)
            self._open(board)
            await self._active_member(tx, board, c.session_uuid)
            post, skipped = await self._invite(tx, board, c, addrs, mode, now)
        return OpenResult(
            board_id=board["id"],
            seq=post.seq if post else None,
            push_to=post.push_to if post else [],
            coalesced_count=post.coalesced_count if post else 0,
            coalesced=post.coalesced if post else [],
            skipped=skipped,
        ).model_dump() | {"status": "success"}

    @_guard
    async def board_join(self, caller: dict[str, Any], slug: str) -> dict[str, Any]:
        c = _caller(caller)
        now = self.now()
        async with self._session(c, now) as tx:
            _, warnings = await self._proof_rebind(tx, c, join_slug=slug)
            board = await self._board(tx, slug, lock=True)
            self._open(board)
            member = await self._member(tx, board["id"], c.session_uuid)
            if member is None or member["role"] != "owner":
                # A restarted session takes over its old row (same id, cursor, pushes),
                # including the owner row after a /clear.
                rebound = await self._rebind_superseded(
                    tx, board["id"], c, member, include_owner=True
                )
                if rebound is not None:
                    member = rebound
                    # The name is a member now: an unresolved invite of it would
                    # wait for a later same-name register (as register's own
                    # terminal cleanup removes it).
                    await self._remove_unresolved_invites(tx, board["id"], c)
            if member is not None and member["role"] == "invited":
                await tx.execute(
                    "UPDATE board_members SET role = 'member', joined_at = ? WHERE id = ?",
                    now,
                    member["id"],
                )
            elif member is None:
                member = await self._claim_unresolved_invite(tx, board, c, now)
                if member is None:
                    created = await tx.fetch(
                        "INSERT INTO board_members (board_id, session_uuid, role, joined_at, "
                        "last_read_seq) VALUES (?, ?, 'member', ?, 0) RETURNING id",
                        board["id"],
                        c.session_uuid,
                        now,
                    )
                    member = {"id": int(created[0]["id"]), "last_read_seq": 0}
            await self._drop_superseded(tx, board["id"], c)
            result = await self._read(tx, board, member["id"], 20, c.session_uuid)
        if warnings:
            result["warnings"] = warnings
        return result | {"status": "success"}

    async def _superseded(
        self, tx: BoardTx, board_id: int, caller: BoardCaller, *, include_owner: bool = False
    ) -> list[dict[str, Any]]:
        """Other rows this caller verifiably replaces, row-locked on PG.

        A replacement has the caller's name, no conflicting STORED ref and an
        older name claim; see _supersede_clause. The owner row is only returned
        with include_owner (rebind): _drop_superseded deletes what this returns,
        and deleting the owner row would orphan the board.

        On PG the rows are locked first and then re-read by a fresh statement:
        a FOR UPDATE that waited re-checks only the locked member row, not the
        joined registry row, so the claim comparison is repeated under the lock
        and an older registration that got the lock later replaces nothing.
        """
        clause = await self._supersede_clause(tx, caller)
        if clause is None:
            return []
        extra, extra_args, mine = clause
        sql = _MEMBER_SELECT + (
            "WHERE m.board_id = ? AND m.session_uuid IS NOT NULL "
            "AND m.session_uuid <> ? AND s.session_name = ?"
        )
        if not include_owner:
            sql += " AND m.role <> 'owner'"
        sql += extra + " ORDER BY m.id"
        args: list[Any] = [board_id, caller.session_uuid, caller.session_name, *extra_args]
        rows = await tx.fetch(sql + tx.for_update, *args)
        if rows and tx.for_update:
            locked = {int(r["id"]) for r in rows}
            rows = [r for r in await tx.fetch(sql, *args) if int(r["id"]) in locked]
        return [r for r in rows if _older_claim(r["claimed_at"], mine)]

    @staticmethod
    async def _stored_claim(tx: BoardTx, caller: BoardCaller) -> dict[str, Any] | None:
        """The caller's registry row under the name it calls with, else None.

        Identity rules (rebind, invite matching) use this STORED ref, not the
        request's: a call that omits its ref still carries the ref stored for
        its name. None when a newer claim renamed this uuid (see _touch).
        """
        return await tx.fetchrow(
            "SELECT session_ref, name_seen_at FROM board_sessions "
            "WHERE session_uuid = ? AND session_name = ?",
            caller.session_uuid,
            caller.session_name,
        )

    @staticmethod
    def _invite_ref_clause(ref: str | None, column: str) -> tuple[str, list[Any]]:
        """Unresolved invites a claim with this stored ref may take."""
        if ref:
            return f" AND ({column} IS NULL OR {column} = ?)", [ref]
        return f" AND {column} IS NULL", []

    async def _supersede_clause(
        self, tx: BoardTx, caller: BoardCaller
    ) -> tuple[str, list[Any], datetime] | None:
        """SQL (on alias s) selecting registry rows the caller may replace, plus its claim time.

        Compared against the caller's STORED registry row (_stored_claim). With
        a stored ref, the other row's ref must be null or equal; without one,
        only null-ref rows qualify (two different non-null refs are two live
        sessions sharing a name and are never touched). The caller's name claim
        must also be strictly newer than the other uuid's: a tie transfers
        nothing. That comparison is made in Python on the returned instant
        (_older_claim), never on stored text. None when the caller has no claim
        on its name.
        """
        me = await self._stored_claim(tx, caller)
        mine = as_datetime(me["name_seen_at"]) if me is not None else None
        if me is None or mine is None:
            return None
        args: list[Any] = []
        if me["session_ref"] is not None:
            sql = " AND (s.session_ref IS NULL OR s.session_ref = ?)"
            args.append(me["session_ref"])
        else:
            sql = " AND s.session_ref IS NULL"
        return sql, args, mine

    async def _rebind_superseded(
        self,
        tx: BoardTx,
        board_id: int,
        caller: BoardCaller,
        own: dict[str, Any] | None,
        *,
        include_owner: bool = False,
    ) -> dict[str, Any] | None:
        """Move a superseded row to the caller, keeping its member id.

        With include_owner (board_join only: an explicit reclaim of a /clear'd
        owner's board) the owner row is preferred and board_boards.owner_uuid
        follows; board_register never passes it, so it never moves ownership
        (a --continue fork inheriting the owner's name+ref must not take the
        board). Otherwise a member row, then an invite. The caller's own row
        (`own`) is removed first, so the old row's id, read cursor and pending
        pushes carry over; own's unsettled pushes go to the digest beforehand
        (_pushes_to_digest), so the posts behind them still reach the caller as
        unread and are never pushed twice. An own
        owner/member row is only replaced to take over a superseded owner row.
        Returns the caller's member row, or None when nothing was rebound.
        """
        if own is not None and own["role"] == "owner":
            return None
        old = await self._superseded(tx, board_id, caller, include_owner=include_owner)
        owner_row = next((r for r in old if r["role"] == "owner"), None)
        if not old or (owner_row is None and own is not None and own["role"] == "member"):
            return None
        keep = owner_row or next((r for r in old if r["role"] == "member"), old[0])
        cursor = int(keep["last_read_seq"])
        if own is not None:
            cursor = max(cursor, int(own["last_read_seq"]))
            # Deliveries still pending for the caller's own row fall back to
            # the digest (not cancelled, not re-offered) before it is deleted.
            await self._pushes_to_digest(tx, int(own["id"]), int(keep["id"]))
            await self._remove_member(tx, own["id"])
        await tx.execute(
            "UPDATE board_members SET session_uuid = ?, last_read_seq = ? WHERE id = ?",
            caller.session_uuid,
            cursor,
            keep["id"],
        )
        if owner_row is not None:
            await tx.execute(
                "UPDATE board_boards SET owner_uuid = ? WHERE id = ? AND owner_uuid = ?",
                caller.session_uuid,
                board_id,
                owner_row["session_uuid"],
            )
        return await self._member(tx, board_id, caller.session_uuid)

    @staticmethod
    async def _pushes_to_digest(tx: BoardTx, src_id: int, dst_id: int) -> None:
        """Send src's unsettled pushes to the digest and re-home them on dst.

        Every pending row of src (queued, owed, bundled, carrier, leased or not)
        ends in 'digest', the state the 30-min sweep uses: terminal, never
        offered again (board_owed, replay and the post result only hand out
        'owed'), never swept or promoted (the sweep and _flush_queued only read
        owed/queued/bundled), and no input to the throttle or the owner-gone
        check (acks and _OWNER_PUSH_SQL only match owed/sent/failed). The
        post still reaches the session through board_digest while it is unread
        under the surviving row's read cursor. bundled_into is cleared so no
        row points at a carrier. member_id moves to dst (the row src is deleted)
        and origin_member_id keeps the ack key, so a late ack from a hand-out
        still names a real delivery but matches no 'owed' row and changes
        nothing. dst's own pushes and settled rows are not touched, and no
        post's `to` list is rewritten.
        """
        await tx.execute(
            f"UPDATE board_pushes SET state = 'digest', bundled_into = NULL, "
            f"origin_member_id = {_ACK_KEY}, member_id = ? "
            "WHERE member_id = ? AND state IN ('owed', 'queued', 'bundled')",
            dst_id,
            src_id,
        )

    async def _drop_superseded(self, tx: BoardTx, board_id: int, caller: BoardCaller) -> bool:
        """Merge any superseded rows still left into the caller's row; True if any.

        A restarted session re-binds under the same name; the old row would
        otherwise keep receiving pushes nobody reads. Its pending pushes are
        cancelled (as board_leave does), but the caller's row keeps the
        furthest read cursor among them, so nothing already read reappears.
        """
        old = await self._superseded(tx, board_id, caller)
        if not old:
            return False
        own = await self._member(tx, board_id, caller.session_uuid)
        if own is None:
            # Nothing of the caller's to merge into: removing the old rows would
            # delete a membership the caller never received.
            return False
        furthest = max(int(r["last_read_seq"]) for r in old)
        if furthest > int(own["last_read_seq"]):
            await tx.execute(
                "UPDATE board_members SET last_read_seq = ? WHERE id = ?",
                furthest,
                own["id"],
            )
        for row in old:
            await self._remove_member(tx, row["id"])
        return True

    async def _remove_unresolved_invites(
        self, tx: BoardTx, board_id: int, caller: BoardCaller
    ) -> None:
        """Delete this board's unresolved invites the caller's stored claim would match."""
        me = await self._stored_claim(tx, caller)
        if me is None:
            return
        ref_sql, ref_args = self._invite_ref_clause(me["session_ref"], "invite_ref")
        sql = (
            "SELECT id FROM board_members WHERE board_id = ? "
            "AND session_uuid IS NULL AND invite_name = ?" + ref_sql + " ORDER BY id"
        )
        for row in await tx.fetch(sql + tx.board_lock, board_id, caller.session_name, *ref_args):
            await self._remove_member(tx, row["id"])

    async def _claim_unresolved_invite(
        self, tx: BoardTx, board: dict[str, Any], caller: BoardCaller, now: datetime
    ) -> dict[str, Any] | None:
        me = await self._stored_claim(tx, caller)
        if me is None:
            return None
        ref_sql, ref_args = self._invite_ref_clause(me["session_ref"], "invite_ref")
        sql = (
            "SELECT id, last_read_seq FROM board_members WHERE board_id = ? "
            "AND session_uuid IS NULL AND invite_name = ?" + ref_sql + " ORDER BY id"
        )
        row = await tx.fetchrow(sql + tx.board_lock, board["id"], caller.session_name, *ref_args)
        if row is None:
            return None
        await tx.execute(
            "UPDATE board_members SET session_uuid = ?, role = 'member', joined_at = ? "
            "WHERE id = ? AND session_uuid IS NULL",
            caller.session_uuid,
            now,
            row["id"],
        )
        return row

    async def _read(
        self,
        tx: BoardTx,
        board: dict[str, Any],
        member_id: int,
        limit: int,
        uuid: str,
        before_seq: int | None = None,
    ) -> dict[str, Any]:
        """Posts after the member's cursor; advances it monotonically.

        At cursor 0 a board with a brief/report anchor starts at the newest one
        (earlier_before_seq says older posts were skipped). before_seq instead
        pages backwards (oldest-first within the page) and leaves the cursor alone.

        The cursor update is bound to `uuid`: on PG a read by an old uuid that
        waited on a concurrent rebind (board_join) re-checks the row, finds it
        bound to the new uuid and moves nothing.
        """
        member = await tx.fetchrow(
            "SELECT last_read_seq FROM board_members WHERE id = ? AND session_uuid = ?",
            member_id,
            uuid,
        )
        cursor = int(member["last_read_seq"]) if member else 0
        limit = max(1, min(int(limit), READ_LIMIT_MAX))
        earlier: int | None = None
        if before_seq is not None:
            rows = list(
                reversed(
                    await tx.fetch(
                        _READ_POSTS_SELECT + "p.seq < ? ORDER BY p.seq DESC LIMIT ?",
                        board["id"],
                        before_seq,
                        limit + 1,
                    )
                )
            )
            if len(rows) > limit:
                rows = rows[1:]
                earlier = int(rows[0]["seq"])
            more = False
        else:
            floor, anchored = cursor, False
            if cursor == 0:
                anchor = await tx.fetchrow(
                    "SELECT MAX(seq) AS seq FROM board_posts "
                    "WHERE board_id = ? AND kind IN ('brief', 'report')",
                    board["id"],
                )
                if anchor and anchor["seq"] is not None:
                    floor, anchored = int(anchor["seq"]) - 1, True
            rows = await tx.fetch(
                _READ_POSTS_SELECT + "p.seq > ? ORDER BY p.seq LIMIT ?",
                board["id"],
                floor,
                limit + 1,
            )
            more = len(rows) > limit
            rows = rows[:limit]
            if anchored and await tx.fetchrow(
                "SELECT seq FROM board_posts WHERE board_id = ? AND seq <= ? LIMIT 1",
                board["id"],
                floor,
            ):
                earlier = floor + 1
        if rows and before_seq is None:
            await tx.execute(
                "UPDATE board_members SET last_read_seq = ? "
                "WHERE id = ? AND session_uuid = ? AND last_read_seq < ?",
                rows[-1]["seq"],
                member_id,
                uuid,
                rows[-1]["seq"],
            )
        posts = [
            PostView(
                seq=r["seq"],
                kind=r["kind"],
                author=r["author"],
                summary=r["summary"],
                what_changed=r["what_changed"],
                needs_user=bool(r["needs_user"]),
                refs=_json_list(r["refs"]),
                to=_json_list(r["to_addresses"]) if r["to_addresses"] is not None else None,
                created_at=as_iso(r["created_at"]) or "",
            )
            for r in rows
        ]
        owner = await self._name_of(tx, board["owner_uuid"])
        return ReadResult(
            slug=board["slug"],
            contract=board["contract"],
            owner=owner,
            posts=posts,
            more=more,
            earlier_before_seq=earlier,
            sub_boards=await self._open_sub_boards(tx, board["id"]),
        ).model_dump()

    async def _open_sub_boards(self, tx: BoardTx, board_id: int) -> list[dict[str, Any]]:
        rows = await tx.fetch(
            "SELECT b.slug, b.title, b.owner_uuid, "
            "(SELECT s.session_name FROM board_sessions s WHERE s.session_uuid = b.owner_uuid) "
            "AS owner_name FROM board_boards b "
            "WHERE b.parent_board_id = ? AND b.status = 'open' ORDER BY b.id",
            board_id,
        )
        return [
            {
                "slug": r["slug"],
                "title": r["title"],
                "owner": r["owner_name"] or _short(r["owner_uuid"]),
            }
            for r in rows
        ]

    @_guard
    async def board_read(
        self, caller: dict[str, Any], slug: str, limit: int = 20, before_seq: int | None = None
    ) -> dict[str, Any]:
        if before_seq is not None and (type(before_seq) is not int or before_seq < 1):
            raise BoardError("invalid_params", "before_seq must be a positive integer")
        c = _caller(caller)
        now = self.now()
        async with self._session(c, now) as tx:
            board = await self._board(tx, slug)
            # Row-locked on PG: a concurrent rebind of this row to a new uuid
            # either commits first (this read then finds no row) or waits.
            member = await self._member(tx, board["id"], c.session_uuid, lock=True)
            if member is None or member["role"] not in ("owner", "member"):
                raise BoardError("not_member", f"not a member of board '{slug}'")
            result = await self._read(tx, board, member["id"], limit, c.session_uuid, before_seq)
        return result | {"status": "success"}

    @_guard
    async def board_leave(self, caller: dict[str, Any], slug: str) -> dict[str, Any]:
        c = _caller(caller)
        now = self.now()
        async with self._session(c, now) as tx:
            board = await self._board(tx, slug, lock=True)
            member = await self._member(tx, board["id"], c.session_uuid, lock=True)
            if member is None:
                raise BoardError("not_member", f"not a member of board '{slug}'")
            if board["owner_uuid"] == c.session_uuid:
                raise BoardError(
                    "owner_must_transfer",
                    "the owner cannot leave; run board_transfer_owner first",
                )
            await self._remove_member(tx, member["id"])
        return {"status": "success", "left": slug}

    @_guard
    async def board_remove_member(
        self,
        caller: dict[str, Any],
        slug: str,
        member: dict[str, Any] | None = None,
        member_id: int | None = None,
    ) -> dict[str, Any]:
        """Owner-only: remove another member row, exactly as board_leave removes one's own."""
        c = _caller(caller)
        if (member is None) == (member_id is None):
            raise BoardError("invalid_params", "pass exactly one of member or member_id")
        if member_id is not None and type(member_id) is not int:
            raise BoardError("invalid_params", "member_id must be an integer")
        addr = BoardAddress.model_validate(member) if member is not None else None
        now = self.now()
        async with self._session(c, now) as tx:
            board = await self._board(tx, slug, lock=True)
            if board["owner_uuid"] != c.session_uuid:
                raise BoardError("not_owner", "only the board owner may remove members")
            target = await self._removal_target(tx, board, addr, member_id)
            if target["role"] == "owner" or target["session_uuid"] == board["owner_uuid"]:
                raise BoardError(
                    "cannot_remove_owner",
                    "the owner row cannot be removed; run board_transfer_owner first",
                )
            await self._remove_member(tx, int(target["id"]))
        removed = {"member_id": target["id"], "name": target["name"], "ref": target["ref"]}
        return {"status": "success", "removed": removed}

    async def _removal_target(
        self,
        tx: BoardTx,
        board: dict[str, Any],
        addr: BoardAddress | None,
        member_id: int | None,
    ) -> dict[str, Any]:
        """The one member row (any role) named by id or by current name (+ref), row-locked."""
        if addr is None:
            sql = _MEMBER_SELECT + "WHERE m.board_id = ? AND m.id = ?"
            args: list[Any] = [board["id"], member_id]
        else:
            sql = _MEMBER_SELECT + f"WHERE m.board_id = ? AND {_MEMBER_NAME} = ?"
            args = [board["id"], addr.name]
            if addr.ref:
                sql += f" AND {_MEMBER_REF} = ?"
                args.append(addr.ref)
        found = await tx.fetch(sql + " ORDER BY m.id" + tx.for_update, *args)
        what = f"member {member_id}" if addr is None else f"'{_label(addr)}'"
        if not found:
            raise BoardError("not_member", f"{what} is not a member of board '{board['slug']}'")
        if len(found) > 1:
            raise BoardError(
                "ambiguous_address",
                f"{len(found)} member rows match {what}; pass ref or member_id",
                matches=[{"member_id": r["id"], "ref": r["ref"]} for r in found],
            )
        return found[0]

    @_guard
    async def board_post(
        self,
        caller: dict[str, Any],
        slug: str,
        kind: str,
        summary: str,
        what_changed: str | None = None,
        needs_user: bool = False,
        refs: list[dict[str, Any]] | None = None,
        idempotency_key: str | None = None,
        to: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        c = _caller(caller)
        if kind not in BOARD_POST_KINDS:
            raise BoardError(
                "invalid_kind",
                f"kind must be one of {list(BOARD_POST_KINDS)} "
                "(invites and closes have their own tools)",
            )
        summary = summary.strip()
        if not summary:
            raise BoardError("invalid_params", "summary is required")
        if (err := over_length_error("summary", summary)) is not None:
            return err
        if idempotency_key is not None and idempotency_key.startswith(_INTERNAL_KEY):
            raise BoardError("invalid_params", "idempotency_key uses a reserved prefix")
        ref_list = _refs(refs)
        to_addrs = _to_addresses(kind, to)
        now = self.now()
        async with self._session(c, now) as tx:
            if kind == "report":
                result = await self._report(
                    tx,
                    c,
                    slug,
                    summary=summary,
                    what_changed=what_changed,
                    needs_user=bool(needs_user),
                    refs=ref_list,
                    idempotency_key=idempotency_key,
                    now=now,
                )
                return result.model_dump() | {"status": "success"}
            board = await self._board(tx, slug, lock=True)
            if idempotency_key is not None:
                # A retry returns the original before anything is re-validated or
                # re-resolved: the addressees may have left since the first call.
                prior = await tx.fetchrow(
                    "SELECT seq FROM board_posts WHERE board_id = ? AND author_uuid = ? "
                    "AND idempotency_key = ?",
                    board["id"],
                    c.session_uuid,
                    idempotency_key,
                )
                if prior is not None:
                    replay = await self._replay(tx, board, c.session_uuid, idempotency_key, now)
                    out = replay.model_dump() | {"status": "success"}
                    still = await self._member(tx, board["id"], c.session_uuid)
                    if still is None or still["role"] not in ("owner", "member"):
                        # A former member keeps the counts but not the names of
                        # the other members that were queued or leased.
                        out["coalesced"] = []
                    return out
            await self._active_member(tx, board, c.session_uuid)
            self._open(board)
            if kind in ("decided", "brief") and board["owner_uuid"] != c.session_uuid:
                raise BoardError("not_owner", f"only the board owner may post '{kind}'")
            resolved_to = None
            if to_addrs is not None:
                resolved_to = await self._resolve_to(tx, board, c, to_addrs, now)
            result = await self._insert_post(
                tx,
                board,
                author_uuid=c.session_uuid,
                kind=kind,
                summary=summary,
                what_changed=what_changed,
                needs_user=bool(needs_user),
                refs=ref_list,
                idempotency_key=idempotency_key,
                now=now,
                to=resolved_to,
            )
        return result.model_dump() | {"status": "success"}

    async def _report_boards(self, tx: BoardTx, slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """(sub-board, parent) rows, both locked on PG in ascending id order."""
        sub = await self._board(tx, slug)
        parent_id = sub["parent_board_id"]
        if parent_id is None:
            raise BoardError("invalid_params", f"board '{slug}' has no parent to report to")
        await self._lock_boards(tx, [parent_id, sub["id"]])
        sub = await self._board(tx, slug)
        parent = await tx.fetchrow("SELECT * FROM board_boards WHERE id = ?", parent_id)
        if parent is None:  # pragma: no cover - no FK, so a deleted parent is possible in theory
            raise BoardError("unknown_board", f"parent of '{slug}' no longer exists")
        return sub, parent

    async def _check_report(
        self, tx: BoardTx, caller: BoardCaller, sub: dict[str, Any], parent: dict[str, Any]
    ) -> None:
        await self._active_member(tx, sub, caller.session_uuid)
        if sub["owner_uuid"] != caller.session_uuid:
            raise BoardError("not_owner", "only the sub-board owner may report to the parent")
        self._open(sub)
        self._open(parent)
        await self._active_member(tx, parent, caller.session_uuid)

    async def _write_report(
        self,
        tx: BoardTx,
        caller: BoardCaller,
        sub: dict[str, Any],
        parent: dict[str, Any],
        *,
        summary: str,
        what_changed: str | None,
        needs_user: bool,
        refs: list[dict[str, Any]],
        idempotency_key: str | None,
        now: datetime,
        final: bool = False,
    ) -> PostResult:
        """One report on the parent (the push), plus a silent anchor copy on the sub-board."""
        parent_key = _report_key(sub["id"], idempotency_key)
        result = await self._insert_post(
            tx,
            parent,
            author_uuid=caller.session_uuid,
            kind="report",
            summary=summary,
            what_changed=what_changed,
            needs_user=needs_user,
            refs=[*refs, {"type": "board", "value": sub["slug"]}],
            idempotency_key=parent_key,
            now=now,
            urgent=final,
        )
        if not result.replayed:
            await self._insert_post(
                tx,
                sub,
                author_uuid=caller.session_uuid,
                kind="report",
                summary=summary,
                what_changed=what_changed,
                needs_user=False,
                refs=refs,
                idempotency_key=(
                    None if idempotency_key is None else f"{_INTERNAL_KEY}anchor:{idempotency_key}"
                ),
                now=now,
                silent=True,
            )
        return result

    async def _report(
        self,
        tx: BoardTx,
        caller: BoardCaller,
        slug: str,
        *,
        summary: str,
        what_changed: str | None,
        needs_user: bool,
        refs: list[dict[str, Any]],
        idempotency_key: str | None,
        now: datetime,
    ) -> PostResult:
        """board_post kind=report on a sub-board slug (see _write_report)."""
        sub, parent = await self._report_boards(tx, slug)
        parent_key = _report_key(sub["id"], idempotency_key)
        if parent_key is not None:
            prior = await tx.fetchrow(
                "SELECT seq FROM board_posts WHERE board_id = ? AND author_uuid = ? "
                "AND idempotency_key = ?",
                parent["id"],
                caller.session_uuid,
                parent_key,
            )
            if prior is not None:
                still = await self._member(tx, parent["id"], caller.session_uuid)
                if still is None or still["role"] not in ("owner", "member"):
                    # A former parent member gets the original seq only: no
                    # deliveries claimed, no recipient names.
                    return PostResult(seq=int(prior["seq"]), replayed=True)
                return await self._replay(tx, parent, caller.session_uuid, parent_key, now)
        await self._check_report(tx, caller, sub, parent)
        return await self._write_report(
            tx,
            caller,
            sub,
            parent,
            summary=summary,
            what_changed=what_changed,
            needs_user=needs_user,
            refs=refs,
            idempotency_key=idempotency_key,
            now=now,
        )

    async def _member_by_address(
        self, tx: BoardTx, board: dict[str, Any], addr: BoardAddress, now: datetime
    ) -> dict[str, Any]:
        """The one active member whose current name (+ref) matches `addr`.

        Resolved ONLY among the board's member rows (each by its bound uuid's
        registry row), never through the global newest claim: a newer non-member
        session with the same name+ref is not a member. The registry is
        consulted only to tell not_member from unknown_address.
        """
        sql = _MEMBER_SELECT + f"WHERE m.board_id = ? AND {_MEMBER_NAME} = ?"
        args: list[Any] = [board["id"], addr.name]
        if addr.ref:
            sql += f" AND {_MEMBER_REF} = ?"
            args.append(addr.ref)
        found = await tx.fetch(sql + " ORDER BY m.id", *args)
        active = [m for m in found if m["role"] in ("owner", "member")]
        if len(active) > 1:
            raise BoardError(
                "ambiguous_address",
                f"{len(active)} members are named '{addr.name}'; pass ref to disambiguate",
                name=addr.name,
            )
        if not active:
            known = bool(found) or (await self._resolve(tx, addr, now))[0] is not None
            if known:
                raise BoardError("not_member", f"'{_label(addr)}' is not a board member")
            raise BoardError("unknown_address", f"no live session matches '{_label(addr)}'")
        return active[0]

    async def _resolve_to(
        self,
        tx: BoardTx,
        board: dict[str, Any],
        caller: BoardCaller,
        addrs: list[BoardAddress],
        now: datetime,
    ) -> list[dict[str, Any]]:
        """Handoff addressees -> [{name, ref, member_id}]; the author is dropped silently."""
        out: list[dict[str, Any]] = []
        seen: set[int] = set()
        for addr in addrs:
            member = await self._member_by_address(tx, board, addr, now)
            if member["session_uuid"] == caller.session_uuid or member["id"] in seen:
                continue
            seen.add(member["id"])
            out.append({"name": member["name"], "ref": member["ref"], "member_id": member["id"]})
        if not out:
            raise BoardError("invalid_params", "to must name at least one session other than you")
        return out

    @_guard
    async def board_mark_pushed(
        self,
        caller: dict[str, Any],
        seq: int,
        sent: list[int] | None = None,
        failed: list[int] | None = None,
    ) -> dict[str, Any]:
        c = _caller(caller)
        sent_ids = [int(i) for i in (sent or [])]
        failed_ids = [int(i) for i in (failed or [])]
        now = self.now()
        async with self._session(c, now) as tx:
            post = await tx.fetchrow(
                "SELECT author_uuid, board_id FROM board_posts WHERE seq = ?", seq
            )
            if post is None:
                raise BoardError("unknown_post", f"no post with seq {seq}")
            if post["author_uuid"] != c.session_uuid:
                raise BoardError("not_author", "only the post's author may mark pushes")
            # Same lock order as the post path: board, members, then push rows.
            await self._lock_boards(tx, [post["board_id"]])
            touched = sorted(set(sent_ids) | set(failed_ids))
            if touched and tx.board_lock:
                # Acks name ack keys; a push moved by a reclaim lives on another
                # member row now, which is locked too (members before pushes).
                marks = ", ".join("?" for _ in touched)
                current = await tx.fetch(
                    "SELECT DISTINCT member_id FROM board_pushes "  # noqa: S608
                    f"WHERE post_seq = ? AND {_ACK_KEY} IN ({marks})",
                    seq,
                    *touched,
                )
                touched = sorted(set(touched) | {int(r["member_id"]) for r in current})
                marks = ", ".join("?" for _ in touched)
                await tx.fetch(
                    f"SELECT id FROM board_members WHERE id IN ({marks}) "  # noqa: S608
                    "ORDER BY id" + tx.board_lock,
                    *touched,
                )
            n_sent = n_failed = 0
            if sent_ids:
                marks = ", ".join("?" for _ in sent_ids)
                carriers = await self._owed_ids(tx, seq, marks, sent_ids)
                n_sent = await tx.execute(
                    "UPDATE board_pushes SET state = 'sent', sent_at = ? "  # noqa: S608
                    f"WHERE post_seq = ? AND state = 'owed' AND {_ACK_KEY} IN ({marks})",
                    now,
                    seq,
                    *sent_ids,
                )
                await self._resolve_bundled(tx, carriers, "sent", now)
            retired: list[dict[str, Any]] = []
            if failed_ids:
                marks = ", ".join("?" for _ in failed_ids)
                carriers = await self._owed_ids(tx, seq, marks, failed_ids)
                n_failed = await tx.execute(
                    # sent_at records the failure time too (_OWNER_PUSH_AT).
                    "UPDATE board_pushes SET state = 'failed', sent_at = ? "  # noqa: S608
                    f"WHERE post_seq = ? AND state = 'owed' AND {_ACK_KEY} IN ({marks})",
                    now,
                    seq,
                    *failed_ids,
                )
                await self._resolve_bundled(tx, carriers, "failed", now)
                await self._release_throttle(tx, carriers)
                retired = await self._retire_dead(tx, post["board_id"], carriers, c, now)
        return {
            "status": "success",
            "seq": seq,
            "sent": n_sent,
            "failed": n_failed,
            "retired": retired,
        }

    async def _retire_dead(
        self,
        tx: BoardTx,
        board_id: int,
        carriers: list[int],
        caller: BoardCaller,
        now: datetime,
    ) -> list[dict[str, Any]]:
        """Retire the non-owner rows whose just-failed push shows them dead (#277).

        The rows were row-locked by board_mark_pushed (PG) and are re-read here,
        so a row a concurrent ack already retired is skipped. Removal is
        board_leave's (_remove_member).
        """
        if not carriers:
            return []
        marks = ", ".join("?" for _ in carriers)
        failed_rows = await tx.fetch(
            f"SELECT DISTINCT member_id FROM board_pushes WHERE id IN ({marks}) "  # noqa: S608
            "AND state = 'failed' ORDER BY member_id",
            *carriers,
        )
        board = await tx.fetchrow("SELECT owner_uuid FROM board_boards WHERE id = ?", board_id)
        owner_uuid = board["owner_uuid"] if board else None
        retired: list[dict[str, Any]] = []
        for row in failed_rows:
            member = await tx.fetchrow(_MEMBER_SELECT + "WHERE m.id = ?", row["member_id"])
            if member is None or member["role"] == "owner":
                continue
            if member["session_uuid"] in (None, caller.session_uuid, owner_uuid):
                continue
            reason = await self._retire_reason(tx, member, now)
            if reason is None:
                continue
            await self._remove_member(tx, int(member["id"]))
            retired.append(
                {
                    "member_id": member["id"],
                    "name": member["name"],
                    "ref": member["ref"],
                    "reason": reason,
                }
            )
        return retired

    async def _retire_reason(
        self, tx: BoardTx, member: dict[str, Any], now: datetime
    ) -> str | None:
        """'superseded', 'repeated_failure' or None for a member whose push just failed.

        The bound session's registry row is read under a SKIP LOCKED row lock
        (PG): a heartbeat or call of that session holds it while it records a
        sighting, so a row whose session is being seen right now is never
        retired, and the lock never waits (see the module docstring). Once
        taken, no sighting can commit until this transaction does.
        """
        seen = await tx.fetchrow(
            "SELECT last_seen_at FROM board_sessions WHERE session_uuid = ?" + tx.skip_locked,
            member["session_uuid"],
        )
        if seen is None:
            return None
        seen_at = as_datetime(seen["last_seen_at"])
        # The failure just recorded carries sent_at = now.
        if not _seen_since(seen_at, now) and await self._newer_claim(tx, member, seen_at, now):
            return "superseded"
        settled = await tx.fetch(
            f"SELECT pu.state, {_OWNER_PUSH_AT} AS at FROM board_pushes pu "
            "WHERE pu.member_id = ? AND pu.state IN ('sent', 'failed') "
            f"AND pu.bundled_into IS NULL ORDER BY {_OWNER_PUSH_AT} DESC, pu.id DESC LIMIT ?",
            member["id"],
            RETIRE_AFTER_FAILURES,
        )
        if len(settled) < RETIRE_AFTER_FAILURES or any(r["state"] != "failed" for r in settled):
            return None
        stamps = [at for at in (as_datetime(r["at"]) for r in settled) if at is not None]
        earliest = min(stamps, default=None)
        return None if _seen_since(seen_at, earliest) else "repeated_failure"

    @staticmethod
    async def _newer_claim(
        tx: BoardTx, member: dict[str, Any], seen_at: datetime | None, now: datetime
    ) -> bool:
        """Another uuid holds a live claim on the member's name, newer than its last sighting.

        The claimant rows are read under SKIP LOCKED (PG) and held until this
        transaction ends, so a claimant cannot rename between this read and the
        removal; a claimant row locked by a concurrent call is skipped, which
        counts as no claim (the row is then not retired as superseded).
        """
        rows = await tx.fetch(
            "SELECT name_seen_at FROM board_sessions WHERE session_name = ? "
            "AND session_uuid <> ? AND name_seen_at > ?" + tx.skip_locked,
            member["name"],
            member["session_uuid"],
            now - LIVE_SESSION_WINDOW,
        )
        for r in rows:
            claimed = as_datetime(r["name_seen_at"])
            if claimed is not None and (seen_at is None or claimed > seen_at):
                return True
        return False

    @staticmethod
    async def _release_throttle(tx: BoardTx, carriers: list[int]) -> None:
        """A failed carrier delivered nothing, so it gives back its 15-min reservation.

        Only when the reservation is this carrier's own, identified by push id
        (board_members.last_push_id), never by timestamp: a push re-homed here by
        a reclaim (origin_member_id set) never set this row's window.
        A reservation from before last_push_id existed (NULL) falls back to the
        timestamp, for a carrier that was never moved.
        """
        for carrier in carriers:
            row = await tx.fetchrow(
                "SELECT member_id, created_at, origin_member_id FROM board_pushes WHERE id = ?",
                carrier,
            )
            if row is None:  # pragma: no cover - the carrier was just updated
                continue
            sql = "UPDATE board_members SET last_pushed_at = NULL, last_push_id = NULL "
            if row["origin_member_id"] is not None:
                await tx.execute(
                    sql + "WHERE id = ? AND last_push_id = ?", row["member_id"], carrier
                )
                continue
            await tx.execute(
                sql + "WHERE id = ? AND (last_push_id = ? "
                "OR (last_push_id IS NULL AND last_pushed_at = ?))",
                row["member_id"],
                carrier,
                row["created_at"],
            )

    @staticmethod
    async def _owed_ids(tx: BoardTx, seq: int, marks: str, members: list[int]) -> list[int]:
        rows = await tx.fetch(
            "SELECT id FROM board_pushes WHERE post_seq = ? AND state = 'owed' "  # noqa: S608
            f"AND {_ACK_KEY} IN ({marks})",
            seq,
            *members,
        )
        return [int(r["id"]) for r in rows]

    @staticmethod
    async def _resolve_bundled(tx: BoardTx, carriers: list[int], state: str, now: datetime) -> None:
        """Queued rows bundled into a carrying push end in that push's final state."""
        if not carriers:
            return
        marks = ", ".join("?" for _ in carriers)
        await tx.execute(
            "UPDATE board_pushes SET state = ?, sent_at = ? "  # noqa: S608
            f"WHERE state = 'bundled' AND bundled_into IN ({marks})",
            state,
            now if state == "sent" else None,
            *carriers,
        )

    async def _flush_queued(self, tx: BoardTx, author_uuid: str, now: datetime) -> list[int]:
        """Promote queued pushes on the author's posts whose member window has ended.

        Per member: the newest queued row of the author's becomes an owed push that
        bundles the member's other queued rows. Returns the promoted push ids.
        """
        cutoff = now - PUSH_THROTTLE
        candidates = await tx.fetch(
            "SELECT DISTINCT m.board_id AS board_id, m.id AS member_id "
            "FROM board_pushes pu JOIN board_posts po ON po.seq = pu.post_seq "
            "JOIN board_members m ON m.id = pu.member_id "
            "WHERE pu.state = 'queued' AND po.author_uuid = ? "
            "AND (m.last_pushed_at IS NULL OR m.last_pushed_at <= ?) "
            "ORDER BY m.board_id, m.id",
            author_uuid,
            cutoff,
        )
        if not candidates:
            return []
        # Same lock order as the post path (board, members, then push rows); the
        # unlocked candidate scan above is re-checked under the member locks.
        await self._lock_boards(tx, [r["board_id"] for r in candidates])
        member_ids = sorted({int(r["member_id"]) for r in candidates})
        marks = ", ".join("?" for _ in member_ids)
        members = await tx.fetch(
            f"SELECT id, last_pushed_at FROM board_members WHERE id IN ({marks}) "  # noqa: S608
            "ORDER BY id" + tx.board_lock,
            *member_ids,
        )
        promoted: list[int] = []
        for member in members:
            last = as_datetime(member["last_pushed_at"])
            if last is not None and last > cutoff:
                continue  # pushed by another post meanwhile: still inside its window
            row = await tx.fetchrow(
                "SELECT pu.id FROM board_pushes pu JOIN board_posts po ON po.seq = pu.post_seq "
                "WHERE pu.member_id = ? AND pu.state = 'queued' AND po.author_uuid = ? "
                "ORDER BY pu.post_seq DESC LIMIT 1",
                member["id"],
                author_uuid,
            )
            if row is None:
                continue  # promoted or swept meanwhile
            took = await tx.execute(
                "UPDATE board_pushes SET state = 'owed', created_at = ?, leased_until = NULL "
                "WHERE id = ? AND state = 'queued'",
                now,
                row["id"],
            )
            if not took:
                continue
            await tx.execute(
                "UPDATE board_pushes SET state = 'bundled', bundled_into = ? "
                "WHERE member_id = ? AND state = 'queued'",
                row["id"],
                member["id"],
            )
            await tx.execute(
                "UPDATE board_members SET last_pushed_at = ?, last_push_id = ? WHERE id = ?",
                now,
                int(row["id"]),
                member["id"],
            )
            promoted.append(int(row["id"]))
        return promoted

    @_guard
    async def board_owed(self, caller: dict[str, Any]) -> dict[str, Any]:
        c = _caller(caller)
        now = self.now()
        async with self._session(c, now) as tx:
            promoted = await self._flush_queued(tx, c.session_uuid, now)
            where = "po.author_uuid = ? AND (pu.created_at < ?"
            if promoted:
                where += f" OR pu.id IN ({', '.join('?' for _ in promoted)})"
            # Claimed: a delivery handed out here is not handed out again (to this
            # or a concurrent call) until its lease ends.
            targets = await self._push_targets(
                tx,
                where + ")",
                (c.session_uuid, now - OWED_VISIBLE_AFTER, *promoted),
                claim_at=now,
            )
        owed = [
            {
                "seq": row["post_seq"],
                "slug": row["slug"],
                "member_id": target.member_id,
                "address": target.address.model_dump(),
                "line": target.line,
                "delivery_key": target.delivery_key,
            }
            for row, target in targets
        ]
        return {"status": "success", "owed": owed}

    @_guard
    async def board_resolve_needs_user(self, caller: dict[str, Any], seq: int) -> dict[str, Any]:
        c = _caller(caller)
        now = self.now()
        async with self._session(c, now) as tx:
            post = await tx.fetchrow(
                "SELECT p.seq, p.author_uuid, p.needs_user, b.owner_uuid "
                "FROM board_posts p JOIN board_boards b ON b.id = p.board_id WHERE p.seq = ?",
                seq,
            )
            if post is None:
                raise BoardError("unknown_post", f"no post with seq {seq}")
            if c.session_uuid not in (post["owner_uuid"], post["author_uuid"]):
                raise BoardError("not_owner", "only the board owner or the post's author")
            if not post["needs_user"]:
                raise BoardError("not_needs_user", f"post {seq} does not need the user")
            await tx.execute(
                "UPDATE board_posts SET needs_user_resolved = ? WHERE seq = ?", True, seq
            )
        return {"status": "success", "seq": seq, "resolved": True}

    @_guard
    async def board_list(self, caller: dict[str, Any], mine: bool = True) -> dict[str, Any]:
        c = _caller(caller)
        now = self.now()
        async with self._session(c, now) as tx:
            rows = await tx.fetch(
                "SELECT b.slug, b.title, b.contract, b.status, b.owner_uuid, "
                "m.role AS my_role, "
                "(SELECT s.session_name FROM board_sessions s WHERE s.session_uuid = b.owner_uuid) "
                "AS owner_name, "
                "(SELECT COUNT(*) FROM board_posts p WHERE p.board_id = b.id "
                "AND p.seq > COALESCE(m.last_read_seq, 0) AND p.author_uuid <> ?) AS unread, "
                "(SELECT MAX(p.created_at) FROM board_posts p WHERE p.board_id = b.id) "
                "AS last_post_at, "
                "(SELECT pb.slug FROM board_boards pb WHERE pb.id = b.parent_board_id) "
                "AS parent_slug, "
                "(SELECT COUNT(*) FROM board_boards cb WHERE cb.parent_board_id = b.id "
                "AND cb.status = 'open') AS open_subs "
                "FROM board_boards b LEFT JOIN board_members m "
                "ON m.board_id = b.id AND m.session_uuid = ? "
                + ("WHERE m.id IS NOT NULL " if mine else "")
                + "ORDER BY b.id DESC LIMIT ?",
                c.session_uuid,
                c.session_uuid,
                LIST_LIMIT,
            )
        boards = [
            {
                "slug": r["slug"],
                "title": r["title"],
                "contract": r["contract"],
                "status": r["status"],
                "owner": r["owner_name"] or _short(r["owner_uuid"]),
                "my_role": r["my_role"],
                "unread": int(r["unread"]) if r["my_role"] in ("owner", "member") else 0,
                "last_post_at": as_iso(r["last_post_at"]),
                "parent": r["parent_slug"],
                "open_sub_boards": int(r["open_subs"]),
            }
            for r in rows
        ]
        return {"status": "success", "boards": boards}

    async def _owner_gone(
        self, tx: BoardTx, board: dict[str, Any], now: datetime
    ) -> tuple[bool, str]:
        """Same test as the digest (_owner_gone_reason)."""
        seen = await tx.fetchrow(
            "SELECT last_seen_at FROM board_sessions WHERE session_uuid = ?",
            board["owner_uuid"],
        )
        push = await tx.fetchrow(
            _OWNER_PUSH_SQL.format(
                col=f"pu.state AS state, {_OWNER_PUSH_AT} AS at", board="?", owner="?"
            ),
            board["id"],
            board["owner_uuid"],
        )
        why = _owner_gone_reason(
            as_datetime(seen["last_seen_at"]) if seen else None,
            push["state"] if push else None,
            as_datetime(push["at"]) if push else None,
            now,
        )
        return bool(why), why

    @_guard
    async def board_transfer_owner(
        self, caller: dict[str, Any], slug: str, new_owner: dict[str, Any]
    ) -> dict[str, Any]:
        c = _caller(caller)
        target = BoardAddress.model_validate(new_owner)
        now = self.now()
        async with self._session(c, now) as tx:
            board = await self._board(tx, slug, lock=True)
            self._open(board)
            await self._active_member(tx, board, c.session_uuid)
            is_self = target.name == c.session_name and target.ref in (None, c.session_ref)
            if is_self:
                new_uuid: str = c.session_uuid
            else:
                # Among this board's members only (not the global newest claim),
                # and only a member whose own session still claims its name: a
                # name-only address must not hand the board to an expired row.
                found = await self._member_by_address(tx, board, target, now)
                claimed = as_datetime(found["claimed_at"])
                if claimed is None or claimed <= now - LIVE_SESSION_WINDOW:
                    raise BoardError(
                        "stale_member",
                        f"'{_label(target)}' matches a member whose session is no longer live",
                    )
                new_uuid = found["session_uuid"]
            if new_uuid == board["owner_uuid"]:
                raise BoardError("already_owner", "that session already owns the board")
            new_member = await self._member(tx, board["id"], new_uuid)
            if new_member is None or new_member["role"] not in ("owner", "member"):
                raise BoardError("not_member", "the new owner must be a member of the board")
            if board["owner_uuid"] != c.session_uuid:
                if new_uuid != c.session_uuid:
                    raise BoardError("not_owner", "only the owner can hand the board to others")
                gone, why = await self._owner_gone(tx, board, now)
                if not gone:
                    raise BoardError("not_owner", "the owner is still active; ask them to transfer")
            old_name = await self._name_of(tx, board["owner_uuid"])
            new_name = await self._name_of(tx, new_uuid)
            await tx.execute(
                "UPDATE board_members SET role = 'member' WHERE board_id = ? AND session_uuid = ?",
                board["id"],
                board["owner_uuid"],
            )
            await tx.execute(
                "UPDATE board_members SET role = 'owner' WHERE id = ?", new_member["id"]
            )
            await tx.execute(
                "UPDATE board_boards SET owner_uuid = ? WHERE id = ?", new_uuid, board["id"]
            )
            # The incoming owner is the handoff's addressee (urgent push, ACTION
            # prefix) unless they are the caller claiming the board.
            to = None
            if new_uuid != c.session_uuid:
                to = [
                    {
                        "name": new_member["name"],
                        "ref": new_member["ref"],
                        "member_id": new_member["id"],
                    }
                ]
            post = await self._insert_post(
                tx,
                board,
                author_uuid=c.session_uuid,
                kind="handoff",
                summary=_clip(f"Owner: {old_name} -> {new_name}", 100),
                what_changed=None,
                needs_user=False,
                refs=[],
                idempotency_key=None,
                now=now,
                to=to,
            )
        return {
            "status": "success",
            "owner": new_name,
            "seq": post.seq,
            "push_to": [t.model_dump() for t in post.push_to],
            "coalesced_count": post.coalesced_count,
            "coalesced": [m.model_dump() for m in post.coalesced],
        }

    @_guard
    async def board_close(
        self,
        caller: dict[str, Any],
        slug: str,
        summary: str,
        report_to_parent: bool = False,
        what_changed: str | None = None,
        refs: list[dict[str, Any]] | None = None,
        cascade: bool = False,
    ) -> dict[str, Any]:
        c = _caller(caller)
        summary = summary.strip()
        if not summary:
            raise BoardError("invalid_params", "a closing summary is required")
        if (err := over_length_error("summary", summary)) is not None:
            return err
        ref_list = _refs(refs)
        now = self.now()
        async with self._session(c, now) as tx:
            board = await self._board(tx, slug)
            parent_id = board["parent_board_id"]
            if report_to_parent and parent_id is None:
                raise BoardError("invalid_params", f"board '{slug}' has no parent to report to")
            subs = await self._open_sub_rows(tx, board["id"])
            wanted = [board["id"], *(s["id"] for s in subs)]
            await self._lock_boards(tx, wanted + ([parent_id] if report_to_parent else []))
            board = await self._board(tx, slug)
            self._open(board)
            await self._active_member(tx, board, c.session_uuid)
            if board["owner_uuid"] != c.session_uuid:
                raise BoardError("not_owner", "only the board owner may close it")
            # Re-read under the lock: a sub-board opened meanwhile must be seen.
            subs = await self._open_sub_rows(tx, board["id"])
            fresh = {s["id"] for s in subs} - set(wanted)
            if fresh:
                # Opened after the first read: lock it, then re-read so a sub
                # its owner closed meanwhile is not closed (and pushed) twice.
                await self._lock_boards(tx, fresh)
                subs = await self._open_sub_rows(tx, board["id"])
            if subs and not cascade:
                raise BoardError(
                    "open_sub_boards",
                    f"board '{slug}' has open sub-boards; close them or pass cascade=true",
                    sub_boards=[s["slug"] for s in subs],
                )
            report: dict[str, Any] | None = None
            if report_to_parent:
                parent = await tx.fetchrow("SELECT * FROM board_boards WHERE id = ?", parent_id)
                if parent is None:  # pragma: no cover - no FK
                    raise BoardError("unknown_board", f"parent of '{slug}' no longer exists")
                await self._check_report(tx, c, board, parent)
                written = await self._write_report(
                    tx,
                    c,
                    board,
                    parent,
                    summary=summary,
                    what_changed=what_changed,
                    needs_user=False,
                    refs=ref_list,
                    idempotency_key=None,
                    now=now,
                    final=True,
                )
                report = written.model_dump() | {"slug": parent["slug"]}
            cascaded = [await self._close_sub(tx, c, sub, slug, now) for sub in subs]
            post = await self._close_board(tx, c, board, summary, now)
        out = post.model_dump() | {"status": "success"}
        if report is not None:
            out["parent_report"] = report
        if cascade:
            out["cascaded"] = cascaded
        return out

    async def _open_sub_rows(self, tx: BoardTx, board_id: int) -> list[dict[str, Any]]:
        return await tx.fetch(
            "SELECT * FROM board_boards WHERE parent_board_id = ? AND status = 'open' ORDER BY id",
            board_id,
        )

    async def _close_board(
        self, tx: BoardTx, caller: BoardCaller, board: dict[str, Any], reason: str, now: datetime
    ) -> PostResult:
        post = await self._insert_post(
            tx,
            board,
            author_uuid=caller.session_uuid,
            kind="close",
            summary=reason,
            what_changed=None,
            needs_user=False,
            refs=[],
            idempotency_key=None,
            now=now,
        )
        await tx.execute(
            "UPDATE board_boards SET status = 'closed', closed_at = ?, close_reason = ? "
            "WHERE id = ?",
            now,
            reason,
            board["id"],
        )
        return post

    async def _close_sub(
        self, tx: BoardTx, caller: BoardCaller, sub: dict[str, Any], parent_slug: str, now: datetime
    ) -> dict[str, Any]:
        post = await self._close_board(tx, caller, sub, f"parent closed: {parent_slug}", now)
        return post.model_dump() | {"slug": sub["slug"]}

    @_guard
    async def board_status(self) -> dict[str, Any]:
        """User view: open boards, members with unread counts, blockers, needs_user."""
        now = self.now()
        async with self._session(None, now) as tx:
            boards = await tx.fetch(
                "SELECT b.id, b.slug, b.title, b.contract, "
                "(SELECT s.session_name FROM board_sessions s WHERE s.session_uuid = b.owner_uuid) "
                "AS owner_name, b.owner_uuid, "
                "(SELECT pb.slug FROM board_boards pb WHERE pb.id = b.parent_board_id) "
                "AS parent_slug FROM board_boards b WHERE b.status = 'open' "
                "ORDER BY b.id LIMIT ?",
                STATUS_LIMIT,
            )
            subs = await tx.fetch(
                "SELECT c.parent_board_id, c.slug, c.title, c.owner_uuid, "
                "(SELECT s.session_name FROM board_sessions s WHERE s.session_uuid = c.owner_uuid) "
                "AS owner_name FROM board_boards c "
                "WHERE c.status = 'open' AND c.parent_board_id IS NOT NULL ORDER BY c.id"
            )
            members = await tx.fetch(
                f"SELECT m.id, m.board_id, m.role, {_MEMBER_NAME} AS name, "
                f"{_MEMBER_REF} AS ref, m.session_uuid, s.name_seen_at AS claimed_at, "
                "s.project_path AS project_path, "
                "(SELECT COUNT(*) FROM board_posts p WHERE p.board_id = m.board_id "
                "AND p.seq > m.last_read_seq "
                "AND (m.session_uuid IS NULL OR p.author_uuid <> m.session_uuid)) AS unread "
                "FROM board_members m JOIN board_boards b ON b.id = m.board_id "
                "LEFT JOIN board_sessions s ON s.session_uuid = m.session_uuid "
                "WHERE b.status = 'open' ORDER BY m.id"
            )
            post_cols = (
                "SELECT p.seq, b.slug, p.summary, "
                "COALESCE(s.session_name, SUBSTR(p.author_uuid, 1, 8)) AS author, p.created_at "
                "FROM board_posts p JOIN board_boards b ON b.id = p.board_id "
                "LEFT JOIN board_sessions s ON s.session_uuid = p.author_uuid "
                "WHERE b.status = 'open' AND "
            )
            blocked = await tx.fetch(
                post_cols + "p.kind = 'blocked' AND p.seq > COALESCE((SELECT MAX(d.seq) "
                "FROM board_posts d WHERE d.board_id = p.board_id AND d.kind = 'decided'), 0) "
                "ORDER BY p.seq LIMIT ?",
                STATUS_LIMIT,
            )
            needs = await tx.fetch(
                post_cols + "p.needs_user = ? AND p.needs_user_resolved = ? ORDER BY p.seq LIMIT ?",
                True,
                False,
                STATUS_LIMIT,
            )
            total = await tx.fetchrow(
                "SELECT COUNT(*) AS n FROM board_posts p JOIN board_boards b ON b.id = p.board_id "
                "WHERE b.status = 'open' AND p.needs_user = ? AND p.needs_user_resolved = ?",
                True,
                False,
            )

        def post_view(r: dict[str, Any]) -> dict[str, Any]:
            return {
                "seq": r["seq"],
                "slug": r["slug"],
                "summary": r["summary"],
                "author": r["author"],
                "created_at": as_iso(r["created_at"]),
            }

        live_after = now - LIVE_SESSION_WINDOW
        by_board: dict[int, list[dict[str, Any]]] = {}
        for m in members:
            # Live: a joined row whose bound session claimed its name within the
            # window (_resolve's rule); invited and unbound rows are never live.
            joined = m["session_uuid"] is not None and m["role"] in ("owner", "member")
            claimed = as_datetime(m["claimed_at"]) if joined else None
            by_board.setdefault(m["board_id"], []).append(
                {
                    "member_id": m["id"],
                    "name": m["name"],
                    "ref": m["ref"],
                    "role": m["role"],
                    "live": claimed is not None and claimed > live_after,
                    "project_path": m["project_path"],
                    "unread": int(m["unread"]) if m["role"] in ("owner", "member") else 0,
                }
            )
        subs_of: dict[int, list[dict[str, Any]]] = {}
        for sub in subs:
            subs_of.setdefault(sub["parent_board_id"], []).append(
                {
                    "slug": sub["slug"],
                    "title": sub["title"],
                    "owner": sub["owner_name"] or _short(sub["owner_uuid"]),
                }
            )
        return {
            "status": "success",
            "boards": [
                {
                    "slug": b["slug"],
                    "title": b["title"],
                    "contract": b["contract"],
                    "owner": b["owner_name"] or _short(b["owner_uuid"]),
                    "parent": b["parent_slug"],
                    "sub_boards": subs_of.get(b["id"], []),
                    "members": by_board.get(b["id"], []),
                }
                for b in boards
            ],
            "blocked": [post_view(r) for r in blocked],
            "needs_user": [post_view(r) for r in needs],
            "needs_user_open": int(total["n"]) if total else 0,
        }

    # ------------------------------------------------------------------- digest

    @_guard
    async def board_digest(self, session_uuid: str, secret: str | None = None) -> dict[str, Any]:
        """Plain-text digest for one session ('' when there is nothing to say).

        Runs on every prompt: no cursor is advanced, and the empty path is a
        heartbeat UPDATE, the lazy sweep and two indexed SELECTs.
        """
        if not isinstance(session_uuid, str) or not session_uuid:
            raise BoardError("invalid_params", "session_uuid is required")
        now = self.now()
        async with self._session(None, now, digest_auth=(session_uuid, secret)) as tx:
            await self._verify_secret(tx, session_uuid, secret)
            if tx.text_timestamps:
                seen = await tx.newest(
                    "SELECT last_seen_at FROM board_sessions WHERE session_uuid = ?",
                    (session_uuid,),
                    "last_seen_at",
                    now,
                )
                known = await tx.execute(
                    "UPDATE board_sessions SET last_seen_at = ? WHERE session_uuid = ?",
                    seen,
                    session_uuid,
                )
            else:
                known = await tx.execute(
                    f"UPDATE board_sessions SET last_seen_at = "  # noqa: S608
                    f"{tx.greatest}(COALESCE(last_seen_at, ?), ?) WHERE session_uuid = ?",
                    now,
                    now,
                    session_uuid,
                )
            if not known:
                pending = await tx.fetchrow(
                    "SELECT 1 AS x FROM board_members WHERE session_uuid IS NULL LIMIT 1"
                )
                if pending is None:
                    return {"status": "success", "digest": ""}
                text = f"[round-table] invite pending, run /board register (session {session_uuid})"
                return {"status": "success", "digest": text}
            rows = await tx.fetch(_DIGEST_SQL, *([session_uuid] * _DIGEST_PARAMS))
            owed = await tx.fetch(
                _PUSH_ROWS_SELECT + "po.author_uuid = ? AND pu.created_at < ? "
                "ORDER BY pu.post_seq, pu.id",
                session_uuid,
                now - OWED_VISIBLE_AFTER,
            )
        return {"status": "success", "digest": self._format_digest(rows, owed, now)}

    @staticmethod
    def _format_digest(
        rows: list[dict[str, Any]], owed: list[dict[str, Any]], now: datetime
    ) -> str:
        owed_lines: list[str] = []
        by_post: dict[int, list[str]] = {}
        for r in owed:
            by_post.setdefault(r["post_seq"], []).append(r["name"] or "?")
        for seq, names in by_post.items():
            prefix = f"- you owe pushes for post {seq}: "
            suffix = f" -> /board pushed {seq}"
            owed_lines.append(
                prefix
                + _clip(", ".join(names), DIGEST_LINE_MAX_CHARS - len(prefix) - len(suffix))
                + suffix
            )

        invite_lines: list[str] = []
        unread_rows: list[dict[str, Any]] = []
        gone_lines: list[str] = []
        stale_lines: list[str] = []
        boards_seen: set[str] = set()
        for r in rows:
            if r["role"] == "invited":
                inviter = r["inviter"] or "someone"
                invite_lines.append(
                    _clip(
                        f"- invite: {r['slug']} from {inviter} ({r['invite_mode']}) "
                        f"-> /board join {r['slug']}",
                        DIGEST_LINE_MAX_CHARS,
                    )
                )
                continue
            if int(r["unread"]) > 0:
                unread_rows.append(r)
                boards_seen.add(r["slug"])
            if r.get("board_status", "open") != "open":
                continue  # closed board: only its unread posts are surfaced
            if r["role"] == "member":
                owner = r["owner_name"] or _short(r["owner_uuid"])
                why = _owner_gone_reason(
                    as_datetime(r["owner_seen"]),
                    r["owner_push_state"],
                    as_datetime(r["owner_push_at"]),
                    now,
                )
                if why:
                    gone_lines.append(
                        _clip(
                            f"- {r['slug']}: owner gone ({owner}, {why}) "
                            f"-> /board claim {r['slug']}",
                            DIGEST_LINE_MAX_CHARS,
                        )
                    )
                    boards_seen.add(r["slug"])
            if r["role"] == "owner":
                newest = as_datetime(r["newest"]) or as_datetime(r["board_created"])
                if newest is not None and now - newest > STALE_AFTER:
                    stale_lines.append(
                        _clip(
                            f"- {r['slug']}: stale {_days(now - newest)}d (you own it) "
                            "-> post or /board close",
                            DIGEST_LINE_MAX_CHARS,
                        )
                    )
                    boards_seen.add(r["slug"])

        unread_rows.sort(key=lambda r: (-int(r["hot"] > 0), -int(r["unread"]), r["slug"]))
        unread_lines = [
            _fit(
                f"- {r['slug']}: {r['unread']} unread, last {r['last_kind']} ",
                r["last_summary"],
                f" -> /board read {r['slug']}",
            )
            for r in unread_rows
        ]

        details = owed_lines + invite_lines + unread_lines + gone_lines + stale_lines
        if not details:
            return ""
        parts = []
        if boards_seen:
            parts.append(_plural(len(boards_seen), "board"))
        if invite_lines:
            parts.append(_plural(len(invite_lines), "invite"))
        if owed_lines:
            parts.append(_plural(len(owed_lines), "push") + " owed")
        lines = ["[round-table] " + ", ".join(parts)]
        lines += details[:DIGEST_MAX_DETAIL_LINES]
        extra = len(details) - DIGEST_MAX_DETAIL_LINES
        if extra > 0:
            lines.append(f"+{extra} more -> /board list")
        return "\n".join(lines)


__all__ = ["BoardEngine", "BoardError"]
