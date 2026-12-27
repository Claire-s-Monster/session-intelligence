"""
Database abstraction layer for session persistence.

Uses PostgreSQL for production-grade session management with
connection pooling, concurrent access, and cross-session analytics.

Usage:
    from persistence.base import DatabaseBackend
    from persistence.postgresql import PostgreSQLBackend

    db: DatabaseBackend = PostgreSQLBackend(dsn="postgresql://localhost/session_intelligence")
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

# Default global location for session intelligence data
DEFAULT_DATA_DIR = Path.home() / ".claude" / "session-intelligence"
DEFAULT_POSTGRES_DSN = "postgresql://localhost/session_intelligence"
# SQLite path for testing (SQLite is test-only, not for production)
DEFAULT_SQLITE_PATH = DEFAULT_DATA_DIR / "sessions.db"

# Issue #69: staleness threshold (hours) for 'active' sessions. A session
# that never received an explicit finalize call stays 'active' forever
# unless something reaps it. This single constant backs both the read guard
# (get_active_session_for_project / find_recent_session_by_project) and the
# startup sweep (reap_abandoned_sessions) in both backends, so they can never
# drift apart. Overridable via SESSION_INTELLIGENCE_SESSION_MAX_AGE_HOURS.
DEFAULT_SESSION_MAX_AGE_HOURS = 24


# Issue #244 part 2: maximum number of ancestors followed for a project.
MAX_PROJECT_DEPTH = 5


async def walk_project_ancestors(get_parent: Any, name: str) -> list[str]:
    """Follow parent links from ``name`` via ``get_parent(name) -> str | None``.

    Stops at MAX_PROJECT_DEPTH ancestors, on a missing parent, or when a name
    repeats (a cycle, including a loop back to ``name``).
    """
    seen = {name}
    chain: list[str] = []
    current = name
    while len(chain) < MAX_PROJECT_DEPTH:
        parent = await get_parent(current)
        if not parent or parent in seen:
            break
        chain.append(parent)
        seen.add(parent)
        current = parent
    return chain


def get_session_max_age_hours() -> int:
    """Return the staleness threshold (hours) for 'active' sessions.

    Issue #82: guards and sweeps compare against COALESCE(last_seen_at,
    started_at), so a session that has been heartbeat-updated is judged by
    its most recent activity rather than only its creation time. Rows
    predating the last_seen_at migration fall back to started_at via the
    same COALESCE, so behavior is unaffected until they receive a heartbeat.
    """
    raw = os.environ.get("SESSION_INTELLIGENCE_SESSION_MAX_AGE_HOURS")
    if raw is None:
        return DEFAULT_SESSION_MAX_AGE_HOURS
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_SESSION_MAX_AGE_HOURS


# Issue #70: staleness threshold (hours) for 'running' agent_executions. The
# SubagentStop hook ("agent_stop" phase) is the only signal that transitions
# an execution out of RUNNING (see session_engine.py). If that event never
# arrives -- agent killed, session ends mid-flight, hook fails/times out,
# server restart between start and stop -- the row stays 'running' forever,
# permanently inflating the success_rate denominator (see get_agent_stats).
# Mirrors DEFAULT_SESSION_MAX_AGE_HOURS / get_session_max_age_hours() exactly
# so the two staleness sweeps cannot drift apart in behavior. Overridable via
# SESSION_INTELLIGENCE_EXECUTION_MAX_AGE_HOURS.
DEFAULT_EXECUTION_MAX_AGE_HOURS = 24

# Issue #150: columns editable in place via update_project_learning /
# update_decision. Identity, supersedes, timestamps, project scope and the
# retired_* pair are deliberately absent (retire via set_*_retired).
UPDATABLE_LEARNING_FIELDS = frozenset(
    {"learning_content", "trigger_context", "category", "summary"}
)
UPDATABLE_DECISION_FIELDS = frozenset(
    {"description", "rationale", "category", "impact_level", "summary"}
)


def get_execution_max_age_hours() -> int:
    """Return the staleness threshold (hours) for 'running' agent_executions."""
    raw = os.environ.get("SESSION_INTELLIGENCE_EXECUTION_MAX_AGE_HOURS")
    if raw is None:
        return DEFAULT_EXECUTION_MAX_AGE_HOURS
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_EXECUTION_MAX_AGE_HOURS


def get_default_data_dir() -> Path:
    """Get the default data directory, creating it if needed."""
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_DATA_DIR


def sanitize_dsn(dsn: str) -> str:
    """Remove password from DSN for safe logging.

    Args:
        dsn: Database connection string (e.g., postgresql://user:password@host:5432/db)

    Returns:
        Sanitized DSN with password replaced by '***'

    Examples:
        >>> sanitize_dsn("postgresql://user:secret@localhost:5432/db")
        'postgresql://user:***@localhost:5432/db'
        >>> sanitize_dsn("postgresql://localhost/db")
        'postgresql://localhost/db'
    """
    import re

    # Match pattern: ://user:password@ where password can contain any chars except ://
    # Use greedy match for password to handle @ in password, match until last @ before host
    return re.sub(r"://([^/:]+):(.+)@([^@]+)$", r"://\1:***@\3", dsn)


# Database retry decorator for transient failures
try:
    from tenacity import (
        retry,
        retry_if_exception_type,
        stop_after_attempt,
        wait_exponential,
    )

    # Build list of retryable exceptions
    _retryable_exceptions: list[type[Exception]] = [ConnectionError, TimeoutError, OSError]

    # Add asyncpg-specific exceptions if available
    try:
        import asyncpg

        _retryable_exceptions.extend(
            [
                asyncpg.PostgresConnectionError,
                asyncpg.InterfaceError,
            ]
        )
    except ImportError:
        pass

    db_retry = retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(tuple(_retryable_exceptions)),
        reraise=True,
    )
except ImportError:
    # Fallback: no-op decorator if tenacity not installed
    from collections.abc import Callable
    from functools import wraps
    from typing import TypeVar

    F = TypeVar("F", bound=Callable[..., Any])

    # Fallback signature intentionally differs from tenacity's retry() result type.
    def db_retry(func: F) -> F:  # type: ignore[misc]
        """No-op decorator when tenacity is not available."""

        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            return await func(*args, **kwargs)

        return wrapper  # type: ignore


@runtime_checkable
class DatabaseBackend(Protocol):
    """
    Protocol defining the database interface for session persistence.

    All backends must implement these async methods to support:
    - Session lifecycle (CRUD)
    - Decision tracking
    - Metrics storage
    - Notes management
    - Agent execution logging
    - MCP session mapping
    """

    @property
    def is_connected(self) -> bool:
        """Check if database is connected."""
        ...

    async def initialize(self) -> None:
        """Initialize database connection and apply schema."""
        ...

    async def close(self) -> None:
        """Close database connection."""
        ...

    # Session operations
    async def save_session(self, session_data: dict[str, Any]) -> None:
        """Save or update a session."""
        ...

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get a session by ID."""
        ...

    async def list_successor_session_ids(self, session_id: str, limit: int = 20) -> list[str]:
        """IDs of sessions whose metadata.parent_session is ``session_id`` (issue #284).

        Newest first (started_at DESC, id DESC), at most ``limit``.
        """
        ...

    async def heal_session_project(
        self,
        session_id: str,
        project_path: str,
        project_name: str | None,
        server_cwd: str | None = None,
    ) -> bool:
        """Bind a healable session to a real path (issue #241).

        Updates only a row whose project_path is NULL/''/'_unknown_', or a
        "hook-bound"-tagged row whose path equals ``server_cwd``. The name is
        replaced when ``project_name`` is given and it is '_unbound_'/'unknown'
        or the row was server-cwd-stamped. Returns True if a row changed.
        """
        ...

    async def rebind_session_project(
        self,
        session_id: str,
        new_name: str,
        new_path: str | None,
        old_name: str | None,
        old_path: str | None,
    ) -> dict[str, int]:
        """Move a session to ``new_name`` (and ``new_path`` if given), issue #281.

        One transaction: an explicit UPDATE of the sessions row (the save_session
        upsert guards project_name/project_path), plus the entries of THIS
        session whose own scope equals ``old_name``: decisions and
        session_summaries override columns, and project_learnings sourced from
        the session. A moved row's path changes only when it equals
        ``old_path`` and ``new_path`` is given. Returns rows moved per table.
        """
        ...

    async def transfer_entries(
        self,
        *,
        target_project_name: str,
        target_project_path: str | None = None,
        decision_ids: list[str] | None = None,
        learning_ids: list[str] | None = None,
        notebook_session_ids: list[str] | None = None,
        session_id: str | None = None,
        from_project_name: str | None = None,
        from_project_path: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        dry_run: bool = True,
        max_entries: int = 200,
    ) -> dict[str, Any]:
        """Move entries to another project scope (issue #244 part 1).

        Selectors are combinable; the deduplicated union is moved. Decisions
        and notebooks get per-entry ``project_name``/``project_path`` override
        columns (effective scope is COALESCE(override, session value));
        learnings are updated in place (existing path kept when no target path
        is given). ``session_id`` re-homes the sessions row itself, clears the
        overrides on that session's decisions/notebook and moves learnings
        sourced from it. Superseded and retired rows are included. Runs in one
        transaction; with ``dry_run`` nothing is written. Raises ValueError,
        writing nothing, when more than ``max_entries`` entries match.

        Returns ``{dry_run, counts, entries, not_found}``.
        """
        ...

    async def set_project_parent(
        self, name: str, parent_name: str | None, description: str | None = None
    ) -> dict[str, Any]:
        """Upsert a projects row (issue #244 part 2); parent_name None clears it.

        ``description`` None leaves an existing description untouched.
        """
        ...

    async def get_project(self, name: str) -> dict[str, Any] | None:
        """Return ``{name, parent_name, description, created_at, updated_at}`` or None."""
        ...

    async def get_project_ancestors(self, name: str) -> list[str]:
        """Return [parent, grandparent, ...]; capped at MAX_PROJECT_DEPTH, stops on a cycle."""
        ...

    async def list_project_children(self, name: str) -> list[str]:
        """Return the names of projects whose parent_name is ``name``, sorted."""
        ...

    async def query_sessions(
        self,
        limit: int = 50,
        project_path: str | None = None,
        status: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query sessions with optional filters.

        Ordered by started_at DESC with `id` as a tiebreaker, so paginating by
        `offset` cannot skip or repeat rows that share a timestamp. Paginate by
        increasing offset until fewer than `limit` rows are returned.
        """
        ...

    async def get_active_session_for_project(self, project_path: str) -> dict[str, Any] | None:
        """Get the most recent active session for a project path."""
        ...

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session by ID. Returns True if deleted."""
        ...

    async def reap_abandoned_sessions(self, older_than_hours: int | None = None) -> int:
        """Flip stale 'active' sessions to 'abandoned'. Returns rows affected.

        Distinct from 'completed': an abandoned session never received an
        explicit finalize call, so the status stays honest about that.
        Defaults to get_session_max_age_hours() when older_than_hours is None.
        """
        ...

    async def reap_stale_executions(self, older_than_hours: int | None = None) -> int:
        """Flip stale 'running' agent_executions to 'abandoned'. Returns rows affected.

        Issue #70: reconcile-on-finalize (see session_engine._finalize_session)
        catches executions whose session was explicitly finalized; this sweep
        catches the rest (server restart, crash, etc.) so no execution stays
        'running' forever. Defaults to get_execution_max_age_hours() when
        older_than_hours is None.
        """
        ...

    # Decision operations
    async def save_decision(self, decision_data: dict[str, Any]) -> None:
        """Save a decision."""
        ...

    async def recent_decision_texts(self, project_name: str, limit: int) -> list[tuple[str, str]]:
        """(id, description) of recent live decisions for a project (issue #89)."""
        ...

    async def recent_learning_texts(
        self, project_name: str, category: str, limit: int
    ) -> list[tuple[str, str]]:
        """(id, learning_content) of recent live learnings for project+category (issue #89)."""
        ...

    async def query_decisions_by_category(
        self, category: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Query decisions by category across sessions.

        Ordered by timestamp DESC with `id` as a tiebreaker; paginated like
        query_sessions.
        """
        ...

    async def query_decisions_by_session(
        self, session_id: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Query decisions for a specific session.

        Ordered by timestamp DESC with `id` as a tiebreaker; paginated like
        query_sessions.
        """
        ...

    # Metrics operations
    async def save_metrics(self, metrics_data: dict[str, Any]) -> None:
        """Save metrics snapshot."""
        ...

    async def query_metrics_by_branch(self, branch: str, limit: int = 100) -> list[dict[str, Any]]:
        """Query metrics by branch across sessions."""
        ...

    async def query_metrics_by_session(
        self, session_id: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Query metrics for a specific session.

        Ordered by timestamp DESC with `id` as a tiebreaker; paginated like
        query_sessions.
        """
        ...

    # Notes operations
    async def save_note(self, note_data: dict[str, Any]) -> None:
        """Save a session note."""
        ...

    async def query_notes_by_date(self, date: str, limit: int = 100) -> list[dict[str, Any]]:
        """Query notes by date across sessions."""
        ...

    async def query_notes(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """Query notes across all sessions, ordered by id.

        Unlike query_notes_by_date this does NOT join sessions, so notes whose
        session row is missing (orphans) are still returned. Paginate by
        increasing offset until fewer than `limit` rows are returned.
        """
        ...

    async def query_mcp_sessions(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """Query MCP session mappings, ordered by a stable key. Paginated like query_notes."""
        ...

    # Agent execution operations
    async def save_agent_execution(self, execution_data: dict[str, Any]) -> None:
        """Save agent execution record."""
        ...

    async def persist_batch(
        self,
        sessions: list[dict[str, Any]],
        decisions: list[dict[str, Any]],
        executions: list[dict[str, Any]],
    ) -> None:
        """Write sessions, decisions and executions atomically in one transaction.

        Same statements as save_session/save_decision/save_agent_execution
        (issue #190). On any failure nothing from the batch is committed.
        """
        ...

    async def query_agent_executions(
        self,
        session_id: str | None = None,
        agent_name: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query agent executions with optional filters.

        Ordered by started_at DESC with `id` as a tiebreaker; paginated like
        query_sessions.
        """
        ...

    async def get_agent_stats(self, time_window_hours: int = 168) -> dict[str, Any]:
        """Return per-agent-type usage statistics over the last time_window_hours hours.

        Returns a dict with "total_sessions_scanned" (int) and "agents" (list of
        per-agent-type stat dicts).

        Issue #255: "invocations" counts only terminal executions (status in
        models.session_models.TERMINAL_EXECUTION_STATUSES). 'abandoned' rows
        are excluded entirely, 'indeterminate' rows are reported under
        "indeterminate", and non-terminal rows ('running', 'pending', ...)
        are reported under "in_progress" rather than as invocations.
        """
        ...

    # MCP session operations
    async def save_mcp_session(self, mcp_session_data: dict[str, Any]) -> None:
        """Save MCP session mapping."""
        ...

    async def get_mcp_session(self, mcp_session_id: str) -> dict[str, Any] | None:
        """Get MCP session by ID."""
        ...

    async def update_mcp_session_activity(self, mcp_session_id: str) -> None:
        """Update last activity timestamp for MCP session."""
        ...

    async def link_mcp_to_engine_session(self, mcp_session_id: str, engine_session_id: str) -> None:
        """Link MCP session to engine session."""
        ...

    async def delete_stale_mcp_sessions(self, older_than: timedelta, batch_size: int = 1000) -> int:
        """Delete mcp_sessions rows whose last_activity is older than ``older_than``.

        Issue #174: every hook invocation runs initialize, and nothing else removes
        the rows. Deletes in batches of ``batch_size`` so no long lock is held.
        Returns the total number of rows deleted.
        """
        ...

    # Maintenance operations
    async def vacuum(self) -> None:
        """Optimize database storage."""
        ...

    async def get_statistics(self) -> dict[str, Any]:
        """Get database statistics for monitoring."""
        ...


class BaseDatabaseBackend:
    """
    Base class with shared utilities for database backends.

    Provides common functionality used by both SQLite and PostgreSQL.
    """

    SCHEMA_VERSION = 2  # Bumped for PostgreSQL compatibility

    def __init__(self) -> None:
        self._is_connected = False

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def _serialize_json(self, obj: Any) -> str:
        """Serialize object to JSON string."""
        import json

        if obj is None:
            return "{}"
        if isinstance(obj, str):
            return obj
        return json.dumps(obj, default=str)

    def _deserialize_json(self, json_str: str | dict | list | None) -> dict[str, Any]:
        """Deserialize JSON string to dict.

        Handles both string JSON and already-parsed dicts (from PostgreSQL JSONB).
        """
        import json

        if not json_str:
            return {}
        # Already a dict (PostgreSQL JSONB returns native Python types)
        if isinstance(json_str, dict):
            return json_str
        # Already a list - wrap in dict for consistency
        if isinstance(json_str, list):
            return {"items": json_str}
        try:
            return json.loads(json_str)
        except (json.JSONDecodeError, TypeError):
            return {}

    def _normalize_session_data(self, row: dict[str, Any]) -> dict[str, Any]:
        """Normalize session row to consistent format."""
        return {
            "id": row.get("id"),
            "started": row.get("started_at") or row.get("started"),
            "completed": row.get("ended_at") or row.get("completed"),
            "last_seen_at": row.get("last_seen_at"),
            "project_path": row.get("project_path", ""),
            "project_name": row.get("project_name"),
            "session_name": row.get("session_name"),
            "mode": row.get("mode", "local"),
            "status": row.get("status", "active"),
            "metadata": self._deserialize_json(row.get("metadata")),
            "performance_metrics": self._deserialize_json(row.get("performance_metrics")),
            "health_status": self._deserialize_json(row.get("health_status")),
        }

    def _get_timestamp(self) -> str:
        """Get current timestamp in ISO format (#112: aware UTC, not naive local)."""
        return datetime.now(UTC).isoformat()


def _as_aware_utc(value: datetime) -> datetime:
    """Return ``value`` as an aware UTC datetime (#112).

    Rows written before #112 hold naive local wall-clock time, so a naive value
    is interpreted as local time rather than assumed to be UTC.
    """
    if value.tzinfo is None:
        value = value.astimezone()
    return value.astimezone(UTC)


_PERF_DURATION_KEYS = ("duration_ms", "total_duration_ms", "total_execution_time_ms")


def _parse_timestamp_utc(value: Any) -> datetime | None:
    """Parse a datetime or ISO string to aware UTC; None if unparseable.

    Naive values are local wall-clock time per #112 (see ``_as_aware_utc``).
    """
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return _as_aware_utc(value)


def execution_duration_ms(row: dict[str, Any]) -> float | None:
    """Duration of an agent_executions row in ms (#179).

    Prefers a positive number in the performance blob (duration_ms,
    total_duration_ms, total_execution_time_ms); falls back to
    completed_at - started_at when both parse and completed_at >= started_at;
    otherwise None.
    """
    perf = row.get("performance")
    if isinstance(perf, str):
        try:
            perf = json.loads(perf)
        except ValueError:
            perf = None
    if isinstance(perf, dict):
        for key in _PERF_DURATION_KEYS:
            val = perf.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                return float(val)

    start = _parse_timestamp_utc(row.get("started_at"))
    end = _parse_timestamp_utc(row.get("completed_at"))
    if start is None or end is None or end < start:
        return None
    return (end - start).total_seconds() * 1000.0
