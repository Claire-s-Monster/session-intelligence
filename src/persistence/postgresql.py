"""
PostgreSQL database backend for session persistence.

Optimal for:
- Production environments
- Multi-agent analysis
- Concurrent access from multiple processes
- Real-time notifications via LISTEN/NOTIFY

Requires: asyncpg

Connection string format:
    postgresql://user:password@host:port/database
    postgresql://localhost/session_intelligence
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

try:
    import asyncpg
except ImportError:
    asyncpg = None  # type: ignore

from models.session_models import (
    INTERNAL_AGENT_NAMES,
    TERMINAL_EXECUTION_STATUSES,
    display_agent_key,
    server_cwd,
)

from . import transfer
from .base import (
    DEFAULT_POSTGRES_DSN,
    UPDATABLE_DECISION_FIELDS,
    UPDATABLE_LEARNING_FIELDS,
    BaseDatabaseBackend,
    db_retry,
    execution_duration_ms,
    get_execution_max_age_hours,
    get_session_max_age_hours,
    sanitize_dsn,
    walk_project_ancestors,
)
from .board_store import PG_BOARD_DDL, PgBoardTx, pg_board_schema

logger = logging.getLogger(__name__)

# session_summaries JSON columns. Decoded in exactly one place (#110): every
# summary reader goes through _decode_summary_row, so a column added here is
# decoded on all of them instead of on whichever site remembered it.
_SUMMARY_JSON_FIELDS = ("key_changes", "tags")

# Schema DDL guard (#174). ALTER TABLE takes ACCESS EXCLUSIVE even when the column
# exists, so re-running DDL behind a live query stalls the server. initialize()
# skips all DDL when schema_fingerprint holds the hash of the DDL text below.
DEFAULT_DDL_LOCK_TIMEOUT_MS = 2000
DEFAULT_DDL_MAX_ATTEMPTS = 5
_DDL_BACKOFF_SECONDS = 0.5

_SCHEMA_VERSION_INSERT = """
INSERT INTO schema_version (version)
VALUES ($1)
ON CONFLICT (version) DO NOTHING
"""

_FINGERPRINT_TABLE_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_fingerprint ("
    "fingerprint TEXT PRIMARY KEY, "
    "applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
)
_FINGERPRINT_INSERT = (
    "INSERT INTO schema_fingerprint (fingerprint) VALUES ($1) ON CONFLICT DO NOTHING"
)

# Idempotent migrations and backfills for existing databases, run in order after
# SCHEMA. Both the slow path and the schema fingerprint consume this tuple.
# Takes a transaction-scoped advisory lock before the column check: two
# concurrent migrators would otherwise both see the column missing, and the
# second (its ADD COLUMN IF NOT EXISTS a no-op) would backfill rows an older
# writer inserted with a NULL claim after the first one committed. Under the
# lock the second's check runs on a fresh snapshot and finds the column.
_BOARD_NAME_SEEN_MIGRATION = (
    "DO $$ BEGIN "
    "PERFORM pg_advisory_xact_lock(hashtext('board_sessions.name_seen_at')); "
    "IF NOT EXISTS (SELECT 1 FROM information_schema.columns "
    "WHERE table_schema = current_schema() AND table_name = 'board_sessions' "
    "AND column_name = 'name_seen_at') THEN "
    "ALTER TABLE board_sessions ADD COLUMN IF NOT EXISTS name_seen_at TIMESTAMPTZ; "
    "UPDATE board_sessions SET name_seen_at = last_seen_at WHERE name_seen_at IS NULL; "
    "END IF; END $$"
)

_MIGRATIONS = (
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS session_name TEXT",
    "CREATE INDEX IF NOT EXISTS idx_sessions_session_name "
    "ON sessions(session_name) WHERE session_name IS NOT NULL",
    "ALTER TABLE project_learnings ADD COLUMN IF NOT EXISTS project_name TEXT",
    "CREATE INDEX IF NOT EXISTS idx_learnings_project_name "
    "ON project_learnings(project_name) WHERE project_name IS NOT NULL",
    # Issue #87: supersedes pointer used to retire corrected entries.
    "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS supersedes TEXT",
    "ALTER TABLE project_learnings ADD COLUMN IF NOT EXISTS supersedes TEXT",
    # Issue #82: last_seen_at heartbeat column on sessions and agent_executions,
    # backfilled from the start-time column so existing rows do not become more
    # reap-able than they are today. Every current insert path sets last_seen_at,
    # so only rows predating the column need the backfill (slow path only).
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS last_seen_at TIMESTAMPTZ",
    "UPDATE sessions SET last_seen_at = started_at WHERE last_seen_at IS NULL",
    "ALTER TABLE agent_executions ADD COLUMN IF NOT EXISTS last_seen_at TIMESTAMPTZ",
    "UPDATE agent_executions SET last_seen_at = started_at WHERE last_seen_at IS NULL",
    # Issue #106: caller-authored notebook body, distinct from the regenerated
    # summary_markdown snapshot.
    "ALTER TABLE session_summaries ADD COLUMN IF NOT EXISTS authored_body TEXT",
    # Issue #150: soft-retire columns for decisions and learnings.
    "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS retired_at TIMESTAMPTZ",
    "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS retired_reason TEXT",
    "ALTER TABLE project_learnings ADD COLUMN IF NOT EXISTS retired_at TIMESTAMPTZ",
    "ALTER TABLE project_learnings ADD COLUMN IF NOT EXISTS retired_reason TEXT",
    # Issue #86: optional one-line headline injected at session start.
    "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS summary TEXT",
    "ALTER TABLE project_learnings ADD COLUMN IF NOT EXISTS summary TEXT",
    # Issue #244: per-entry scope override (NULL = follow the session).
    "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS project_name TEXT",
    "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS project_path TEXT",
    "ALTER TABLE session_summaries ADD COLUMN IF NOT EXISTS project_name TEXT",
    "ALTER TABLE session_summaries ADD COLUMN IF NOT EXISTS project_path TEXT",
    # Issue #244 part 2: projects table, also here so a mangled SCHEMA split
    # can never leave existing databases without it.
    "CREATE TABLE IF NOT EXISTS projects ("
    "name TEXT PRIMARY KEY, parent_name TEXT, description TEXT, "
    "created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), "
    "updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())",
    "CREATE INDEX IF NOT EXISTS idx_projects_parent ON projects(parent_name)",
    # Round-table board: tables and indexes, also here so a mangled SCHEMA split
    # can never leave existing databases without them.
    *PG_BOARD_DDL,
    # Board handoff addressees and lossless push bundling, for databases whose
    # board tables predate these columns.
    "ALTER TABLE board_posts ADD COLUMN IF NOT EXISTS to_addresses JSONB",
    "ALTER TABLE board_pushes ADD COLUMN IF NOT EXISTS bundled_into BIGINT",
    # Delivery lease: one hand-out of an owed push at a time.
    "ALTER TABLE board_pushes ADD COLUMN IF NOT EXISTS leased_until TIMESTAMPTZ",
    # Ack key of a push moved by an owner reclaim: the member row it was created for.
    "ALTER TABLE board_pushes ADD COLUMN IF NOT EXISTS origin_member_id BIGINT",
    # The push that set a member's throttle reservation (last_pushed_at): only a
    # failed ack of that push gives the reservation back.
    "ALTER TABLE board_members ADD COLUMN IF NOT EXISTS last_push_id BIGINT",
    # Name claim time: set only by calls that carry the caller's name, never by
    # the uuid-only digest heartbeat, so a stale name cannot stay live. Existing
    # rows are backfilled from last_seen_at ONCE, when the column is added: name
    # resolution never falls back to last_seen_at, so later heartbeats cannot
    # revive an expired claim.
    _BOARD_NAME_SEEN_MIGRATION,
    # Sub-boards: one level, no FK. The index lives here only, after the column
    # exists on databases that predate it.
    "ALTER TABLE board_boards ADD COLUMN IF NOT EXISTS parent_board_id BIGINT",
    "CREATE INDEX IF NOT EXISTS idx_board_boards_parent ON board_boards(parent_board_id)",
    # Caller identity (#280): sha256 hex of the per-session secret.
    "ALTER TABLE board_sessions ADD COLUMN IF NOT EXISTS secret_hash TEXT",
)


class PostgreSQLBackend(BaseDatabaseBackend):
    """PostgreSQL database backend with async support for session persistence."""

    SCHEMA = """
    -- Schema version tracking
    CREATE TABLE IF NOT EXISTS schema_version (
        version INTEGER PRIMARY KEY,
        applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    -- Sessions table
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        started_at TIMESTAMPTZ NOT NULL,
        ended_at TIMESTAMPTZ,
        last_seen_at TIMESTAMPTZ,
        project_path TEXT NOT NULL,
        project_name TEXT,
        session_name TEXT,
        mode TEXT DEFAULT 'local',
        status TEXT DEFAULT 'active',
        metadata JSONB DEFAULT '{}',
        performance_metrics JSONB DEFAULT '{}',
        health_status JSONB DEFAULT '{}'
    );

    CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_path);
    CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status);
    CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);
    CREATE INDEX IF NOT EXISTS idx_sessions_metadata ON sessions USING GIN (metadata);
    CREATE INDEX IF NOT EXISTS idx_sessions_session_name ON sessions(session_name)
        WHERE session_name IS NOT NULL;

    -- Decisions table with category index for filtering
    CREATE TABLE IF NOT EXISTS decisions (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        category TEXT,
        description TEXT NOT NULL,
        rationale TEXT,
        context JSONB DEFAULT '{}',
        impact_level TEXT DEFAULT 'medium',
        artifacts JSONB DEFAULT '[]',
        supersedes TEXT,
        summary TEXT,
        retired_at TIMESTAMPTZ,
        retired_reason TEXT,
        project_name TEXT,
        project_path TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_decisions_session ON decisions(session_id);
    CREATE INDEX IF NOT EXISTS idx_decisions_category ON decisions(category);
    CREATE INDEX IF NOT EXISTS idx_decisions_timestamp ON decisions(timestamp);

    -- Metrics table for time-series data
    CREATE TABLE IF NOT EXISTS metrics (
        id SERIAL PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        branch TEXT,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        coverage REAL,
        complexity REAL,
        test_count INTEGER,
        agents_executed INTEGER,
        execution_time_ms INTEGER,
        custom_metrics JSONB DEFAULT '{}'
    );

    CREATE INDEX IF NOT EXISTS idx_metrics_session ON metrics(session_id);
    CREATE INDEX IF NOT EXISTS idx_metrics_branch ON metrics(branch);
    CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON metrics(timestamp);

    -- Notes table for session notes
    CREATE TABLE IF NOT EXISTS notes (
        id SERIAL PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        date DATE NOT NULL DEFAULT CURRENT_DATE,
        content TEXT NOT NULL,
        tags JSONB DEFAULT '[]'
    );

    CREATE INDEX IF NOT EXISTS idx_notes_session ON notes(session_id);
    CREATE INDEX IF NOT EXISTS idx_notes_date ON notes(date);

    -- File operations tracking
    CREATE TABLE IF NOT EXISTS file_operations (
        id SERIAL PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        operation TEXT NOT NULL,
        file_path TEXT NOT NULL,
        lines_added INTEGER DEFAULT 0,
        lines_removed INTEGER DEFAULT 0,
        summary TEXT,
        tool_name TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_file_ops_session ON file_operations(session_id);

    -- Agent executions table
    CREATE TABLE IF NOT EXISTS agent_executions (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        agent_name TEXT NOT NULL,
        agent_type TEXT,
        started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        completed_at TIMESTAMPTZ,
        last_seen_at TIMESTAMPTZ,
        status TEXT DEFAULT 'running',
        execution_steps JSONB DEFAULT '[]',
        performance JSONB DEFAULT '{}',
        errors JSONB DEFAULT '[]'
    );

    CREATE INDEX IF NOT EXISTS idx_agent_executions_session ON agent_executions(session_id);
    CREATE INDEX IF NOT EXISTS idx_agent_executions_agent ON agent_executions(agent_name);
    CREATE INDEX IF NOT EXISTS idx_agent_executions_status ON agent_executions(status);

    -- MCP session mapping table
    CREATE TABLE IF NOT EXISTS mcp_sessions (
        mcp_session_id TEXT PRIMARY KEY,
        engine_session_id TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_activity TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        client_info JSONB DEFAULT '{}'
    );

    CREATE INDEX IF NOT EXISTS idx_mcp_sessions_engine ON mcp_sessions(engine_session_id);
    CREATE INDEX IF NOT EXISTS idx_mcp_sessions_activity ON mcp_sessions(last_activity);

    -- Analytical views for cross-session analysis
    CREATE OR REPLACE VIEW session_analytics AS
    SELECT
        s.id,
        s.project_path,
        s.project_name,
        s.started_at,
        s.ended_at,
        s.status,
        EXTRACT(EPOCH FROM (COALESCE(s.ended_at, NOW()) - s.started_at)) / 60 as duration_minutes,
        (SELECT COUNT(*) FROM decisions d WHERE d.session_id = s.id) as decision_count,
        (SELECT COUNT(*) FROM agent_executions ae WHERE ae.session_id = s.id) as agent_count,
        (SELECT COUNT(*) FROM metrics m WHERE m.session_id = s.id) as metrics_count
    FROM sessions s;

    CREATE OR REPLACE VIEW agent_performance_summary AS
    SELECT
        agent_name,
        COUNT(*) as total_executions,
        COUNT(CASE WHEN status = 'completed' THEN 1 END) as successful,
        COUNT(CASE WHEN status = 'error' THEN 1 END) as failed,
        AVG(EXTRACT(EPOCH FROM (completed_at - started_at))) as avg_duration_seconds
    FROM agent_executions
    -- Issue #70: 'abandoned' executions never reported a stop event and are
    -- unknown, not failed -- excluded from the denominator entirely so they
    -- cannot silently understate the success rate.
    WHERE completed_at IS NOT NULL AND status != 'abandoned'
    GROUP BY agent_name;

    CREATE OR REPLACE VIEW decision_summary AS
    SELECT
        category,
        impact_level,
        COUNT(*) as count,
        MIN(timestamp) as first_decision,
        MAX(timestamp) as last_decision
    FROM decisions
    GROUP BY category, impact_level;

    -- Session summaries table for narrative session documentation
    CREATE TABLE IF NOT EXISTS session_summaries (
        session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
        title TEXT,
        summary_markdown TEXT,
        authored_body TEXT,
        key_changes JSONB DEFAULT '[]',
        tags JSONB DEFAULT '[]',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        project_name TEXT,
        project_path TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_summaries_created ON session_summaries(created_at);

    -- Project-specific learnings (trial/error history)
    CREATE TABLE IF NOT EXISTS project_learnings (
        id TEXT PRIMARY KEY,
        project_path TEXT NOT NULL,
        project_name TEXT,
        category TEXT NOT NULL,
        trigger_context TEXT,
        learning_content TEXT NOT NULL,
        source_session_id TEXT REFERENCES sessions(id),
        success_count INTEGER DEFAULT 1,
        failure_count INTEGER DEFAULT 0,
        last_used TIMESTAMPTZ,
        promoted_to_universal BOOLEAN DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        supersedes TEXT,
        summary TEXT,
        retired_at TIMESTAMPTZ,
        retired_reason TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_learnings_project ON project_learnings(project_path);
    CREATE INDEX IF NOT EXISTS idx_learnings_project_name ON project_learnings(project_name)
        WHERE project_name IS NOT NULL;
    CREATE INDEX IF NOT EXISTS idx_learnings_category ON project_learnings(category);
    CREATE INDEX IF NOT EXISTS idx_learnings_promoted ON project_learnings(promoted_to_universal);

    -- Error→Solution quick lookup
    CREATE TABLE IF NOT EXISTS error_solutions (
        id TEXT PRIMARY KEY,
        error_pattern TEXT NOT NULL,
        error_hash TEXT,
        error_category TEXT,
        solution_steps JSONB NOT NULL DEFAULT '[]',
        context_requirements JSONB,
        success_rate REAL DEFAULT 1.0,
        usage_count INTEGER DEFAULT 1,
        project_path TEXT,
        source_session_id TEXT REFERENCES sessions(id),
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_used TIMESTAMPTZ
    );

    CREATE INDEX IF NOT EXISTS idx_errors_hash ON error_solutions(error_hash);
    CREATE INDEX IF NOT EXISTS idx_errors_category ON error_solutions(error_category);
    CREATE INDEX IF NOT EXISTS idx_errors_project ON error_solutions(project_path);

    -- AGENTS TABLE (cross-session agent identity and statistics)
    CREATE TABLE IF NOT EXISTS agents (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        agent_type TEXT NOT NULL,
        display_name TEXT,
        description TEXT,
        metadata JSONB DEFAULT '{}',
        capabilities JSONB DEFAULT '[]',
        first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        last_active_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        total_executions INTEGER DEFAULT 0,
        total_decisions INTEGER DEFAULT 0,
        total_learnings INTEGER DEFAULT 0,
        total_notebooks INTEGER DEFAULT 0,
        is_active BOOLEAN DEFAULT TRUE
    );
    CREATE INDEX IF NOT EXISTS idx_agents_name ON agents(name);
    CREATE INDEX IF NOT EXISTS idx_agents_type ON agents(agent_type);

    -- AGENT_DECISIONS TABLE (cross-session decision tracking)
    CREATE TABLE IF NOT EXISTS agent_decisions (
        id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        description TEXT NOT NULL,
        rationale TEXT,
        category TEXT,
        impact_level TEXT DEFAULT 'medium',
        context JSONB DEFAULT '{}',
        artifacts JSONB DEFAULT '[]',
        source_session_id TEXT,
        source_project_path TEXT,
        outcome TEXT,
        outcome_notes TEXT,
        outcome_updated_at TIMESTAMPTZ
    );
    CREATE INDEX IF NOT EXISTS idx_agent_decisions_agent ON agent_decisions(agent_id);
    CREATE INDEX IF NOT EXISTS idx_agent_decisions_category ON agent_decisions(category);
    CREATE INDEX IF NOT EXISTS idx_agent_decisions_timestamp ON agent_decisions(timestamp);

    -- AGENT_LEARNINGS TABLE (cross-session agent learnings)
    CREATE TABLE IF NOT EXISTS agent_learnings (
        id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        category TEXT NOT NULL,
        trigger_context TEXT,
        learning_content TEXT NOT NULL,
        applies_to JSONB DEFAULT '{}',
        success_count INTEGER DEFAULT 1,
        failure_count INTEGER DEFAULT 0,
        last_used_at TIMESTAMPTZ,
        source_session_id TEXT,
        source_project_path TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_agent_learnings_agent ON agent_learnings(agent_id);
    CREATE INDEX IF NOT EXISTS idx_agent_learnings_category ON agent_learnings(category);

    -- AGENT_NOTEBOOKS TABLE (cross-session agent notebooks/summaries)
    CREATE TABLE IF NOT EXISTS agent_notebooks (
        id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
        title TEXT NOT NULL,
        summary_markdown TEXT NOT NULL,
        notebook_type TEXT DEFAULT 'summary',
        tags JSONB DEFAULT '[]',
        key_insights JSONB DEFAULT '[]',
        related_sessions JSONB DEFAULT '[]',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        covers_from TIMESTAMPTZ,
        covers_to TIMESTAMPTZ
    );
    CREATE INDEX IF NOT EXISTS idx_agent_notebooks_agent ON agent_notebooks(agent_id);
    CREATE INDEX IF NOT EXISTS idx_agent_notebooks_type ON agent_notebooks(notebook_type);

    -- PROJECTS TABLE (issue #244, parent/child, parent_name is not an FK)
    CREATE TABLE IF NOT EXISTS projects (
        name TEXT PRIMARY KEY,
        parent_name TEXT,
        description TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS idx_projects_parent ON projects(parent_name);
    """ + pg_board_schema()  # round-table board tables, rendered from one template

    def __init__(
        self,
        dsn: str | None = None,
        *,
        lock_timeout_ms: int = DEFAULT_DDL_LOCK_TIMEOUT_MS,
        ddl_max_attempts: int = DEFAULT_DDL_MAX_ATTEMPTS,
        **kwargs: Any,
    ) -> None:
        """Initialize PostgreSQL backend.

        Args:
            dsn: PostgreSQL connection string. Defaults to postgresql://localhost/session_intelligence.
            lock_timeout_ms: lock_timeout applied to schema DDL (slow path only).
            ddl_max_attempts: attempts at the slow path when a lock is unavailable.
            **kwargs: Additional arguments passed to asyncpg.create_pool().
        """
        super().__init__()

        if asyncpg is None:
            raise ImportError(
                "asyncpg is required for PostgreSQL backend. Install with: pixi add asyncpg"
            )

        self.dsn = dsn or DEFAULT_POSTGRES_DSN
        self._lock_timeout_ms = lock_timeout_ms
        self._ddl_max_attempts = max(1, ddl_max_attempts)
        self._pool_kwargs = kwargs
        self._pool: asyncpg.Pool | None = None

    async def initialize(self) -> None:
        """Initialize database connection pool and apply schema."""
        # Default pool configuration for production use
        # These can be overridden via __init__ kwargs
        pool_defaults = {
            "min_size": 2,  # Minimum connections to maintain
            "max_size": 10,  # Maximum connections allowed
            "timeout": 30,  # Connection acquisition timeout (seconds)
            "command_timeout": 60,  # Command execution timeout (seconds)
        }
        # Merge defaults with user-provided kwargs (user kwargs take precedence)
        pool_config = {**pool_defaults, **self._pool_kwargs}

        self._pool = await asyncpg.create_pool(
            self.dsn,
            **pool_config,
        )

        try:
            async with self._pool.acquire() as conn:
                current = await self._schema_is_current(conn)
            if current:
                logger.info("PostgreSQL schema is current; skipping DDL (fast path)")
            else:
                logger.info("PostgreSQL schema fingerprint not found; applying DDL (slow path)")
                await self._apply_schema_with_retry()
        except BaseException:
            await self.close()
            raise

        self._is_connected = True
        logger.info(f"PostgreSQL database initialized: {sanitize_dsn(self.dsn)}")

    @staticmethod
    async def _schema_is_current(conn: Any) -> bool:
        """Whether the schema_fingerprint table holds this module's fingerprint."""
        if not await conn.fetchval("SELECT to_regclass('schema_fingerprint') IS NOT NULL"):
            return False
        row = await conn.fetchval(
            "SELECT 1 FROM schema_fingerprint WHERE fingerprint = $1", _SCHEMA_FINGERPRINT
        )
        return row is not None

    async def _apply_schema_with_retry(self) -> None:
        """Run the slow path, retrying when a lock cannot be acquired in time."""
        for attempt in range(1, self._ddl_max_attempts + 1):
            try:
                await self._apply_schema()
                return
            except asyncpg.exceptions.LockNotAvailableError as e:
                if attempt >= self._ddl_max_attempts:
                    raise
                logger.warning(
                    f"Schema DDL lock not available (attempt {attempt}/"
                    f"{self._ddl_max_attempts}): {e}; retrying"
                )
                await asyncio.sleep(_DDL_BACKOFF_SECONDS * attempt)

    async def _apply_schema(self) -> None:
        """Apply all DDL statement by statement under lock_timeout (idempotent)."""
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            await conn.execute(f"SET lock_timeout = '{int(self._lock_timeout_ms)}ms'")
            try:
                # Split schema into individual statements for PostgreSQL
                statements = [s.strip() for s in self.SCHEMA.split(";") if s.strip()]
                for statement in statements:
                    try:
                        await conn.execute(statement)
                    except asyncpg.exceptions.LockNotAvailableError:
                        raise
                    except Exception as e:
                        # Ignore "already exists" errors
                        if "already exists" not in str(e).lower():
                            logger.warning(f"Schema statement warning: {e}")

                await conn.execute(_SCHEMA_VERSION_INSERT, self.SCHEMA_VERSION)
                for statement in _MIGRATIONS:
                    await conn.execute(statement)

                # Last step: only a fully applied schema is marked current.
                await conn.execute(_FINGERPRINT_TABLE_DDL)
                await conn.execute(_FINGERPRINT_INSERT, _SCHEMA_FINGERPRINT)
            finally:
                await conn.execute("RESET lock_timeout")

    @asynccontextmanager
    async def board_tx(self) -> AsyncIterator[PgBoardTx]:
        """One transaction on a pooled connection, for the round-table board."""
        pool = self._ensure_connected()
        async with pool.acquire() as conn, conn.transaction():
            yield PgBoardTx(conn)

    async def close(self) -> None:
        """Close database connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None
            self._is_connected = False
            logger.info("PostgreSQL connection pool closed")

    def _ensure_connected(self) -> asyncpg.Pool:
        """Return connection pool or raise if not connected.

        Returns:
            The asyncpg connection pool.

        Raises:
            RuntimeError: If database not initialized.
        """
        if self._pool is None:
            raise RuntimeError("Database not initialized. Call initialize() first.")
        return self._pool

    def _to_jsonb(self, obj: Any) -> Any:
        """Convert object to JSONB-compatible format."""
        if obj is None:
            return None
        if isinstance(obj, str):
            try:
                return json.loads(obj)
            except json.JSONDecodeError:
                return obj
        return obj

    def _from_record(self, record: asyncpg.Record) -> dict[str, Any]:
        """Convert asyncpg Record to dict, parsing JSON strings for JSONB fields."""
        result = dict(record)

        # Parse JSON strings that should be dicts/lists (JSONB fields stored as strings)
        json_fields = [
            "metadata",
            "capabilities",
            "tags",
            "alternatives",
            "applicability",
            "context",
            "decisions_referenced",
            "learnings_referenced",
            "performance_metrics",
            "health_status",
        ]

        for field in json_fields:
            if field in result and isinstance(result[field], str):
                try:
                    result[field] = json.loads(result[field])
                except (json.JSONDecodeError, TypeError):
                    pass  # Keep as string if parsing fails

        return result

    def _decode_summary_row(self, record: asyncpg.Record) -> dict[str, Any]:
        """Convert a session_summaries row, decoding its JSON columns (#110)."""
        row = self._from_record(record)
        for field in _SUMMARY_JSON_FIELDS:
            value = row.get(field)
            if isinstance(value, str):
                row[field] = json.loads(value)
        return row

    # Session operations

    @db_retry
    async def save_session(self, session_data: dict[str, Any]) -> None:
        """Save or update a session."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await self._save_session_on(conn, session_data)

    @db_retry
    async def persist_batch(
        self,
        sessions: list[dict[str, Any]],
        decisions: list[dict[str, Any]],
        executions: list[dict[str, Any]],
    ) -> None:
        """Write sessions, decisions and executions in ONE transaction (issue #190).

        Runs the same statements as save_session/save_decision/
        save_agent_execution on a single connection; any failure rolls the whole
        batch back. pg_notify is delivered on commit.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn, conn.transaction():
            for session_data in sessions:
                await self._save_session_on(conn, session_data)
            for decision_data in decisions:
                await self._save_decision_on(conn, decision_data)
            for execution_data in executions:
                await self._save_agent_execution_on(conn, execution_data)

    async def _save_session_on(self, conn: Any, session_data: dict[str, Any]) -> None:
        """Upsert a session (and notify) on ``conn``; shared by save_session/persist_batch."""
        from datetime import datetime

        started_at = session_data.get("started") or session_data.get("started_at")
        if isinstance(started_at, str):
            started_at = datetime.fromisoformat(started_at.replace("Z", "+00:00"))

        ended_at = session_data.get("completed") or session_data.get("ended_at")
        if isinstance(ended_at, str):
            ended_at = datetime.fromisoformat(ended_at.replace("Z", "+00:00"))

        last_seen_at = session_data.get("last_seen_at") or started_at
        if isinstance(last_seen_at, str):
            last_seen_at = datetime.fromisoformat(last_seen_at.replace("Z", "+00:00"))

        await conn.execute(
            """
            INSERT INTO sessions
            (id, started_at, ended_at, last_seen_at, project_path, project_name,
             session_name, mode, status, metadata, performance_metrics, health_status)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
            ON CONFLICT (id) DO UPDATE SET
                -- Issue #241: a healable path (sentinel/empty, or a hook-bound
                -- row stamped with the server cwd $13) may be replaced by a
                -- real one; any other stored path is never overwritten. The
                -- name follows while the row is unbound or cwd-stamped.
                project_name = CASE
                    WHEN (
                            (sessions.project_name IN ('_unbound_', 'unknown')
                             AND (sessions.project_path IS NULL
                                  OR sessions.project_path IN ('_unknown_', '')))
                            OR (sessions.project_path = $13::text
                                AND sessions.metadata::text LIKE '%"hook-bound"%'
                                AND EXCLUDED.project_path <> $13::text)
                         )
                         AND (EXCLUDED.project_path IS NOT NULL
                              AND EXCLUDED.project_path NOT IN ('_unknown_', ''))
                    THEN EXCLUDED.project_name
                    ELSE sessions.project_name
                END,
                project_path = CASE
                    WHEN (sessions.project_path IS NULL
                          OR sessions.project_path IN ('_unknown_', '')
                          OR (sessions.project_path = $13::text
                              AND sessions.metadata::text LIKE '%"hook-bound"%'
                              AND EXCLUDED.project_path <> $13::text))
                         AND (EXCLUDED.project_path IS NOT NULL
                              AND EXCLUDED.project_path NOT IN ('_unknown_', ''))
                    THEN EXCLUDED.project_path
                    ELSE sessions.project_path
                END,
                ended_at = EXCLUDED.ended_at,
                last_seen_at = EXCLUDED.last_seen_at,
                status = EXCLUDED.status,
                session_name = EXCLUDED.session_name,
                metadata = EXCLUDED.metadata,
                performance_metrics = EXCLUDED.performance_metrics,
                health_status = EXCLUDED.health_status
            """,
            session_data["id"],
            started_at,
            ended_at,
            last_seen_at,
            session_data.get("project_path", ""),
            session_data.get("project_name"),
            session_data.get("session_name"),
            session_data.get("mode", "local"),
            session_data.get("status", "active"),
            json.dumps(session_data.get("metadata", {})),
            json.dumps(session_data.get("performance_metrics", {})),
            json.dumps(session_data.get("health_status", {})),
            server_cwd(),
        )

        # Notify listeners of session change
        await conn.execute(
            "SELECT pg_notify('session_changes', $1)",
            json.dumps({"session_id": session_data["id"], "action": "upsert"}),
        )

    @db_retry
    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get a session by ID."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM sessions WHERE id = $1", session_id)
            if row:
                return self._normalize_session_data(self._from_record(row))
            return None

    @db_retry
    async def list_successor_session_ids(self, session_id: str, limit: int = 20) -> list[str]:
        """IDs of sessions whose metadata.parent_session is ``session_id`` (issue #284)."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id FROM sessions WHERE metadata->>'parent_session' = $1 "
                "ORDER BY started_at DESC, id DESC LIMIT $2",
                session_id,
                limit,
            )
        return [row["id"] for row in rows]

    @db_retry
    async def heal_session_project(
        self,
        session_id: str,
        project_path: str,
        project_name: str | None,
        server_cwd: str | None = None,
    ) -> bool:
        """Bind a healable session to a real path (issue #241)."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            status = await conn.execute(
                """
                UPDATE sessions SET
                    project_name = CASE
                        WHEN $3::text IS NOT NULL
                             AND (project_name IN ('_unbound_', 'unknown')
                                  OR (project_path = $4::text
                                      AND metadata::text LIKE '%"hook-bound"%'))
                        THEN $3 ELSE project_name END,
                    project_path = $2
                WHERE id = $1
                  AND (project_path IS NULL OR project_path IN ('', '_unknown_')
                       OR (project_path = $4::text
                           AND metadata::text LIKE '%"hook-bound"%'))
                """,
                session_id,
                project_path,
                project_name,
                server_cwd,
            )
        return str(status).endswith(" 1")

    @db_retry
    async def rebind_session_project(
        self,
        session_id: str,
        new_name: str,
        new_path: str | None,
        old_name: str | None,
        old_path: str | None,
    ) -> dict[str, int]:
        """Move a session and its old-scope entries to a new project (issue #281).

        Explicit UPDATE: the save_session upsert never overwrites a real stored
        project_path/project_name. One transaction.
        """
        pool = self._ensure_connected()
        counts: dict[str, int] = {}
        async with pool.acquire() as conn, conn.transaction():
            # Lock the row and take the scope the entries were written under from
            # it, so two concurrent rebinds serialize and the second moves the
            # entries the first left, not a stale in-memory old scope.
            current = await conn.fetchrow(
                "SELECT project_name, project_path FROM sessions WHERE id = $1 FOR UPDATE",
                session_id,
            )
            if current is not None:
                old_name, old_path = current["project_name"], current["project_path"]
            await conn.execute(
                "UPDATE sessions SET project_name = $1, "
                "project_path = COALESCE($2::text, project_path) WHERE id = $3",
                new_name,
                new_path,
                session_id,
            )
            for table, session_col in transfer.REBIND_TABLES:
                status = await conn.execute(
                    f"UPDATE {table} SET project_name = $1, "  # noqa: S608 - constant names
                    "project_path = CASE WHEN $2::text IS NOT NULL AND project_path = $3::text "
                    f"THEN $2::text ELSE project_path END WHERE {session_col} = $4 "
                    "AND (project_name = $5 OR (project_name IS NULL "
                    "AND project_path = $3::text))",
                    new_name,
                    new_path,
                    old_path,
                    session_id,
                    old_name,
                )
                counts[table] = int(str(status).rsplit(" ", 1)[-1])
        return counts

    @staticmethod
    def _project_row(row: Any) -> dict[str, Any]:
        out = dict(row)
        for key in ("created_at", "updated_at"):
            if out.get(key) is not None:
                out[key] = out[key].isoformat()
        return out

    @db_retry
    async def set_project_parent(
        self, name: str, parent_name: str | None, description: str | None = None
    ) -> dict[str, Any]:
        """Upsert a projects row (issue #244 part 2)."""
        pool = self._ensure_connected()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO projects (name, parent_name, description)
                VALUES ($1, $2, $3)
                ON CONFLICT (name) DO UPDATE SET
                    parent_name = EXCLUDED.parent_name,
                    description = COALESCE(EXCLUDED.description, projects.description),
                    updated_at = NOW()
                RETURNING name, parent_name, description, created_at, updated_at
                """,
                name,
                parent_name,
                description,
            )
        return self._project_row(row)

    @db_retry
    async def get_project(self, name: str) -> dict[str, Any] | None:
        """Return the projects row for ``name`` or None."""
        pool = self._ensure_connected()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT name, parent_name, description, created_at, updated_at "
                "FROM projects WHERE name = $1",
                name,
            )
        return self._project_row(row) if row else None

    async def get_project_ancestors(self, name: str) -> list[str]:
        """Return [parent, grandparent, ...] (depth-capped, cycle-safe)."""

        async def _parent(current: str) -> str | None:
            project = await self.get_project(current)
            return project["parent_name"] if project else None

        return await walk_project_ancestors(_parent, name)

    @db_retry
    async def list_project_children(self, name: str) -> list[str]:
        """Return names of projects whose parent is ``name``."""
        pool = self._ensure_connected()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT name FROM projects WHERE parent_name = $1 ORDER BY name", name
            )
        return [row["name"] for row in rows]

    @db_retry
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
        """Move entries between project scopes in one transaction (issue #244 part 1)."""
        pool = self._ensure_connected()
        plan = transfer.plan_selections(
            decision_ids=decision_ids,
            learning_ids=learning_ids,
            notebook_session_ids=notebook_session_ids,
            session_id=session_id,
            from_project_name=from_project_name,
            from_project_path=from_project_path,
            since=since,
            until=until,
        )
        async with pool.acquire() as conn, conn.transaction():
            found: dict[tuple[str, str], dict[str, Any]] = {}
            for sel in plan:
                where, args = transfer.render(sel.cond, sel.params, "postgres")
                rows = await conn.fetch(
                    f"{transfer.SELECTS[sel.kind]} WHERE {where}",  # noqa: S608 - fixed templates
                    *args,
                )
                for row in rows:
                    found.setdefault(
                        (sel.kind, row["id"]), transfer.make_entry(sel.kind, dict(row))
                    )
            entries, missing = transfer.finalize_entries(found, plan, max_entries)
            if not dry_run and entries:
                groups = transfer.split_for_apply(entries)
                for sql, args in transfer.apply_statements(
                    groups, target_project_name, target_project_path, "postgres"
                ):
                    await conn.execute(sql, *args)
        return transfer.build_result(dry_run, entries, missing)

    @db_retry
    async def query_sessions(
        self,
        limit: int = 50,
        project_path: str | None = None,
        status: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query sessions with optional filters."""
        pool = self._ensure_connected()

        query = "SELECT * FROM sessions WHERE 1=1"
        params: list[Any] = []
        param_idx = 1

        if project_path:
            query += f" AND project_path = ${param_idx}"
            params.append(project_path)
            param_idx += 1
        if status:
            query += f" AND status = ${param_idx}"
            params.append(status)
            param_idx += 1

        query += f" ORDER BY started_at DESC, id DESC LIMIT ${param_idx}"
        params.append(limit)
        param_idx += 1
        query += f" OFFSET ${param_idx}"
        params.append(offset)

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._normalize_session_data(self._from_record(row)) for row in rows]

    @db_retry
    async def get_active_session_for_project(self, project_path: str) -> dict[str, Any] | None:
        """Get the most recent active session for a project path.

        Issue #69: excludes sessions older than get_session_max_age_hours() so a
        session abandoned without an explicit finalize is not resurrected as the
        current session for new work. Issue #82: staleness is judged by
        COALESCE(last_seen_at, started_at) so a heartbeat-updated session is not
        excluded just because it started long ago.
        """
        pool = self._ensure_connected()
        cutoff = datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT * FROM sessions
                WHERE project_path = $1 AND status = 'active'
                  AND COALESCE(last_seen_at, started_at) >= $2
                ORDER BY started_at DESC
                LIMIT 1
                """,
                project_path,
                cutoff,
            )
            if row:
                return self._normalize_session_data(self._from_record(row))
            return None

    @db_retry
    async def reap_abandoned_sessions(self, older_than_hours: int | None = None) -> int:
        """Flip stale 'active' sessions to 'abandoned'. Returns rows affected.

        Issue #69: run once at server startup so no process resurrects a
        months-old 'active' session via get_active_session_for_project /
        find_recent_session_by_project. Uses 'abandoned', not 'completed', so
        the data stays honest about never having been finalized. Issue #82:
        staleness is judged by COALESCE(last_seen_at, started_at), matching
        the read guard, so a heartbeat-updated session is not reaped early.
        """
        pool = self._ensure_connected()
        hours = older_than_hours if older_than_hours is not None else get_session_max_age_hours()
        cutoff = datetime.now(UTC) - timedelta(hours=hours)

        async with pool.acquire() as conn:
            result = await conn.execute(
                """
                UPDATE sessions
                SET status = 'abandoned'
                WHERE status = 'active' AND COALESCE(last_seen_at, started_at) < $1
                """,
                cutoff,
            )
            try:
                return int(result.split()[-1])
            except (IndexError, ValueError):
                return 0

    @db_retry
    async def reap_stale_executions(self, older_than_hours: int | None = None) -> int:
        """Flip stale 'running' agent_executions to 'abandoned'. Returns rows affected.

        Issue #70: run once at server startup, alongside reap_abandoned_sessions,
        so an execution whose stop event never arrives doesn't stay 'running'
        forever and inflate the success_rate denominator (see get_agent_stats).
        Issue #82: staleness is judged by COALESCE(last_seen_at, started_at).
        Issue #208: rows for INTERNAL_AGENT_NAMES never get agent_stop by
        design, so they become 'indeterminate' instead of 'abandoned'.
        """
        pool = self._ensure_connected()
        hours = older_than_hours if older_than_hours is not None else get_execution_max_age_hours()
        cutoff = datetime.now(UTC) - timedelta(hours=hours)

        async with pool.acquire() as conn:
            result = await conn.execute(
                """
                UPDATE agent_executions
                SET status = CASE WHEN agent_name = ANY($2::text[])
                                  THEN 'indeterminate' ELSE 'abandoned' END,
                    completed_at = COALESCE(completed_at, NOW())
                WHERE status = 'running' AND COALESCE(last_seen_at, started_at) < $1
                """,
                cutoff,
                sorted(INTERNAL_AGENT_NAMES),
            )
            try:
                return int(result.split()[-1])
            except (IndexError, ValueError):
                return 0

    @db_retry
    async def delete_session(self, session_id: str) -> bool:
        """Delete a session by ID (cascades to related tables)."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            result = await conn.execute("DELETE FROM sessions WHERE id = $1", session_id)
            deleted = result == "DELETE 1"

            if deleted:
                await conn.execute(
                    "SELECT pg_notify('session_changes', $1)",
                    json.dumps({"session_id": session_id, "action": "delete"}),
                )

            return deleted

    @db_retry
    async def find_session_by_name(
        self, session_name: str, project_name: str | None = None
    ) -> dict[str, Any] | None:
        """Find a session by its human-readable name, optionally scoped to a project.

        Returns the most-recent match (ORDER BY started_at DESC LIMIT 1), or None
        if no session with that name exists. When project_name is provided, only
        sessions belonging to that project are considered.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            if project_name is not None:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM sessions
                    WHERE session_name = $1 AND project_name = $2
                    ORDER BY started_at DESC
                    LIMIT 1
                    """,
                    session_name,
                    project_name,
                )
            else:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM sessions
                    WHERE session_name = $1
                    ORDER BY started_at DESC
                    LIMIT 1
                    """,
                    session_name,
                )
            if row:
                return self._normalize_session_data(self._from_record(row))
            return None

    @db_retry
    async def find_recent_session_by_project(
        self, project_name: str, status: str = "active", project_path: str | None = None
    ) -> dict[str, Any] | None:
        """Find the most-recent session for a project name with the given status.

        Returns the most-recent match (ORDER BY started_at DESC LIMIT 1), or None
        if no matching session exists. project_path (issue #98), when given,
        additionally requires that exact stored path, so two worktrees of one
        project do not share a session.

        Issue #69: when status == 'active', excludes sessions older than
        get_session_max_age_hours() -- same staleness guard as
        get_active_session_for_project, applied here too so this lookup can't
        reintroduce the abandoned-session-resurrection bug by a second path.
        Issue #82: staleness is judged by COALESCE(last_seen_at, started_at).
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            if status == "active":
                cutoff = datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())
                row = await conn.fetchrow(
                    """
                    SELECT * FROM sessions
                    WHERE project_name = $1 AND status = $2
                      AND COALESCE(last_seen_at, started_at) >= $3
                      AND ($4::text IS NULL OR project_path = $4)
                    ORDER BY started_at DESC
                    LIMIT 1
                    """,
                    project_name,
                    status,
                    cutoff,
                    project_path,
                )
            else:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM sessions
                    WHERE project_name = $1 AND status = $2
                      AND ($3::text IS NULL OR project_path = $3)
                    ORDER BY started_at DESC
                    LIMIT 1
                    """,
                    project_name,
                    status,
                    project_path,
                )
            if row:
                return self._normalize_session_data(self._from_record(row))
            return None

    @db_retry
    async def find_active_sessions_by_project(
        self, project_name: str, project_path: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """All non-stale active sessions of a project, newest first (#282).

        Same WHERE as find_recent_session_by_project(status='active'), but
        returns every candidate so a writer can refuse to guess among several.
        """
        pool = self._ensure_connected()
        cutoff = datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM sessions
                WHERE project_name = $1 AND status = 'active'
                  AND COALESCE(last_seen_at, started_at) >= $2
                  AND ($3::text IS NULL OR project_path = $3)
                ORDER BY started_at DESC
                LIMIT $4
                """,
                project_name,
                cutoff,
                project_path,
                limit,
            )
            return [self._normalize_session_data(self._from_record(r)) for r in rows]

    @db_retry
    async def count_recent_sessions_by_project(
        self, project_name: str, status: str = "active", project_path: str | None = None
    ) -> int:
        """Count the sessions find_recent_session_by_project would choose among.

        Same WHERE as that lookup (including the active-status staleness
        cutoff), so a count > 1 means its LIMIT 1 pick was a guess.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            if status == "active":
                cutoff = datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())
                count = await conn.fetchval(
                    """
                    SELECT COUNT(*) FROM sessions
                    WHERE project_name = $1 AND status = $2
                      AND COALESCE(last_seen_at, started_at) >= $3
                      AND ($4::text IS NULL OR project_path = $4)
                    """,
                    project_name,
                    status,
                    cutoff,
                    project_path,
                )
            else:
                count = await conn.fetchval(
                    """
                    SELECT COUNT(*) FROM sessions
                    WHERE project_name = $1 AND status = $2
                      AND ($3::text IS NULL OR project_path = $3)
                    """,
                    project_name,
                    status,
                    project_path,
                )
            return int(count or 0)

    @db_retry
    async def find_recent_project_path(self, project_name: str) -> str | None:
        """Best-effort lookup of the most recently recorded path for a project.

        Ignores sentinel/relative paths because propagating one just moves
        the defect: a usable project_path must be absolute and not one of
        the "_unknown_"/"_unbound_" sentinels. No status filter -- completed
        or inactive sessions are still valid evidence of where the project
        lives on disk.

        The explicit ORDER BY is REQUIRED: an unordered LIMIT 1 is open bug
        #118 in this repo, and would make this lookup nondeterministic.

        Returns the most-recent usable project_path, or None if no session
        for this project_name has ever recorded one.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT project_path FROM sessions
                WHERE project_name = $1
                  AND project_path IS NOT NULL
                  AND project_path NOT IN ('_unknown_', '_unbound_')
                  AND project_path LIKE '/%'
                ORDER BY started_at DESC
                LIMIT 1
                """,
                project_name,
            )
            return row["project_path"] if row else None

    # Decision operations

    @db_retry
    async def save_decision(self, decision_data: dict[str, Any]) -> None:
        """Save a decision."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await self._save_decision_on(conn, decision_data)

    async def _save_decision_on(self, conn: Any, decision_data: dict[str, Any]) -> None:
        """Upsert a decision on ``conn``; shared by save_decision/persist_batch."""
        from datetime import datetime

        timestamp = decision_data.get("timestamp", self._get_timestamp())
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        await conn.execute(
            """
            INSERT INTO decisions
            (id, session_id, timestamp, category, description, rationale,
             context, impact_level, artifacts, supersedes, summary)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            ON CONFLICT (id) DO UPDATE SET
                description = EXCLUDED.description,
                rationale = EXCLUDED.rationale,
                context = EXCLUDED.context,
                supersedes = COALESCE(EXCLUDED.supersedes, decisions.supersedes),
                summary = COALESCE(EXCLUDED.summary, decisions.summary)
            """,
            decision_data.get("decision_id") or decision_data.get("id"),
            decision_data["session_id"],
            timestamp,
            decision_data.get("category"),
            decision_data.get("description") or decision_data.get("decision", ""),
            decision_data.get("rationale"),
            json.dumps(decision_data.get("context", {})),
            decision_data.get("impact_level", "medium"),
            json.dumps(decision_data.get("artifacts", [])),
            decision_data.get("supersedes"),
            decision_data.get("summary"),
        )

    @db_retry
    async def query_decisions_by_category(
        self, category: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Query decisions by category across sessions."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT d.id, d.session_id, d.timestamp, d.category, d.description,
                       d.rationale, d.context, d.impact_level, d.artifacts, d.supersedes,
                       d.summary, d.retired_at, d.retired_reason,
                       COALESCE(d.project_name, s.project_name) AS project_name
                FROM decisions d
                JOIN sessions s ON d.session_id = s.id
                WHERE d.category = $1
                ORDER BY d.timestamp DESC, d.id DESC
                LIMIT $2 OFFSET $3
                """,
                category,
                limit,
                offset,
            )
            return [self._from_record(row) for row in rows]

    async def query_decisions_by_session(
        self,
        session_id: str,
        limit: int = 100,
        offset: int = 0,
        *,
        exclude_superseded: bool = False,
        since_days: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query decisions for a specific session.

        exclude_superseded defaults to False because migration/export paths
        (migration.py) must preserve retired rows; callers that render
        rollups (e.g. notebooks) opt in explicitly.

        since_days, when set, restricts results to decisions timestamped
        within the last N days (rollup-wide time window, issue #106).
        """
        if since_days is not None and since_days < 1:
            raise ValueError("since_days must be >= 1")

        pool = self._ensure_connected()

        supersede_clause = (
            """
                  AND id NOT IN (
                      SELECT supersedes FROM decisions WHERE supersedes IS NOT NULL
                  )
                  AND retired_at IS NULL
            """
            if exclude_superseded
            else ""
        )

        args: list[Any] = [session_id]
        since_clause = ""
        if since_days is not None:
            args.append(since_days)
            since_clause = f"AND timestamp >= now() - make_interval(days => ${len(args)})"

        args.append(limit)
        limit_placeholder = f"${len(args)}"
        args.append(offset)
        offset_placeholder = f"${len(args)}"

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT * FROM decisions
                WHERE session_id = $1
                  {supersede_clause}
                  {since_clause}
                ORDER BY timestamp DESC, id DESC
                LIMIT {limit_placeholder} OFFSET {offset_placeholder}
                """,
                *args,
            )
            return [self._from_record(row) for row in rows]

    # Metrics operations

    @db_retry
    async def save_metrics(self, metrics_data: dict[str, Any]) -> None:
        """Save metrics snapshot."""
        pool = self._ensure_connected()

        from datetime import datetime

        timestamp = metrics_data.get("timestamp", self._get_timestamp())
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO metrics
                (session_id, branch, timestamp, coverage, complexity, test_count,
                 agents_executed, execution_time_ms, custom_metrics)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                """,
                metrics_data["session_id"],
                metrics_data.get("branch"),
                timestamp,
                metrics_data.get("coverage"),
                metrics_data.get("complexity"),
                metrics_data.get("test_count"),
                metrics_data.get("agents_executed"),
                metrics_data.get("execution_time_ms"),
                json.dumps(metrics_data.get("custom_metrics", {})),
            )

    async def query_metrics_by_branch(self, branch: str, limit: int = 100) -> list[dict[str, Any]]:
        """Query metrics by branch across sessions."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM metrics
                WHERE branch = $1
                ORDER BY timestamp DESC
                LIMIT $2
                """,
                branch,
                limit,
            )
            return [self._from_record(row) for row in rows]

    async def query_metrics_by_session(
        self, session_id: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Query metrics for a specific session."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM metrics
                WHERE session_id = $1
                ORDER BY timestamp DESC, id DESC
                LIMIT $2 OFFSET $3
                """,
                session_id,
                limit,
                offset,
            )
            return [self._from_record(row) for row in rows]

    # Notes operations

    async def save_note(self, note_data: dict[str, Any]) -> None:
        """Save a session note.

        Idempotent when note_data carries a non-None "id": the row is
        upserted by id via ON CONFLICT. Without an "id" this is a plain
        insert, preserving prior behaviour for normal note creation — two
        id-less notes with identical content still produce two rows.

        NOTE: notes.id is SERIAL. Explicit-id inserts do not advance the
        sequence, so callers that preserve ids across a bulk load (e.g. the
        migrator) must call resync_notes_sequence() afterward or later
        auto-assigned inserts can collide with an existing id.
        """
        pool = self._ensure_connected()

        from datetime import date

        note_date = note_data.get("date")
        if isinstance(note_date, str):
            note_date = date.fromisoformat(note_date)

        note_id = note_data.get("id")
        async with pool.acquire() as conn:
            if note_id is not None:
                await conn.execute(
                    """
                    INSERT INTO notes (id, session_id, date, content, tags)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (id) DO UPDATE SET
                        session_id = EXCLUDED.session_id,
                        date = EXCLUDED.date,
                        content = EXCLUDED.content,
                        tags = EXCLUDED.tags
                    """,
                    note_id,
                    note_data["session_id"],
                    note_date,
                    note_data["content"],
                    json.dumps(note_data.get("tags", [])),
                )
            else:
                await conn.execute(
                    """
                    INSERT INTO notes (session_id, date, content, tags)
                    VALUES ($1, $2, $3, $4)
                    """,
                    note_data["session_id"],
                    note_date,
                    note_data["content"],
                    json.dumps(note_data.get("tags", [])),
                )

    async def resync_notes_sequence(self) -> None:
        """Resync the notes.id SERIAL sequence after explicit-id inserts.

        Explicit-id inserts (e.g. from save_note during migration) bypass the
        sequence, so subsequent auto-assigned inserts could otherwise collide
        with a preserved id. Call this once after any bulk load that preserves
        ids.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await conn.execute(
                "SELECT setval(pg_get_serial_sequence('notes','id'), "
                "COALESCE((SELECT MAX(id) FROM notes), 0) + 1, false)"
            )

    async def query_notes_by_date(self, date: str, limit: int = 100) -> list[dict[str, Any]]:
        """Query notes by date across sessions."""
        from datetime import date as date_type

        pool = self._ensure_connected()

        query_date = date_type.fromisoformat(date) if isinstance(date, str) else date

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT n.*, s.project_name
                FROM notes n
                JOIN sessions s ON n.session_id = s.id
                WHERE n.date = $1
                ORDER BY n.id DESC
                LIMIT $2
                """,
                query_date,
                limit,
            )
            results = []
            for row in rows:
                result = self._from_record(row)
                # Normalize DATE column: PostgreSQL returns datetime.date, tests expect string
                if "date" in result and not isinstance(result["date"], str):
                    result["date"] = str(result["date"])
                results.append(result)
            return results

    async def query_notes(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """Query notes across all sessions, ordered by id. Not joined to sessions,
        so orphaned notes (missing session row) are still returned."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM notes ORDER BY id LIMIT $1 OFFSET $2",
                limit,
                offset,
            )
            results = []
            for row in rows:
                result = self._from_record(row)
                if "date" in result and not isinstance(result["date"], str):
                    result["date"] = str(result["date"])
                results.append(result)
            return results

    # File operations tracking

    async def save_file_operation(self, file_op_data: dict[str, Any]) -> None:
        """Save a file operation record."""
        pool = self._ensure_connected()

        # Parse timestamp if string
        timestamp = file_op_data.get("timestamp", self._get_timestamp())
        if isinstance(timestamp, str):
            from datetime import datetime

            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO file_operations
                (session_id, timestamp, operation, file_path, lines_added, lines_removed,
                 summary, tool_name)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                """,
                file_op_data["session_id"],
                timestamp,
                file_op_data["operation"],
                file_op_data["file_path"],
                file_op_data.get("lines_added", 0),
                file_op_data.get("lines_removed", 0),
                file_op_data.get("summary"),
                file_op_data.get("tool_name"),
            )

    async def query_file_operations_by_session(
        self, session_id: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Query file operations for a specific session."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM file_operations
                WHERE session_id = $1
                ORDER BY timestamp DESC
                LIMIT $2
                """,
                session_id,
                limit,
            )
            return [self._from_record(row) for row in rows]

    # Session summaries (notebooks)

    async def save_session_summary(self, summary_data: dict[str, Any]) -> None:
        """Save or update a session summary/notebook."""
        pool = self._ensure_connected()

        # Parse timestamp if string
        created_at = summary_data.get("created_at", self._get_timestamp())
        if isinstance(created_at, str):
            from datetime import datetime

            created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO session_summaries
                (session_id, title, summary_markdown, authored_body, key_changes, tags, created_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                ON CONFLICT (session_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    summary_markdown = EXCLUDED.summary_markdown,
                    -- Regeneration refreshes the derived snapshot but must never
                    -- wipe caller-authored prose. COALESCE means a regeneration
                    -- that passes no body preserves the stored one, while one
                    -- that passes a body updates it.
                    authored_body = COALESCE(
                        EXCLUDED.authored_body, session_summaries.authored_body
                    ),
                    key_changes = EXCLUDED.key_changes,
                    tags = EXCLUDED.tags,
                    created_at = EXCLUDED.created_at
                """,
                summary_data["session_id"],
                summary_data.get("title"),
                summary_data.get("summary_markdown"),
                summary_data.get("authored_body"),
                json.dumps(summary_data.get("key_changes", [])),
                json.dumps(summary_data.get("tags", [])),
                created_at,
            )

    async def insert_session_summary_if_absent(self, summary_data: dict[str, Any]) -> bool:
        """Insert a notebook row unless one exists; True only when this call inserted."""
        created_at = summary_data.get("created_at", self._get_timestamp())
        if isinstance(created_at, str):
            created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        async with self.board_tx() as tx:
            inserted = await tx.execute(
                "INSERT INTO session_summaries "
                "(session_id, title, summary_markdown, authored_body, key_changes, tags, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (session_id) DO NOTHING",
                summary_data["session_id"],
                summary_data.get("title"),
                summary_data.get("summary_markdown"),
                summary_data.get("authored_body"),
                json.dumps(summary_data.get("key_changes", [])),
                json.dumps(summary_data.get("tags", [])),
                created_at,
            )
        return inserted > 0

    async def modify_session_summary_body(
        self,
        session_id: str,
        compose: Callable[[str | None], tuple[str | None, Any]],
        title: str | None = None,
    ) -> tuple[bool, Any]:
        """Atomically read-modify-write authored_body under a row lock.

        ``compose(existing_body)`` returns ``(new_body, extra)``; a ``None``
        new_body writes nothing. Returns ``(row_found, extra)``.
        """
        async with self.board_tx() as tx:
            row = await tx.fetchrow(
                "SELECT authored_body FROM session_summaries WHERE session_id = ? FOR UPDATE",
                session_id,
            )
            if row is None:
                return False, None
            new_body, extra = compose(row["authored_body"])
            if new_body is None:
                return True, extra
            if title is None:
                await tx.execute(
                    "UPDATE session_summaries SET authored_body = ? WHERE session_id = ?",
                    new_body,
                    session_id,
                )
            else:
                await tx.execute(
                    "UPDATE session_summaries SET authored_body = ?, title = ? "
                    "WHERE session_id = ?",
                    new_body,
                    title,
                    session_id,
                )
            return True, extra

    async def update_session_summary_body(
        self, session_id: str, authored_body: str | None = None, title: str | None = None
    ) -> bool:
        """Update only the caller-authored fields of an existing notebook row.

        Returns False when no row exists for session_id, so callers can
        distinguish "updated" from "nothing to update" rather than silently
        succeeding. Never touches summary_markdown, key_changes or tags --
        those are regenerated, not authored.
        """
        if authored_body is None and title is None:
            return False

        pool = self._ensure_connected()

        set_clauses = []
        params: list[Any] = []
        if authored_body is not None:
            params.append(authored_body)
            set_clauses.append(f"authored_body = ${len(params)}")
        if title is not None:
            params.append(title)
            set_clauses.append(f"title = ${len(params)}")
        params.append(session_id)

        async with pool.acquire() as conn:
            status = await conn.execute(
                f"UPDATE session_summaries SET {', '.join(set_clauses)} "
                f"WHERE session_id = ${len(params)}",
                *params,
            )
            # asyncpg returns a status string like "UPDATE 1"
            return int(status.split()[-1]) > 0

    async def get_session_summary(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve a session summary by session ID."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM session_summaries WHERE session_id = $1",
                session_id,
            )
            return self._decode_summary_row(row) if row else None

    async def query_session_summaries(
        self,
        project_name: str | None = None,
        tags: list[str] | None = None,
        limit: int = 20,
        session_id: str | None = None,
        title: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query session summaries/notebooks; all supplied filters are AND-combined.

        ``title`` is a case-insensitive literal substring match (``%``, ``_``
        and ``\\`` are escaped).
        """
        pool = self._ensure_connected()

        conditions: list[str] = []
        params: list[Any] = []
        if tags:
            params.append(json.dumps([tags[0]]))  # Match first tag
            conditions.append(f"ss.tags @> ${len(params)}::jsonb")
        if project_name:
            params.append(project_name)
            conditions.append(f"COALESCE(ss.project_name, s.project_name) = ${len(params)}")
        if session_id is not None:
            params.append(session_id)
            conditions.append(f"ss.session_id = ${len(params)}")
        if title is not None:
            escaped = title.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            params.append(f"%{escaped}%")
            conditions.append(f"ss.title ILIKE ${len(params)} ESCAPE '\\'")
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)
        query = f"""
            SELECT ss.session_id, ss.title, ss.summary_markdown, ss.authored_body,
                   ss.key_changes, ss.tags, ss.created_at,
                   COALESCE(ss.project_path, s.project_path) AS project_path,
                   COALESCE(ss.project_name, s.project_name) AS project_name
            FROM session_summaries ss
            JOIN sessions s ON ss.session_id = s.id
            {where}
            ORDER BY ss.created_at DESC
            LIMIT ${len(params)}
        """  # noqa: S608 -- only fixed clause text is interpolated; values are bound params

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._decode_summary_row(row) for row in rows]

    async def query_summaries_by_tag(self, tag: str, limit: int = 50) -> list[dict[str, Any]]:
        """Query session summaries that contain a specific tag."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT ss.session_id, ss.title, ss.summary_markdown, ss.authored_body,
                       ss.key_changes, ss.tags, ss.created_at,
                       COALESCE(ss.project_path, s.project_path) AS project_path,
                       COALESCE(ss.project_name, s.project_name) AS project_name
                FROM session_summaries ss
                JOIN sessions s ON ss.session_id = s.id
                WHERE ss.tags @> $1::jsonb
                ORDER BY ss.created_at DESC
                LIMIT $2
                """,
                json.dumps([tag]),
                limit,
            )
            return [self._decode_summary_row(row) for row in rows]

    async def query_recent_summaries(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get most recent session summaries."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT ss.session_id, ss.title, ss.summary_markdown, ss.authored_body,
                       ss.key_changes, ss.tags, ss.created_at,
                       COALESCE(ss.project_path, s.project_path) AS project_path,
                       COALESCE(ss.project_name, s.project_name) AS project_name
                FROM session_summaries ss
                JOIN sessions s ON ss.session_id = s.id
                ORDER BY ss.created_at DESC
                LIMIT $1
                """,
                limit,
            )
            return [self._decode_summary_row(row) for row in rows]

    async def search_by_file_change(
        self, file_pattern: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Search sessions by file changes stored in session_summaries.key_changes."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT ss.session_id, ss.title, ss.summary_markdown, ss.authored_body,
                       ss.key_changes, ss.tags, ss.created_at,
                       COALESCE(ss.project_name, s.project_name) AS project_name,
                       COALESCE(ss.project_path, s.project_path) AS project_path
                FROM session_summaries ss
                JOIN sessions s ON ss.session_id = s.id
                WHERE EXISTS (
                    SELECT 1
                    FROM jsonb_array_elements_text(ss.key_changes) AS kc
                    WHERE kc ILIKE $1
                )
                ORDER BY ss.created_at DESC
                LIMIT $2
                """,
                f"%{file_pattern}%",
                limit,
            )
            return [self._decode_summary_row(row) for row in rows]

    async def recall_project(
        self,
        project_name: str,
        include: list[str] | None = None,
        limit: int = 10,
        days: int = 30,
        query: str | None = None,
        project_path: str | None = None,
        exclude_project_paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Recall recent sessions, decisions, learnings, and notebooks for a project.

        project_path (issue #98), when given, narrows every tier to rows
        recorded under that exact path (exact match, as stored on write).
        exclude_project_paths (issue #244) drops rows whose path equals any
        entry; rows with a NULL path are kept.
        """
        from datetime import UTC, datetime, timedelta

        excluded = list(exclude_project_paths or [])

        def _excl(col: str, n: int) -> tuple[str, list[Any]]:
            if not excluded:
                return "", []
            return f"AND ({col} IS NULL OR NOT ({col} = ANY(${n}::text[])))", [excluded]

        pool = self._ensure_connected()
        cutoff = datetime.now(UTC) - timedelta(days=days)
        result: dict[str, Any] = {
            "project_name": project_name,
            "recall_window_days": days,
            "sessions": [],
            "decisions": [],
            "learnings": [],
            "notebooks": [],
        }
        if project_path is not None:
            result["project_path"] = project_path

        async with pool.acquire() as conn:
            if include is None or "sessions" in include:
                clause, extra = _excl("project_path", 5)
                rows = await conn.fetch(
                    f"""
                    SELECT id, started_at, ended_at, status, mode
                    FROM sessions
                    WHERE project_name = $1 AND started_at > $2
                      AND ($4::text IS NULL OR project_path = $4)
                      {clause}
                    ORDER BY started_at DESC
                    LIMIT $3
                    """,  # noqa: S608 - clause is a fixed template, values are bound
                    project_name,
                    cutoff,
                    limit,
                    project_path,
                    *extra,
                )
                result["sessions"] = [
                    {
                        "id": row["id"],
                        "started_at": row["started_at"].isoformat() if row["started_at"] else None,
                        "status": row["status"],
                    }
                    for row in rows
                ]

            if include is None or "decisions" in include:
                clause, extra = _excl("COALESCE(d.project_path, s.project_path)", 5)
                rows = await conn.fetch(
                    f"""
                    SELECT d.id, d.description, d.category, d.rationale, d.summary,
                           d.impact_level, d.timestamp, s.id AS session_id,
                           COALESCE(d.project_path, s.project_path) AS project_path
                    FROM decisions d
                    JOIN sessions s ON d.session_id = s.id
                    WHERE COALESCE(d.project_name, s.project_name) = $1 AND d.timestamp > $2
                      AND ($4::text IS NULL OR COALESCE(d.project_path, s.project_path) = $4)
                      {clause}
                      AND d.id NOT IN (
                          SELECT supersedes FROM decisions WHERE supersedes IS NOT NULL
                      )
                      AND d.retired_at IS NULL
                    ORDER BY d.timestamp DESC
                    LIMIT $3
                    """,  # noqa: S608 - clause is a fixed template, values are bound
                    project_name,
                    cutoff,
                    limit,
                    project_path,
                    *extra,
                )
                result["decisions"] = [
                    {
                        "description": row["description"],
                        "category": row["category"],
                        "rationale": row["rationale"],
                        "summary": row["summary"],
                        "timestamp": row["timestamp"].isoformat() if row["timestamp"] else None,
                        "project_path": row["project_path"],
                    }
                    for row in rows
                ]

            if include is None or "learnings" in include:
                clause, extra = _excl("project_path", 4)
                rows = await conn.fetch(
                    f"""
                    SELECT id, category, trigger_context, learning_content, summary,
                           project_name, project_path, source_session_id, success_count,
                           failure_count, created_at, last_used
                    FROM project_learnings
                    WHERE (
                        project_name = $1
                        OR (project_name IS NULL AND project_path IN (
                            SELECT project_path FROM sessions
                            WHERE project_name = $1
                              AND project_path IS NOT NULL
                        ))
                    )
                      AND ($3::text IS NULL OR project_path = $3)
                      {clause}
                      AND id NOT IN (
                          SELECT supersedes FROM project_learnings
                          WHERE supersedes IS NOT NULL
                      )
                      AND retired_at IS NULL
                    ORDER BY success_count DESC, (last_used IS NULL), last_used DESC, id
                    LIMIT $2
                    """,  # noqa: S608 - clause is a fixed template, values are bound
                    project_name,
                    limit,
                    project_path,
                    *extra,
                )
                result["learnings"] = [self._from_record(row) for row in rows]

            if include is None or "notebooks" in include:
                clause, extra = _excl("COALESCE(ss.project_path, s.project_path)", 5)
                rows = await conn.fetch(
                    f"""
                    SELECT ss.title, ss.tags, ss.created_at, ss.session_id
                    FROM session_summaries ss
                    JOIN sessions s ON ss.session_id = s.id
                    WHERE COALESCE(ss.project_name, s.project_name) = $1 AND ss.created_at > $2
                      AND ($4::text IS NULL OR COALESCE(ss.project_path, s.project_path) = $4)
                      {clause}
                    ORDER BY ss.created_at DESC
                    LIMIT $3
                    """,  # noqa: S608 - clause is a fixed template, values are bound
                    project_name,
                    cutoff,
                    limit,
                    project_path,
                    *extra,
                )
                result["notebooks"] = []
                for row in rows:
                    decoded = self._decode_summary_row(row)
                    result["notebooks"].append(
                        {
                            "title": decoded["title"],
                            "tags": decoded["tags"],
                            "created_at": decoded["created_at"].isoformat()
                            if decoded["created_at"]
                            else None,
                            "session_id": decoded["session_id"],
                        }
                    )

        result["counts"] = {
            "sessions": len(result["sessions"]),
            "decisions": len(result["decisions"]),
            "learnings": len(result["learnings"]),
            "notebooks": len(result["notebooks"]),
        }
        return result

    # Agent execution operations

    async def save_agent_execution(self, execution_data: dict[str, Any]) -> None:
        """Save agent execution record.

        Accepts either raw DB-column-shaped dicts (id/started_at/completed_at,
        as produced by query_agent_executions() round-trips and migration.py)
        or Pydantic AgentExecution.model_dump() shaped dicts
        (execution_id/started/completed, as produced by
        http_server._persist_sessions_to_database). Both key spellings are
        normalised here so callers don't have to know which shape they hold.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await self._save_agent_execution_on(conn, execution_data)

    async def _save_agent_execution_on(self, conn: Any, execution_data: dict[str, Any]) -> None:
        """Upsert an agent execution on ``conn``; shared by save_agent_execution/persist_batch."""
        from datetime import datetime

        execution_id = execution_data.get("id") or execution_data.get("execution_id")
        if not execution_id:
            raise ValueError(
                "save_agent_execution: execution_data missing both 'id' and 'execution_id'"
            )

        started_at = (
            execution_data.get("started_at")
            or execution_data.get("started")
            or self._get_timestamp()
        )
        if isinstance(started_at, str):
            started_at = datetime.fromisoformat(started_at.replace("Z", "+00:00"))

        completed_at = execution_data.get("completed_at") or execution_data.get("completed")
        if isinstance(completed_at, str):
            completed_at = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))

        last_seen_at = execution_data.get("last_seen_at") or started_at
        if isinstance(last_seen_at, str):
            last_seen_at = datetime.fromisoformat(last_seen_at.replace("Z", "+00:00"))

        # Issue #209: append-only steps write; a guard miss falls through to the
        # full upsert below (which carries the complete steps list).
        if execution_data.get("_append_from") is not None and await self._append_execution_steps(
            conn, execution_id, execution_data, (completed_at, last_seen_at)
        ):
            return

        await conn.execute(
            """
            INSERT INTO agent_executions
            (id, session_id, agent_name, agent_type, started_at, completed_at,
             last_seen_at, status, execution_steps, performance, errors)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            ON CONFLICT (id) DO UPDATE SET
                agent_type = CASE
                    WHEN EXCLUDED.agent_type IS NULL OR EXCLUDED.agent_type IN ('', 'unknown')
                      OR (EXCLUDED.agent_type = 'internal'
                          AND agent_executions.agent_type IS NOT NULL
                          AND agent_executions.agent_type NOT IN ('', 'unknown', 'internal'))
                    THEN agent_executions.agent_type
                    ELSE EXCLUDED.agent_type
                END,
                completed_at = EXCLUDED.completed_at,
                last_seen_at = EXCLUDED.last_seen_at,
                status = EXCLUDED.status,
                execution_steps = EXCLUDED.execution_steps,
                performance = EXCLUDED.performance,
                errors = EXCLUDED.errors
            """,
            execution_id,
            execution_data["session_id"],
            execution_data["agent_name"],
            execution_data.get("agent_type"),
            started_at,
            completed_at,
            last_seen_at,
            str(execution_data.get("status", "running")),
            json.dumps(execution_data.get("execution_steps", []), default=str),
            json.dumps(execution_data.get("performance", {}), default=str),
            json.dumps(execution_data.get("errors", []), default=str),
        )

    async def _append_execution_steps(
        self,
        conn: Any,
        execution_id: str,
        execution_data: dict[str, Any],
        timestamps: tuple[Any, Any],
    ) -> bool:
        """Append new steps to a stored execution (issue #209).

        Applies only when the stored steps are a JSON array of exactly
        ``_append_from`` elements, so a retried or raced write can neither
        duplicate nor skip steps. Returns False when the guard did not match and
        the caller must do the full upsert.
        """
        completed_at, last_seen_at = timestamps
        result = await conn.execute(
            """
            UPDATE agent_executions SET
                execution_steps = execution_steps || $2::jsonb,
                completed_at = $3,
                last_seen_at = $4,
                status = $5,
                performance = $6,
                errors = $7,
                agent_type = CASE
                    WHEN $9::text IS NULL OR $9::text IN ('', 'unknown', 'internal')
                    THEN agent_type
                    ELSE $9::text
                END
            WHERE id = $1
              AND jsonb_typeof(execution_steps) = 'array'
              AND jsonb_array_length(execution_steps) = $8
            """,
            execution_id,
            json.dumps(execution_data.get("_append_steps", []), default=str),
            completed_at,
            last_seen_at,
            str(execution_data.get("status", "running")),
            json.dumps(execution_data.get("performance", {}), default=str),
            json.dumps(execution_data.get("errors", []), default=str),
            int(execution_data["_append_from"]),
            execution_data.get("agent_type"),
        )
        return result == "UPDATE 1"

    async def query_agent_executions(
        self,
        session_id: str | None = None,
        agent_name: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query agent executions with optional filters."""
        pool = self._ensure_connected()

        query = "SELECT * FROM agent_executions WHERE 1=1"
        params: list[Any] = []
        param_idx = 1

        if session_id:
            query += f" AND session_id = ${param_idx}"
            params.append(session_id)
            param_idx += 1
        if agent_name:
            query += f" AND agent_name = ${param_idx}"
            params.append(agent_name)
            param_idx += 1

        query += f" ORDER BY started_at DESC, id DESC LIMIT ${param_idx}"
        params.append(limit)
        param_idx += 1
        query += f" OFFSET ${param_idx}"
        params.append(offset)

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._from_record(row) for row in rows]

    async def get_agent_stats(self, time_window_hours: int = 168) -> dict[str, Any]:
        """Return per-agent-type usage statistics over the last time_window_hours hours.

        Queries the agent_executions table directly, aggregates by agent_type,
        and returns sorted by invocations descending.

        Returns a dict with "total_sessions_scanned" (int) and "agents" (list),
        rather than embedding the session count as a per-row sentinel - that
        design previously caused total_sessions_scanned to silently report 0
        whenever there were zero agent_execution rows in the window, even if
        the sessions table itself had thousands of matching rows.

        Issue #171: rows with status 'indeterminate' (ExecutionStatus.INDETERMINATE
        in models/session_models.py -- agent_stop reported no parseable outcome)
        are neither a success nor a failure, so they are excluded from
        "invocations"/"successes"/"failures" and from the average duration,
        mirroring how 'abandoned' is already excluded via the WHERE clause
        below. Each agent's indeterminate count is still reported separately
        (per-agent "indeterminate" key) so a reader can see how many terminal
        executions of unknown outcome were left out of success_rate.

        Issue #179: avg_duration_ms uses a positive performance-blob duration
        when present, else falls back to completed_at - started_at (see
        base.execution_duration_ms); rows with neither contribute nothing.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT agent_type, agent_name, status, performance, started_at, completed_at
                FROM agent_executions
                WHERE started_at >= NOW() - ($1 * INTERVAL '1 hour')
                    AND status IS DISTINCT FROM 'abandoned'
                ORDER BY started_at DESC
                """,
                time_window_hours,
            )

            # Count sessions in the window for context
            session_row = await conn.fetchrow(
                "SELECT COUNT(*) FROM sessions "
                "WHERE started_at >= NOW() - ($1 * INTERVAL '1 hour')",
                time_window_hours,
            )
            total_sessions = session_row[0] if session_row else 0

        # Aggregate by agent_type (fall back to agent_name if type is NULL)
        stats_map: dict[str, dict[str, Any]] = {}
        for row in rows:
            row_dict = dict(row)
            agent_type = display_agent_key(row_dict.get("agent_type"), row_dict.get("agent_name"))
            status = row_dict.get("status") or ""
            started_at = row_dict.get("started_at")
            # asyncpg returns datetime objects for TIMESTAMPTZ; normalise to ISO string
            started_at_str = (
                started_at.isoformat()
                if started_at is not None and hasattr(started_at, "isoformat")
                else (started_at or "")
            )

            duration_ms = execution_duration_ms(row_dict)

            if agent_type not in stats_map:
                stats_map[agent_type] = {
                    "agent_type": agent_type,
                    "invocations": 0,
                    "successes": 0,
                    "failures": 0,
                    "indeterminate": 0,
                    "in_progress": 0,
                    "duration_ms_total": 0.0,
                    "duration_ms_count": 0,
                    "last_used": started_at_str,
                }

            entry = stats_map[agent_type]

            # Issue #171: indeterminate executions don't count toward
            # invocations/successes/failures or the duration average -- only
            # their own counter, so success_rate isn't deflated by unknown
            # outcomes.
            # Issue #255: only terminal statuses count as invocations;
            # running/pending/etc. are tallied as in_progress.
            if status == "indeterminate":
                entry["indeterminate"] += 1
            elif status not in TERMINAL_EXECUTION_STATUSES:
                entry["in_progress"] += 1
            else:
                entry["invocations"] += 1

                if status in ("completed", "success"):
                    entry["successes"] += 1
                elif status in ("failed", "error"):
                    entry["failures"] += 1

                if duration_ms is not None:
                    entry["duration_ms_total"] += duration_ms
                    entry["duration_ms_count"] += 1

            # Track most recent use
            if started_at_str > entry["last_used"]:
                entry["last_used"] = started_at_str

        # Build final list
        result = []
        for entry in stats_map.values():
            dur_count = entry["duration_ms_count"]
            avg_duration_ms = (
                round(entry["duration_ms_total"] / dur_count, 1) if dur_count > 0 else None
            )
            result.append(
                {
                    "agent_type": entry["agent_type"],
                    "invocations": entry["invocations"],
                    "successes": entry["successes"],
                    "failures": entry["failures"],
                    "indeterminate": entry["indeterminate"],
                    "in_progress": entry["in_progress"],
                    "avg_duration_ms": avg_duration_ms,
                    "last_used": entry["last_used"],
                }
            )

        result.sort(key=lambda x: x["invocations"], reverse=True)
        return {"total_sessions_scanned": total_sessions, "agents": result}

    # MCP session operations

    @db_retry
    async def save_mcp_session(self, mcp_session_data: dict[str, Any]) -> None:
        """Save MCP session mapping."""
        pool = self._ensure_connected()

        # Parse timestamps if strings (MCP session manager passes ISO strings)
        created_at = mcp_session_data.get("created_at", self._get_timestamp())
        if isinstance(created_at, str):
            from datetime import datetime

            created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))

        last_activity = mcp_session_data.get("last_activity", self._get_timestamp())
        if isinstance(last_activity, str):
            from datetime import datetime

            last_activity = datetime.fromisoformat(last_activity.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO mcp_sessions
                (mcp_session_id, engine_session_id, created_at, last_activity, client_info)
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (mcp_session_id) DO UPDATE SET
                    engine_session_id = EXCLUDED.engine_session_id,
                    last_activity = EXCLUDED.last_activity,
                    client_info = EXCLUDED.client_info
                """,
                mcp_session_data["mcp_session_id"],
                mcp_session_data.get("engine_session_id"),
                created_at,
                last_activity,
                json.dumps(mcp_session_data.get("client_info", {})),
            )

    @db_retry
    async def get_mcp_session(self, mcp_session_id: str) -> dict[str, Any] | None:
        """Get MCP session by ID."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM mcp_sessions WHERE mcp_session_id = $1",
                mcp_session_id,
            )
            if row:
                return self._from_record(row)
            return None

    async def update_mcp_session_activity(self, mcp_session_id: str) -> None:
        """Update last activity timestamp for MCP session."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE mcp_sessions SET last_activity = NOW() WHERE mcp_session_id = $1",
                mcp_session_id,
            )

    async def link_mcp_to_engine_session(self, mcp_session_id: str, engine_session_id: str) -> None:
        """Link MCP session to engine session."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE mcp_sessions SET engine_session_id = $1 WHERE mcp_session_id = $2",
                engine_session_id,
                mcp_session_id,
            )

    async def delete_stale_mcp_sessions(self, older_than: timedelta, batch_size: int = 1000) -> int:
        """Delete mcp_sessions idle longer than ``older_than``, in batches (issue #174)."""
        pool = self._ensure_connected()
        cutoff = datetime.now(UTC) - older_than
        total = 0
        while True:
            async with pool.acquire() as conn:
                status = await conn.execute(
                    """
                    DELETE FROM mcp_sessions WHERE mcp_session_id IN (
                        SELECT mcp_session_id FROM mcp_sessions
                        WHERE last_activity < $1 LIMIT $2
                    )
                    """,
                    cutoff,
                    batch_size,
                )
            deleted = int(status.rsplit(" ", 1)[-1])
            total += deleted
            if deleted < batch_size:
                return total

    async def query_mcp_sessions(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """Query MCP session mappings, ordered by mcp_session_id (the primary key)."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM mcp_sessions ORDER BY mcp_session_id LIMIT $1 OFFSET $2",
                limit,
                offset,
            )
            return [self._from_record(row) for row in rows]

    # Maintenance operations

    async def vacuum(self) -> None:
        """Optimize database storage (VACUUM ANALYZE)."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            # Use ANALYZE instead of VACUUM (VACUUM requires exclusive access)
            await conn.execute("ANALYZE")
        logger.info("PostgreSQL database analyzed")

    async def get_statistics(self) -> dict[str, Any]:
        """Get database statistics for monitoring."""
        pool = self._ensure_connected()

        stats: dict[str, Any] = {
            "backend": "postgresql",
            "dsn": sanitize_dsn(self.dsn),
        }

        async with pool.acquire() as conn:
            # Get table counts
            tables = [
                "sessions",
                "decisions",
                "metrics",
                "notes",
                "agent_executions",
                "mcp_sessions",
                "agents",
                "agent_decisions",
                "agent_learnings",
                "agent_notebooks",
            ]
            for table in tables:
                row = await conn.fetchrow(f"SELECT COUNT(*) as count FROM {table}")
                stats[f"{table}_count"] = row["count"] if row else 0

            # Get database size
            row = await conn.fetchrow("SELECT pg_database_size(current_database()) as size")
            if row:
                stats["size_bytes"] = row["size"]

            # Get pool stats
            stats["pool_size"] = pool.get_size()
            stats["pool_free"] = pool.get_idle_size()

        return stats

    # PostgreSQL-specific analytical methods

    async def get_session_analytics(
        self, project_path: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Get session analytics from the pre-built view."""
        pool = self._ensure_connected()

        query = "SELECT * FROM session_analytics"
        params: list[Any] = []
        param_idx = 1

        if project_path:
            query += f" WHERE project_path = ${param_idx}"
            params.append(project_path)
            param_idx += 1

        query += f" ORDER BY started_at DESC LIMIT ${param_idx}"
        params.append(limit)

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._from_record(row) for row in rows]

    async def get_agent_performance_summary(self) -> list[dict[str, Any]]:
        """Get agent performance summary from the pre-built view."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM agent_performance_summary ORDER BY total_executions DESC"
            )
            return [self._from_record(row) for row in rows]

    async def get_decision_summary(self) -> list[dict[str, Any]]:
        """Get decision summary from the pre-built view."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM decision_summary ORDER BY count DESC")
            return [self._from_record(row) for row in rows]

    async def subscribe_to_changes(self, callback: Any) -> None:
        """Subscribe to real-time session changes via LISTEN/NOTIFY.

        This enables analysis agents to react to new data in real-time.
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await conn.add_listener("session_changes", callback)
            logger.info("Subscribed to session_changes notifications")

    # ===== Knowledge System Methods =====

    async def save_project_learning(
        self,
        learning_id: str,
        project_path: str,
        category: str,
        learning_content: str,
        trigger_context: str | None = None,
        source_session_id: str | None = None,
        project_name: str | None = None,
        supersedes: str | None = None,
        summary: str | None = None,
    ) -> dict[str, Any]:
        """Save a project-specific learning."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO project_learnings (
                    id, project_path, project_name, category, trigger_context,
                    learning_content, source_session_id, success_count, failure_count,
                    last_used, promoted_to_universal, created_at, supersedes, summary
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, 1, 0, NOW(), FALSE, NOW(), $8, $9)
                ON CONFLICT(id) DO UPDATE SET
                    learning_content = EXCLUDED.learning_content,
                    trigger_context = EXCLUDED.trigger_context,
                    project_name = EXCLUDED.project_name,
                    supersedes = EXCLUDED.supersedes,
                    summary = COALESCE(EXCLUDED.summary, project_learnings.summary),
                    last_used = NOW()
                """,
                learning_id,
                project_path,
                project_name,
                category,
                trigger_context,
                learning_content,
                source_session_id,
                supersedes,
                summary,
            )
        return {"id": learning_id, "status": "saved"}

    async def query_project_learnings(
        self,
        project_path: str | None,
        category: str | None = None,
        limit: int = 20,
        *,
        exclude_superseded: bool = False,
        since_days: int | None = None,
        project_name: str | None = None,
        text_match: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query learnings for a project.

        project_path may be None when project_name is given; scope is then
        ``project_name = <param>`` only. Both None raises ValueError.

        exclude_superseded defaults to False because migration/export paths
        (migration.py) must preserve retired rows; callers that render
        rollups (e.g. notebooks) opt in explicitly.

        since_days, when set, restricts results to learnings created
        within the last N days (rollup-wide time window, issue #106).

        project_name, when set, widens scope to also match learnings
        stored under a sentinel project_path but tagged with this
        project_name (issue #120).

        text_match, when set, keeps only rows whose learning_content plus
        trigger_context contains it as a literal, case-insensitive substring
        (no wildcard interpretation), applied before LIMIT.
        """
        if since_days is not None and since_days < 1:
            raise ValueError("since_days must be >= 1")

        if project_path is None and not project_name:
            raise ValueError("project_path or project_name is required")

        pool = self._ensure_connected()

        supersede_clause = (
            """
                  AND id NOT IN (
                      SELECT supersedes FROM project_learnings
                      WHERE supersedes IS NOT NULL
                  )
                  AND retired_at IS NULL
            """
            if exclude_superseded
            else ""
        )

        args: list[Any] = []
        if project_path is None:
            args.append(project_name)
            scope_clause = "project_name = $1"
        else:
            args.append(project_path)
            scope_clause = "project_path = $1"
            if project_name:
                args.append(project_name)
                scope_clause = f"(project_path = $1 OR project_name = ${len(args)})"

        where_category = ""
        if category:
            args.append(category)
            where_category = f"AND category = ${len(args)}"

        since_clause = ""
        if since_days is not None:
            args.append(since_days)
            since_clause = f"AND created_at >= now() - make_interval(days => ${len(args)})"

        text_clause = ""
        if text_match is not None:
            args.append(text_match)
            text_clause = (
                f"AND position(lower(${len(args)}::text) in "
                "lower(learning_content || COALESCE(trigger_context, ''))) > 0"
            )

        args.append(limit)
        limit_placeholder = f"${len(args)}"

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT * FROM project_learnings
                WHERE {scope_clause}
                {where_category}
                {supersede_clause}
                {since_clause}
                {text_clause}
                ORDER BY success_count DESC, (last_used IS NULL), last_used DESC, id
                LIMIT {limit_placeholder}
                """,
                *args,
            )
            return [self._from_record(row) for row in rows]

    async def get_project_learning(self, learning_id: str) -> dict[str, Any] | None:
        """Fetch one learning by id, with the ids of rows that supersede it (Issue #207)."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM project_learnings WHERE id = $1",
                learning_id,
            )
            if row is None:
                return None
            successors = await conn.fetch(
                "SELECT id FROM project_learnings WHERE supersedes = $1 ORDER BY created_at, id",
                learning_id,
            )
            learning = self._from_record(row)
            learning["superseded_by"] = [s["id"] for s in successors]
            return learning

    async def _set_retired(
        self, table: str, row_id: str, retired: bool, reason: str | None
    ) -> bool:
        """Set or clear retired_at/retired_reason. table is a fixed internal literal."""
        pool = self._ensure_connected()
        retired_at = datetime.now(UTC) if retired else None
        retired_reason = reason if retired else None
        async with pool.acquire() as conn:
            status = await conn.execute(
                f"UPDATE {table} SET retired_at = $1, retired_reason = $2 WHERE id = $3",  # noqa: S608
                retired_at,
                retired_reason,
                row_id,
            )
            return int(status.split()[-1]) > 0

    async def _update_fields(
        self, table: str, row_id: str, fields: dict[str, Any], allowed: frozenset[str]
    ) -> bool:
        """Dynamic UPDATE restricted to an allowlist of columns. table is a fixed literal."""
        disallowed = set(fields) - allowed
        if disallowed:
            raise ValueError(f"Fields not updatable: {sorted(disallowed)}")
        if not fields:
            return False
        pool = self._ensure_connected()
        set_clause = ", ".join(f"{name} = ${i}" for i, name in enumerate(fields, start=1))
        async with pool.acquire() as conn:
            status = await conn.execute(
                f"UPDATE {table} SET {set_clause} WHERE id = ${len(fields) + 1}",  # noqa: S608
                *fields.values(),
                row_id,
            )
            return int(status.split()[-1]) > 0

    async def set_learning_retired(
        self, learning_id: str, retired: bool, reason: str | None = None
    ) -> bool:
        """Retire (or un-retire) a learning. Returns False if the id does not exist."""
        return await self._set_retired("project_learnings", learning_id, retired, reason)

    async def set_decision_retired(
        self, decision_id: str, retired: bool, reason: str | None = None
    ) -> bool:
        """Retire (or un-retire) a decision. Returns False if the id does not exist."""
        return await self._set_retired("decisions", decision_id, retired, reason)

    async def update_project_learning(self, learning_id: str, **fields: Any) -> bool:
        """Edit content fields of a learning in place. Returns False if not found."""
        return await self._update_fields(
            "project_learnings", learning_id, fields, UPDATABLE_LEARNING_FIELDS
        )

    async def update_decision(self, decision_id: str, **fields: Any) -> bool:
        """Edit content fields of a decision in place. Returns False if not found."""
        return await self._update_fields(
            "decisions", decision_id, fields, UPDATABLE_DECISION_FIELDS
        )

    async def update_learning_usage(self, learning_id: str, success: bool) -> dict[str, Any]:
        """Update success/failure count for a learning."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            if success:
                await conn.execute(
                    """
                    UPDATE project_learnings
                    SET success_count = success_count + 1, last_used = NOW()
                    WHERE id = $1
                    """,
                    learning_id,
                )
            else:
                await conn.execute(
                    """
                    UPDATE project_learnings
                    SET failure_count = failure_count + 1, last_used = NOW()
                    WHERE id = $1
                    """,
                    learning_id,
                )
        return {"id": learning_id, "updated": True, "success": success}

    async def save_error_solution(
        self,
        solution_id: str,
        error_pattern: str,
        solution_steps: list[str],
        error_category: str | None = None,
        context_requirements: dict[str, Any] | None = None,
        project_path: str | None = None,
        source_session_id: str | None = None,
    ) -> dict[str, Any]:
        """Save an error→solution mapping."""
        pool = self._ensure_connected()
        import hashlib

        error_hash = hashlib.sha256(error_pattern.encode()).hexdigest()[:16]

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO error_solutions (
                    id, error_pattern, error_hash, error_category, solution_steps,
                    context_requirements, success_rate, usage_count, project_path,
                    source_session_id, created_at, last_used
                ) VALUES ($1, $2, $3, $4, $5, $6, 1.0, 1, $7, $8, NOW(), NOW())
                ON CONFLICT(id) DO UPDATE SET
                    solution_steps = EXCLUDED.solution_steps,
                    context_requirements = EXCLUDED.context_requirements,
                    last_used = NOW()
                """,
                solution_id,
                error_pattern,
                error_hash,
                error_category,
                json.dumps(solution_steps),
                json.dumps(context_requirements) if context_requirements else None,
                project_path,
                source_session_id,
            )
        return {"id": solution_id, "error_hash": error_hash, "status": "saved"}

    async def find_error_solutions(
        self,
        error_text: str,
        project_path: str | None = None,
        include_universal: bool = True,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Find solutions matching an error pattern."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            if project_path and include_universal:
                rows = await conn.fetch(
                    """
                    SELECT * FROM error_solutions
                    WHERE (project_path = $1 OR project_path IS NULL)
                    AND (error_pattern ILIKE $2 OR $3 ILIKE '%' || error_pattern || '%')
                    ORDER BY
                        CASE WHEN project_path = $1 THEN 0 ELSE 1 END,
                        success_rate DESC,
                        usage_count DESC
                    LIMIT $4
                    """,
                    project_path,
                    f"%{error_text[:100]}%",
                    error_text,
                    limit,
                )
            elif project_path:
                rows = await conn.fetch(
                    """
                    SELECT * FROM error_solutions
                    WHERE project_path = $1
                    AND (error_pattern ILIKE $2 OR $3 ILIKE '%' || error_pattern || '%')
                    ORDER BY success_rate DESC, usage_count DESC
                    LIMIT $4
                    """,
                    project_path,
                    f"%{error_text[:100]}%",
                    error_text,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT * FROM error_solutions
                    WHERE project_path IS NULL
                    AND (error_pattern ILIKE $1 OR $2 ILIKE '%' || error_pattern || '%')
                    ORDER BY success_rate DESC, usage_count DESC
                    LIMIT $3
                    """,
                    f"%{error_text[:100]}%",
                    error_text,
                    limit,
                )

            results = []
            for row in rows:
                result = self._from_record(row)
                if result.get("solution_steps"):
                    result["solution_steps"] = (
                        json.loads(result["solution_steps"])
                        if isinstance(result["solution_steps"], str)
                        else result["solution_steps"]
                    )
                if result.get("context_requirements"):
                    result["context_requirements"] = (
                        json.loads(result["context_requirements"])
                        if isinstance(result["context_requirements"], str)
                        else result["context_requirements"]
                    )
                results.append(result)
            return results

    async def update_solution_outcome(self, solution_id: str, success: bool) -> dict[str, Any]:
        """Update success rate for a solution."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT usage_count, success_rate FROM error_solutions WHERE id = $1",
                solution_id,
            )
            if not row:
                return {"id": solution_id, "error": "Solution not found"}

            usage_count = row["usage_count"]
            current_rate = row["success_rate"]

            new_usage = usage_count + 1
            if success:
                new_rate = (current_rate * usage_count + 1.0) / new_usage
            else:
                new_rate = (current_rate * usage_count) / new_usage

            await conn.execute(
                """
                UPDATE error_solutions
                SET usage_count = $1, success_rate = $2, last_used = NOW()
                WHERE id = $3
                """,
                new_usage,
                new_rate,
                solution_id,
            )

        return {
            "id": solution_id,
            "usage_count": new_usage,
            "success_rate": new_rate,
            "updated": True,
        }

    # ===== Agent System Operations =====

    @db_retry
    async def save_agent(self, agent_data: dict[str, Any]) -> dict[str, Any]:
        """Save or update an agent (ON CONFLICT DO UPDATE)."""
        pool = self._ensure_connected()

        # Parse timestamps if strings
        first_seen_at = agent_data.get("first_seen_at", self._get_timestamp())
        if isinstance(first_seen_at, str):
            from datetime import datetime

            first_seen_at = datetime.fromisoformat(first_seen_at.replace("Z", "+00:00"))

        last_active_at = agent_data.get("last_active_at", self._get_timestamp())
        if isinstance(last_active_at, str):
            from datetime import datetime

            last_active_at = datetime.fromisoformat(last_active_at.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO agents (
                    id, name, agent_type, display_name, description,
                    metadata, capabilities, first_seen_at, last_active_at,
                    total_executions, total_decisions, total_learnings,
                    total_notebooks, is_active
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                ON CONFLICT (name) DO UPDATE SET
                    agent_type = EXCLUDED.agent_type,
                    display_name = EXCLUDED.display_name,
                    description = EXCLUDED.description,
                    metadata = EXCLUDED.metadata,
                    capabilities = EXCLUDED.capabilities,
                    last_active_at = EXCLUDED.last_active_at,
                    is_active = EXCLUDED.is_active
                """,
                agent_data["id"],
                agent_data["name"],
                agent_data["agent_type"],
                agent_data.get("display_name"),
                agent_data.get("description"),
                json.dumps(agent_data.get("metadata", {})),
                json.dumps(agent_data.get("capabilities", [])),
                first_seen_at,
                last_active_at,
                agent_data.get("total_executions", 0),
                agent_data.get("total_decisions", 0),
                agent_data.get("total_learnings", 0),
                agent_data.get("total_notebooks", 0),
                agent_data.get("is_active", True),
            )
        return {"id": agent_data["id"], "status": "saved"}

    @db_retry
    async def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        """Get agent by ID."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM agents WHERE id = $1",
                agent_id,
            )
            return self._from_record(row) if row else None

    async def get_agent_by_name(self, name: str) -> dict[str, Any] | None:
        """Get agent by unique name."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM agents WHERE name = $1",
                name,
            )
            return self._from_record(row) if row else None

    async def update_agent_stats(self, agent_id: str, stat_type: str) -> dict[str, Any]:
        """Increment total_* counters for an agent.

        Args:
            agent_id: The agent's ID
            stat_type: One of 'executions', 'decisions', 'learnings', 'notebooks'

        Returns:
            Updated stats dict
        """
        pool = self._ensure_connected()

        column_map = {
            "executions": "total_executions",
            "decisions": "total_decisions",
            "learnings": "total_learnings",
            "notebooks": "total_notebooks",
        }

        if stat_type not in column_map:
            return {"error": f"Invalid stat_type: {stat_type}"}

        column = column_map[stat_type]

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                UPDATE agents
                SET {column} = {column} + 1, last_active_at = NOW()
                WHERE id = $1
                RETURNING id, {column} as new_value
                """,
                agent_id,
            )
            if row:
                return {
                    "id": agent_id,
                    "stat_type": stat_type,
                    "new_value": row["new_value"],
                    "updated": True,
                }
            return {"id": agent_id, "error": "Agent not found"}

    @db_retry
    async def save_agent_decision(self, decision_data: dict[str, Any]) -> dict[str, Any]:
        """Save an agent decision."""
        pool = self._ensure_connected()

        # Parse timestamps if strings
        timestamp = decision_data.get("timestamp", self._get_timestamp())
        if isinstance(timestamp, str):
            from datetime import datetime

            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        outcome_updated_at = decision_data.get("outcome_updated_at")
        if isinstance(outcome_updated_at, str):
            from datetime import datetime

            outcome_updated_at = datetime.fromisoformat(outcome_updated_at.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO agent_decisions (
                    id, agent_id, timestamp, description, rationale, category,
                    impact_level, context, artifacts, source_session_id,
                    source_project_path, outcome, outcome_notes, outcome_updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                """,
                decision_data["id"],
                decision_data["agent_id"],
                timestamp,
                decision_data["description"],
                decision_data.get("rationale"),
                decision_data.get("category"),
                decision_data.get("impact_level", "medium"),
                json.dumps(decision_data.get("context", {})),
                json.dumps(decision_data.get("artifacts", [])),
                decision_data.get("source_session_id"),
                decision_data.get("source_project_path"),
                decision_data.get("outcome"),
                decision_data.get("outcome_notes"),
                outcome_updated_at,
            )
        return {"id": decision_data["id"], "status": "saved"}

    async def query_agent_decisions(
        self,
        agent_id: str,
        category: str | None = None,
        outcome: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query agent decisions with optional filters."""
        pool = self._ensure_connected()

        query = "SELECT * FROM agent_decisions WHERE agent_id = $1"
        params: list[Any] = [agent_id]
        param_idx = 2

        if category:
            query += f" AND category = ${param_idx}"
            params.append(category)
            param_idx += 1
        if outcome:
            query += f" AND outcome = ${param_idx}"
            params.append(outcome)
            param_idx += 1

        query += f" ORDER BY timestamp DESC LIMIT ${param_idx}"
        params.append(limit)

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._from_record(row) for row in rows]

    async def update_agent_decision_outcome(
        self,
        decision_id: str,
        outcome: str,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Update the outcome of an agent decision."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            result = await conn.execute(
                """
                UPDATE agent_decisions
                SET outcome = $1, outcome_notes = $2, outcome_updated_at = NOW()
                WHERE id = $3
                """,
                outcome,
                notes,
                decision_id,
            )
            updated = result == "UPDATE 1"
        return {"id": decision_id, "outcome": outcome, "updated": updated}

    @db_retry
    async def save_agent_learning(self, learning_data: dict[str, Any]) -> dict[str, Any]:
        """Save an agent learning."""
        pool = self._ensure_connected()

        # Parse timestamps if strings
        from datetime import datetime as dt

        last_used_at = learning_data.get("last_used_at")
        if isinstance(last_used_at, str):
            last_used_at = dt.fromisoformat(last_used_at.replace("Z", "+00:00"))

        created_at = learning_data.get("created_at", self._get_timestamp())
        if isinstance(created_at, str):
            created_at = dt.fromisoformat(created_at.replace("Z", "+00:00"))

        updated_at = learning_data.get("updated_at", self._get_timestamp())
        if isinstance(updated_at, str):
            updated_at = dt.fromisoformat(updated_at.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO agent_learnings (
                    id, agent_id, category, trigger_context, learning_content,
                    applies_to, success_count, failure_count, last_used_at,
                    source_session_id, source_project_path, created_at, updated_at
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                """,
                learning_data["id"],
                learning_data["agent_id"],
                learning_data["category"],
                learning_data.get("trigger_context"),
                learning_data["learning_content"],
                json.dumps(learning_data.get("applies_to", {})),
                learning_data.get("success_count", 1),
                learning_data.get("failure_count", 0),
                last_used_at,
                learning_data.get("source_session_id"),
                learning_data.get("source_project_path"),
                created_at,
                updated_at,
            )
        return {"id": learning_data["id"], "status": "saved"}

    async def query_agent_learnings(
        self,
        agent_id: str,
        category: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query agent learnings with optional category filter."""
        pool = self._ensure_connected()

        if category:
            query = """
                SELECT * FROM agent_learnings
                WHERE agent_id = $1 AND category = $2
                ORDER BY success_count DESC, updated_at DESC
                LIMIT $3
            """
            params = [agent_id, category, limit]
        else:
            query = """
                SELECT * FROM agent_learnings
                WHERE agent_id = $1
                ORDER BY success_count DESC, updated_at DESC
                LIMIT $2
            """
            params = [agent_id, limit]

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._from_record(row) for row in rows]

    async def update_agent_learning_outcome(
        self, learning_id: str, success: bool
    ) -> dict[str, Any]:
        """Increment success or failure count for a learning."""
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            if success:
                row = await conn.fetchrow(
                    """
                    UPDATE agent_learnings
                    SET success_count = success_count + 1,
                        last_used_at = NOW(),
                        updated_at = NOW()
                    WHERE id = $1
                    RETURNING id, success_count, failure_count
                    """,
                    learning_id,
                )
            else:
                row = await conn.fetchrow(
                    """
                    UPDATE agent_learnings
                    SET failure_count = failure_count + 1,
                        last_used_at = NOW(),
                        updated_at = NOW()
                    WHERE id = $1
                    RETURNING id, success_count, failure_count
                    """,
                    learning_id,
                )

            if row:
                return {
                    "id": learning_id,
                    "success_count": row["success_count"],
                    "failure_count": row["failure_count"],
                    "updated": True,
                }
            return {"id": learning_id, "error": "Learning not found"}

    async def save_agent_notebook(self, notebook_data: dict[str, Any]) -> dict[str, Any]:
        """Save an agent notebook."""
        pool = self._ensure_connected()

        # Parse timestamps if strings
        from datetime import datetime as dt

        created_at = notebook_data.get("created_at", self._get_timestamp())
        if isinstance(created_at, str):
            created_at = dt.fromisoformat(created_at.replace("Z", "+00:00"))

        updated_at = notebook_data.get("updated_at", self._get_timestamp())
        if isinstance(updated_at, str):
            updated_at = dt.fromisoformat(updated_at.replace("Z", "+00:00"))

        covers_from = notebook_data.get("covers_from")
        if isinstance(covers_from, str):
            covers_from = dt.fromisoformat(covers_from.replace("Z", "+00:00"))

        covers_to = notebook_data.get("covers_to")
        if isinstance(covers_to, str):
            covers_to = dt.fromisoformat(covers_to.replace("Z", "+00:00"))

        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO agent_notebooks (
                    id, agent_id, title, summary_markdown, notebook_type,
                    tags, key_insights, related_sessions, created_at,
                    updated_at, covers_from, covers_to
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                """,
                notebook_data["id"],
                notebook_data["agent_id"],
                notebook_data["title"],
                notebook_data["summary_markdown"],
                notebook_data.get("notebook_type", "summary"),
                json.dumps(notebook_data.get("tags", [])),
                json.dumps(notebook_data.get("key_insights", [])),
                json.dumps(notebook_data.get("related_sessions", [])),
                created_at,
                updated_at,
                covers_from,
                covers_to,
            )
        return {"id": notebook_data["id"], "status": "saved"}

    async def query_agent_notebooks(
        self,
        agent_id: str,
        notebook_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query agent notebooks with optional type filter."""
        pool = self._ensure_connected()

        if notebook_type:
            query = """
                SELECT * FROM agent_notebooks
                WHERE agent_id = $1 AND notebook_type = $2
                ORDER BY created_at DESC
                LIMIT $3
            """
            params = [agent_id, notebook_type, limit]
        else:
            query = """
                SELECT * FROM agent_notebooks
                WHERE agent_id = $1
                ORDER BY created_at DESC
                LIMIT $2
            """
            params = [agent_id, limit]

        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [self._from_record(row) for row in rows]

    async def recent_decision_texts(self, project_name: str, limit: int) -> list[tuple[str, str]]:
        """(id, description) of recent live decisions for a project (issue #89)."""
        pool = self._ensure_connected()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT d.id, d.description
                FROM decisions d
                JOIN sessions s ON d.session_id = s.id
                WHERE COALESCE(d.project_name, s.project_name) = $1
                  AND d.id NOT IN (
                      SELECT supersedes FROM decisions WHERE supersedes IS NOT NULL
                  )
                  AND d.retired_at IS NULL
                ORDER BY d.timestamp DESC
                LIMIT $2
                """,
                project_name,
                limit,
            )
        return [(row["id"], row["description"] or "") for row in rows]

    async def recent_learning_texts(
        self, project_name: str, category: str, limit: int
    ) -> list[tuple[str, str]]:
        """(id, learning_content) of recent live learnings for project+category (issue #89)."""
        pool = self._ensure_connected()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, learning_content
                FROM project_learnings
                WHERE project_name = $1
                  AND category = $2
                  AND id NOT IN (
                      SELECT supersedes FROM project_learnings
                      WHERE supersedes IS NOT NULL
                  )
                  AND retired_at IS NULL
                ORDER BY created_at DESC
                LIMIT $3
                """,
                project_name,
                category,
                limit,
            )
        return [(row["id"], row["learning_content"] or "") for row in rows]

    async def search_sessions(
        self,
        query: str,
        search_type: str = "fulltext",
        limit: int = 20,
        project_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search session summaries using PostgreSQL full-text search.

        Args:
            query: websearch syntax (words ANDed, OR, -negation,
                "quoted phrase")
            search_type: Type of search - "fulltext", "tag", "file", "learnings",
                or "decisions"
            limit: Maximum results to return
            project_name: Optional exact project filter

        Returns:
            List of dicts with session_id, title, snippet, relevance, project_name,
            project_path, started_at, tags
        """
        pool = self._ensure_connected()

        async with pool.acquire() as conn:
            if search_type == "decisions":
                # Search decisions table cross-project using PostgreSQL FTS.
                # JOIN with sessions to surface project_name/project_path.
                rows = await conn.fetch(
                    """
                    SELECT
                        d.id as session_id,
                        d.category as title,
                        ts_headline(
                            'english',
                            coalesce(d.description, ''),
                            websearch_to_tsquery('english', $1),
                            'MaxWords=50, MinWords=25, MaxFragments=1'
                        ) as snippet,
                        ts_rank(
                            to_tsvector(
                                'english',
                                coalesce(d.category, '') || ' ' ||
                                coalesce(d.description, '') || ' ' ||
                                coalesce(d.rationale, '')
                            ),
                            websearch_to_tsquery('english', $1)
                        ) as relevance,
                        COALESCE(d.project_name, s.project_name) AS project_name,
                        COALESCE(d.project_path, s.project_path) AS project_path,
                        d.timestamp as started_at,
                        d.summary as summary,
                        '[]'::jsonb as tags
                    FROM decisions d
                    JOIN sessions s ON d.session_id = s.id
                    WHERE to_tsvector(
                            'english',
                            coalesce(d.category, '') || ' ' ||
                            coalesce(d.description, '') || ' ' ||
                            coalesce(d.rationale, '')
                          )
                          @@ websearch_to_tsquery('english', $1)
                      AND d.id NOT IN (
                          SELECT supersedes FROM decisions WHERE supersedes IS NOT NULL
                      )
                      AND d.retired_at IS NULL
                      AND ($3::text IS NULL
                           OR COALESCE(d.project_name, s.project_name) = $3)
                    ORDER BY relevance DESC
                    LIMIT $2
                    """,
                    query,
                    limit,
                    project_name,
                )
            elif search_type == "learnings":
                # Search project_learnings table using PostgreSQL FTS
                rows = await conn.fetch(
                    """
                    SELECT
                        id as session_id,
                        id as learning_id,
                        category as title,
                        ts_headline(
                            'english',
                            coalesce(learning_content, ''),
                            websearch_to_tsquery('english', $1),
                            'MaxWords=50, MinWords=25, MaxFragments=1'
                        ) as snippet,
                        ts_rank(
                            to_tsvector(
                                'english',
                                coalesce(category, '') || ' ' ||
                                coalesce(trigger_context, '') || ' ' ||
                                coalesce(learning_content, '')
                            ),
                            websearch_to_tsquery('english', $1)
                        ) as relevance,
                        project_name,
                        project_path,
                        created_at as started_at,
                        summary,
                        '[]'::jsonb as tags
                    FROM project_learnings
                    WHERE to_tsvector(
                            'english',
                            coalesce(category, '') || ' ' ||
                            coalesce(trigger_context, '') || ' ' ||
                            coalesce(learning_content, '')
                          )
                          @@ websearch_to_tsquery('english', $1)
                      AND id NOT IN (
                          SELECT supersedes FROM project_learnings
                          WHERE supersedes IS NOT NULL
                      )
                      AND retired_at IS NULL
                      AND ($3::text IS NULL OR project_name = $3)
                    ORDER BY relevance DESC
                    LIMIT $2
                    """,
                    query,
                    limit,
                    project_name,
                )
            else:
                # PostgreSQL full-text search using to_tsvector and websearch_to_tsquery
                # Search in both title and summary_markdown fields
                # JOIN with sessions table to avoid N+1 query pattern
                rows = await conn.fetch(
                    """
                    SELECT
                        ss.session_id,
                        ss.title,
                        ss.summary_markdown as summary,
                        ss.tags,
                        ss.created_at,
                        COALESCE(ss.project_name, s.project_name) AS project_name,
                        COALESCE(ss.project_path, s.project_path) AS project_path,
                        s.started_at,
                        ts_rank(
                            to_tsvector(
                                'english',
                                coalesce(ss.title, '') || ' ' || coalesce(ss.summary_markdown, '')
                            ),
                            websearch_to_tsquery('english', $1)
                        ) as relevance,
                        ts_headline(
                            'english',
                            coalesce(ss.summary_markdown, ''),
                            websearch_to_tsquery('english', $1),
                            'MaxWords=50, MinWords=25, MaxFragments=1'
                        ) as snippet
                    FROM session_summaries ss
                    JOIN sessions s ON ss.session_id = s.id
                    WHERE to_tsvector(
                            'english',
                            coalesce(ss.title, '') || ' ' || coalesce(ss.summary_markdown, '')
                          )
                          @@ websearch_to_tsquery('english', $1)
                      AND ($3::text IS NULL
                           OR COALESCE(ss.project_name, s.project_name) = $3)
                    ORDER BY relevance DESC
                    LIMIT $2
                    """,
                    query,
                    limit,
                    project_name,
                )

        return [dict(row) for row in rows]


def _compute_schema_fingerprint() -> str:
    """sha256 over every DDL text initialize() can run, so any edit invalidates it."""
    digest = hashlib.sha256()
    for part in (
        PostgreSQLBackend.SCHEMA,
        _SCHEMA_VERSION_INSERT,
        str(PostgreSQLBackend.SCHEMA_VERSION),
        *_MIGRATIONS,
        _FINGERPRINT_TABLE_DDL,
    ):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


_SCHEMA_FINGERPRINT = _compute_schema_fingerprint()
