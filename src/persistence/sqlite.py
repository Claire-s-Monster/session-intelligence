"""
SQLite database backend for session persistence.

Optimal for:
- Development environments
- Single-user deployments
- Local testing

Uses WAL mode for better concurrent read access.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aiosqlite

from models.session_models import (
    INTERNAL_AGENT_NAMES,
    TERMINAL_EXECUTION_STATUSES,
    display_agent_key,
)
from utils.search_query import parse_search_query, to_fts5_query, to_sqlite_like_clause

from . import transfer
from .base import (
    DEFAULT_SQLITE_PATH,
    UPDATABLE_DECISION_FIELDS,
    UPDATABLE_LEARNING_FIELDS,
    BaseDatabaseBackend,
    execution_duration_ms,
    get_execution_max_age_hours,
    get_session_max_age_hours,
    walk_project_ancestors,
)
from .board_store import SqliteBoardTx, sqlite_board_schema, sqlite_ts

logger = logging.getLogger(__name__)

# session_summaries JSON columns. Decoded in exactly one place (#110): every
# summary reader goes through _decode_summary_row, so a column added here is
# decoded on all of them instead of on whichever site remembered it.
_SUMMARY_JSON_FIELDS = ("key_changes", "tags")


async def _backfill_name_seen_at(conn: aiosqlite.Connection) -> None:
    """Copy last_seen_at into the new name_seen_at column in canonical text form."""
    cursor = await conn.execute(
        "SELECT session_uuid, last_seen_at FROM board_sessions WHERE name_seen_at IS NULL"
    )
    found = await cursor.fetchall()
    await cursor.close()
    for session_uuid, last_seen_at in found:
        await conn.execute(
            "UPDATE board_sessions SET name_seen_at = ? WHERE session_uuid = ?",
            (sqlite_ts(last_seen_at), session_uuid),
        )


class SQLiteBackend(BaseDatabaseBackend):
    """SQLite database backend with async support for session persistence."""

    SCHEMA = """
    -- Schema version tracking
    CREATE TABLE IF NOT EXISTS schema_version (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL
    );

    -- Sessions table
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        last_seen_at TEXT,
        project_path TEXT NOT NULL,
        project_name TEXT,
        session_name TEXT,
        mode TEXT DEFAULT 'local',
        status TEXT DEFAULT 'active',
        metadata TEXT,
        performance_metrics TEXT,
        health_status TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_path);
    CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status);
    CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at);
    CREATE INDEX IF NOT EXISTS idx_sessions_session_name ON sessions(session_name);

    -- Decisions table with category index for filtering
    CREATE TABLE IF NOT EXISTS decisions (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        category TEXT,
        description TEXT NOT NULL,
        rationale TEXT,
        context TEXT,
        impact_level TEXT DEFAULT 'medium',
        artifacts TEXT,
        supersedes TEXT,
        summary TEXT,
        retired_at TEXT,
        retired_reason TEXT,
        project_name TEXT,                -- scope override (issue #244); NULL = session's
        project_path TEXT,                -- scope override (issue #244); NULL = session's
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_decisions_session ON decisions(session_id);
    CREATE INDEX IF NOT EXISTS idx_decisions_category ON decisions(category);
    CREATE INDEX IF NOT EXISTS idx_decisions_timestamp ON decisions(timestamp);

    -- Metrics table for time-series data
    CREATE TABLE IF NOT EXISTS metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        branch TEXT,
        timestamp TEXT NOT NULL,
        coverage REAL,
        complexity REAL,
        test_count INTEGER,
        agents_executed INTEGER,
        execution_time_ms INTEGER,
        custom_metrics TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_metrics_session ON metrics(session_id);
    CREATE INDEX IF NOT EXISTS idx_metrics_branch ON metrics(branch);
    CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON metrics(timestamp);

    -- Notes table for session notes
    CREATE TABLE IF NOT EXISTS notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        date TEXT NOT NULL,
        content TEXT NOT NULL,
        tags TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_notes_session ON notes(session_id);
    CREATE INDEX IF NOT EXISTS idx_notes_date ON notes(date);

    -- File operations tracking
    CREATE TABLE IF NOT EXISTS file_operations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        operation TEXT NOT NULL,
        file_path TEXT NOT NULL,
        lines_added INTEGER DEFAULT 0,
        lines_removed INTEGER DEFAULT 0,
        summary TEXT,
        tool_name TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_file_ops_session ON file_operations(session_id);

    -- Agent executions table
    CREATE TABLE IF NOT EXISTS agent_executions (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        agent_name TEXT NOT NULL,
        agent_type TEXT,
        started_at TEXT NOT NULL,
        completed_at TEXT,
        last_seen_at TEXT,
        status TEXT DEFAULT 'running',
        execution_steps TEXT,
        performance TEXT,
        errors TEXT,
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_agent_executions_session ON agent_executions(session_id);
    CREATE INDEX IF NOT EXISTS idx_agent_executions_agent ON agent_executions(agent_name);

    -- MCP session mapping table
    CREATE TABLE IF NOT EXISTS mcp_sessions (
        mcp_session_id TEXT PRIMARY KEY,
        engine_session_id TEXT,
        created_at TEXT NOT NULL,
        last_activity TEXT NOT NULL,
        client_info TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_mcp_sessions_engine ON mcp_sessions(engine_session_id);

    -- Session summaries table for narrative session documentation
    CREATE TABLE IF NOT EXISTS session_summaries (
        session_id TEXT PRIMARY KEY,
        title TEXT,
        summary_markdown TEXT,
        authored_body TEXT,
        key_changes TEXT,
        tags TEXT,
        created_at TEXT NOT NULL,
        project_name TEXT,                -- scope override (issue #244); NULL = session's
        project_path TEXT,                -- scope override (issue #244); NULL = session's
        FOREIGN KEY (session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_summaries_created ON session_summaries(created_at);

    -- Project-specific learnings (trial/error history)
    CREATE TABLE IF NOT EXISTS project_learnings (
        id TEXT PRIMARY KEY,
        project_path TEXT NOT NULL,
        project_name TEXT,                -- Project name for direct recall (added in v3)
        category TEXT NOT NULL,           -- 'error_fix', 'pattern', 'preference', 'workflow'
        trigger_context TEXT,             -- What situation triggers this knowledge
        learning_content TEXT NOT NULL,   -- The actual knowledge/solution
        source_session_id TEXT,           -- Which session created this
        success_count INTEGER DEFAULT 1,
        failure_count INTEGER DEFAULT 0,
        last_used TEXT,
        promoted_to_universal BOOLEAN DEFAULT FALSE,
        created_at TEXT NOT NULL,
        supersedes TEXT,
        summary TEXT,
        retired_at TEXT,
        retired_reason TEXT,
        FOREIGN KEY (source_session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_learnings_project ON project_learnings(project_path);
    CREATE INDEX IF NOT EXISTS idx_learnings_project_name ON project_learnings(project_name);
    CREATE INDEX IF NOT EXISTS idx_learnings_category ON project_learnings(category);
    CREATE INDEX IF NOT EXISTS idx_learnings_promoted ON project_learnings(promoted_to_universal);

    -- Error→Solution quick lookup
    CREATE TABLE IF NOT EXISTS error_solutions (
        id TEXT PRIMARY KEY,
        error_pattern TEXT NOT NULL,      -- Key phrases or regex
        error_hash TEXT,                  -- Hash for quick matching
        error_category TEXT,              -- 'compile', 'runtime', 'config', 'dependency'
        solution_steps TEXT NOT NULL,     -- JSON array of solution steps
        context_requirements TEXT,        -- When this solution applies (JSON)
        success_rate REAL DEFAULT 1.0,
        usage_count INTEGER DEFAULT 1,
        project_path TEXT,                -- NULL = universal, set = project-specific
        source_session_id TEXT,
        created_at TEXT NOT NULL,
        last_used TEXT,
        FOREIGN KEY (source_session_id) REFERENCES sessions(id)
    );

    CREATE INDEX IF NOT EXISTS idx_errors_hash ON error_solutions(error_hash);
    CREATE INDEX IF NOT EXISTS idx_errors_category ON error_solutions(error_category);
    CREATE INDEX IF NOT EXISTS idx_errors_project ON error_solutions(project_path);

    -- AGENTS TABLE (cross-session agent identity)
    CREATE TABLE IF NOT EXISTS agents (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        agent_type TEXT NOT NULL,
        display_name TEXT,
        description TEXT,
        metadata TEXT DEFAULT '{}',
        capabilities TEXT DEFAULT '[]',
        first_seen_at TEXT NOT NULL,
        last_active_at TEXT NOT NULL,
        total_executions INTEGER DEFAULT 0,
        total_decisions INTEGER DEFAULT 0,
        total_learnings INTEGER DEFAULT 0,
        total_notebooks INTEGER DEFAULT 0,
        is_active INTEGER DEFAULT 1
    );
    CREATE INDEX IF NOT EXISTS idx_agents_name ON agents(name);
    CREATE INDEX IF NOT EXISTS idx_agents_type ON agents(agent_type);

    -- AGENT_DECISIONS TABLE (decisions made by agents)
    CREATE TABLE IF NOT EXISTS agent_decisions (
        id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        description TEXT NOT NULL,
        rationale TEXT,
        category TEXT,
        impact_level TEXT DEFAULT 'medium',
        context TEXT DEFAULT '{}',
        artifacts TEXT DEFAULT '[]',
        source_session_id TEXT,
        source_project_path TEXT,
        outcome TEXT,
        outcome_notes TEXT,
        outcome_updated_at TEXT,
        FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_agent_decisions_agent ON agent_decisions(agent_id);
    CREATE INDEX IF NOT EXISTS idx_agent_decisions_category ON agent_decisions(category);
    CREATE INDEX IF NOT EXISTS idx_agent_decisions_timestamp ON agent_decisions(timestamp);

    -- AGENT_LEARNINGS TABLE (knowledge accumulated by agents)
    CREATE TABLE IF NOT EXISTS agent_learnings (
        id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        category TEXT NOT NULL,
        trigger_context TEXT,
        learning_content TEXT NOT NULL,
        applies_to TEXT DEFAULT '{}',
        success_count INTEGER DEFAULT 1,
        failure_count INTEGER DEFAULT 0,
        last_used_at TEXT,
        source_session_id TEXT,
        source_project_path TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_agent_learnings_agent ON agent_learnings(agent_id);
    CREATE INDEX IF NOT EXISTS idx_agent_learnings_category ON agent_learnings(category);

    -- AGENT_NOTEBOOKS TABLE (summary documents created by agents)
    CREATE TABLE IF NOT EXISTS agent_notebooks (
        id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        title TEXT NOT NULL,
        summary_markdown TEXT NOT NULL,
        notebook_type TEXT DEFAULT 'summary',
        tags TEXT DEFAULT '[]',
        key_insights TEXT DEFAULT '[]',
        related_sessions TEXT DEFAULT '[]',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        covers_from TEXT,
        covers_to TEXT,
        FOREIGN KEY (agent_id) REFERENCES agents(id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_agent_notebooks_agent ON agent_notebooks(agent_id);
    CREATE INDEX IF NOT EXISTS idx_agent_notebooks_type ON agent_notebooks(notebook_type);

    -- PROJECTS TABLE (issue #244: parent/child; parent_name is not an FK)
    CREATE TABLE IF NOT EXISTS projects (
        name TEXT PRIMARY KEY,
        parent_name TEXT,
        description TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_projects_parent ON projects(parent_name);
    """ + sqlite_board_schema()  # round-table board tables, rendered from one template

    # FTS5 schema must be created separately (cannot use IF NOT EXISTS with virtual tables)
    FTS_SCHEMA = """
    CREATE VIRTUAL TABLE IF NOT EXISTS session_search USING fts5(
        session_id UNINDEXED,
        title,
        summary,
        decisions,
        notes,
        tags,
        tokenize='porter unicode61'
    );
    """

    def __init__(self, db_path: str | None = None) -> None:
        """Initialize SQLite backend.

        Args:
            db_path: Path to SQLite database file.
                    Defaults to ~/.claude/session-intelligence/sessions.db.
                    Use ":memory:" for testing.
        """
        super().__init__()

        self.db_path: str | Path
        if db_path == ":memory:":
            self.db_path = db_path
        else:
            self.db_path = Path(db_path) if db_path else DEFAULT_SQLITE_PATH
            if isinstance(self.db_path, Path):
                self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._connection: aiosqlite.Connection | None = None
        # Serializes the read-then-replace of a session's FTS row (#285 review).
        self._reindex_lock = asyncio.Lock()
        # File databases: board transactions run on a connection of their own,
        # so a commit() by another coroutine on the shared connection can never
        # commit a half-applied board transaction. SQLite's own write lock
        # (BEGIN IMMEDIATE + busy timeout) serialises it against that connection.
        self._board_connection: aiosqlite.Connection | None = None
        # Serialises board transactions on their connection (and, for ":memory:",
        # where a second connection would open a different database, against
        # persist_batch on the shared one).
        self._board_lock = asyncio.Lock()

    @asynccontextmanager
    async def board_tx(self) -> AsyncIterator[SqliteBoardTx]:
        """One BEGIN IMMEDIATE transaction for the round-table board."""
        if self._connection is None:
            raise RuntimeError("Database not initialized. Call initialize() first.")
        dedicated = self._board_connection is not None
        conn = self._board_connection or self._connection
        async with self._board_lock:
            # ":memory:" only: the shared connection may hold another coroutine's
            # implicit transaction open across an await, so flush it and retry.
            for attempt in range(3):
                if conn.in_transaction and not dedicated:
                    await conn.commit()
                try:
                    await conn.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as exc:
                    if "within a transaction" not in str(exc) or attempt == 2:
                        raise
            try:
                yield SqliteBoardTx(conn)
            except BaseException:
                await conn.rollback()
                raise
            else:
                await conn.commit()

    async def initialize(self) -> None:
        """Initialize database connection and apply schema."""
        db_path = str(self.db_path) if isinstance(self.db_path, Path) else self.db_path
        self._connection = await aiosqlite.connect(db_path)
        self._connection.row_factory = aiosqlite.Row

        await self._connection.execute("PRAGMA busy_timeout=30000")

        # Enable WAL mode for better concurrent access. Switching the journal mode
        # needs an exclusive lock and SQLite skips the busy handler for it, so
        # concurrent first-time openers of one file must retry on "locked".
        for attempt in range(50):
            try:
                await self._connection.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or attempt == 49:
                    raise
                await asyncio.sleep(min(0.01 * (attempt + 1), 0.2))
        await self._connection.execute("PRAGMA foreign_keys=ON")
        await self._connection.execute("PRAGMA synchronous=NORMAL")

        # Apply schema
        await self._connection.executescript(self.SCHEMA)
        await self._connection.commit()

        # Create/upgrade the FTS5 index; best-effort, never fails initialization.
        await self._ensure_search_index()

        # Track schema version
        await self._connection.execute(
            "INSERT OR IGNORE INTO schema_version VALUES (?, ?)",
            (self.SCHEMA_VERSION, datetime.now(UTC).isoformat()),
        )
        await self._connection.commit()

        # Idempotent migration for existing databases: add session_name column
        try:
            await self._connection.execute("ALTER TABLE sessions ADD COLUMN session_name TEXT")
            await self._connection.commit()
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise

        # Add index for session_name (safe if already exists via SCHEMA)
        try:
            await self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_session_name ON sessions(session_name)"
            )
            await self._connection.commit()
        except Exception as e:
            logger.debug(f"session_name index creation: {e}")

        # Idempotent migration: add project_name column to project_learnings
        try:
            await self._connection.execute(
                "ALTER TABLE project_learnings ADD COLUMN project_name TEXT"
            )
            await self._connection.commit()
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise

        # Issue #87: idempotent migration for existing databases: add the
        # supersedes pointer used to retire corrected entries.
        try:
            await self._connection.execute("ALTER TABLE decisions ADD COLUMN supersedes TEXT")
            await self._connection.commit()
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise

        try:
            await self._connection.execute(
                "ALTER TABLE project_learnings ADD COLUMN supersedes TEXT"
            )
            await self._connection.commit()
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise

        # Issue #150: retired_at / retired_reason soft-retire columns.
        for _table in ("decisions", "project_learnings"):
            for _col in ("retired_at", "retired_reason"):
                try:
                    await self._connection.execute(f"ALTER TABLE {_table} ADD COLUMN {_col} TEXT")  # noqa: S608
                    await self._connection.commit()
                except Exception as e:
                    if "duplicate column" not in str(e).lower():
                        raise

        # Issue #86: optional one-line headline injected at session start.
        for _table in ("decisions", "project_learnings"):
            try:
                await self._connection.execute(f"ALTER TABLE {_table} ADD COLUMN summary TEXT")  # noqa: S608
                await self._connection.commit()
            except Exception as e:
                if "duplicate column" not in str(e).lower():
                    raise

        # Add index for project_name on project_learnings
        try:
            await self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_learnings_project_name "
                "ON project_learnings(project_name)"
            )
            await self._connection.commit()
        except Exception as e:
            logger.debug(f"project_learnings project_name index creation: {e}")

        # Issue #82: idempotent migration for existing databases: add
        # last_seen_at heartbeat column to sessions and agent_executions.
        # Immediately backfilled from the start-time column so existing rows
        # do not become more reap-able than they are today.
        try:
            await self._connection.execute("ALTER TABLE sessions ADD COLUMN last_seen_at TEXT")
            await self._connection.commit()
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise

        await self._connection.execute(
            "UPDATE sessions SET last_seen_at = started_at WHERE last_seen_at IS NULL"
        )
        await self._connection.commit()

        try:
            await self._connection.execute(
                "ALTER TABLE agent_executions ADD COLUMN last_seen_at TEXT"
            )
            await self._connection.commit()
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise

        await self._connection.execute(
            "UPDATE agent_executions SET last_seen_at = started_at WHERE last_seen_at IS NULL"
        )
        await self._connection.commit()

        # Issue #106: idempotent migration for existing databases: add the
        # caller-authored notebook body. Distinct from summary_markdown,
        # which is a regenerated snapshot.
        try:
            await self._connection.execute(
                "ALTER TABLE session_summaries ADD COLUMN authored_body TEXT"
            )
            await self._connection.commit()
        except Exception as e:
            if "duplicate column" not in str(e).lower():
                raise

        # Issue #244: per-entry scope override columns (NULL = follow the session).
        for _table in ("decisions", "session_summaries"):
            for _col in ("project_name", "project_path"):
                try:
                    await self._connection.execute(f"ALTER TABLE {_table} ADD COLUMN {_col} TEXT")  # noqa: S608
                    await self._connection.commit()
                except Exception as e:
                    if "duplicate column" not in str(e).lower():
                        raise

        # Board: handoff addressees, push bundling, delivery-lease and ack-key columns for
        # older databases. Check and ALTER run inside one write transaction, so two
        # processes upgrading the same file cannot both see the column missing.
        # name_seen_at is backfilled from last_seen_at once, when it is added
        # (name resolution has no read-time fallback a heartbeat could revive),
        # normalised to the canonical text form (sqlite_ts) so a legacy value
        # without fractional seconds cannot sort before a new claim at the same
        # instant.
        for _table, _col, _type, _backfill in (
            ("board_posts", "to_addresses", "TEXT", None),
            ("board_pushes", "bundled_into", "INTEGER", None),
            ("board_pushes", "leased_until", "TEXT", None),
            ("board_pushes", "origin_member_id", "INTEGER", None),
            ("board_members", "last_push_id", "INTEGER", None),
            ("board_sessions", "name_seen_at", "TEXT", _backfill_name_seen_at),
            ("board_boards", "parent_board_id", "INTEGER", None),
            ("board_sessions", "secret_hash", "TEXT", None),
        ):
            await self._add_column_serialised(_table, _col, _type, _backfill)
        conn = self._ensure_connected()
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_board_boards_parent ON board_boards(parent_board_id)"
        )
        await conn.commit()
        await self._normalise_board_session_times()

        if db_path != ":memory:":
            self._board_connection = await aiosqlite.connect(db_path, timeout=30.0)
            self._board_connection.row_factory = aiosqlite.Row
            await self._board_connection.execute("PRAGMA foreign_keys=ON")
            await self._board_connection.execute("PRAGMA busy_timeout=30000")

        self._is_connected = True
        logger.info(f"SQLite database initialized: {self.db_path}")

    async def _normalise_board_session_times(self) -> None:
        """Rewrite board_sessions timestamps to canonical text (sqlite_ts), idempotently.

        last_seen_at and name_seen_at are compared as text in SQL (<=, ordering),
        which only orders by instant in one format. Legacy rows (space separator,
        no fraction, other offsets) are rewritten once; canonical rows are left
        alone, so reruns write nothing. Runs in one BEGIN IMMEDIATE transaction.
        """
        conn = self._ensure_connected()
        if conn.in_transaction:
            await conn.commit()
        await conn.execute("BEGIN IMMEDIATE")
        try:
            cursor = await conn.execute(
                "SELECT session_uuid, last_seen_at, name_seen_at FROM board_sessions"
            )
            found = await cursor.fetchall()
            await cursor.close()
            for session_uuid, last_seen, name_seen in found:
                fixed = (sqlite_ts(last_seen), sqlite_ts(name_seen))
                if fixed != (last_seen, name_seen):
                    await conn.execute(
                        "UPDATE board_sessions SET last_seen_at = ?, name_seen_at = ? "
                        "WHERE session_uuid = ?",
                        (*fixed, session_uuid),
                    )
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()

    async def _add_column_serialised(
        self,
        table: str,
        column: str,
        col_type: str,
        backfill: Callable[[aiosqlite.Connection], Awaitable[None]] | None = None,
    ) -> None:
        """Add a column if missing, with the check and ALTER in one write transaction.

        `backfill` runs in the same transaction, only when the column was added.
        """
        conn = self._ensure_connected()
        if conn.in_transaction:
            await conn.commit()
        await conn.execute("BEGIN IMMEDIATE")
        try:
            cursor = await conn.execute(f"PRAGMA table_info({table})")
            existing = {row[1] for row in await cursor.fetchall()}
            await cursor.close()
            if column not in existing:
                await conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")  # noqa: S608
                if backfill is not None:
                    await backfill(conn)
        except BaseException:
            await conn.rollback()
            raise
        await conn.commit()

    async def close(self) -> None:
        """Close database connection."""
        if self._board_connection:
            await self._board_connection.close()
            self._board_connection = None
        if self._connection:
            # Checkpoint WAL before closing
            try:
                await self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except Exception as e:
                logger.warning(f"WAL checkpoint failed: {e}")

            await self._connection.close()
            self._connection = None
            self._is_connected = False
            logger.info("SQLite connection closed")

    def _ensure_connected(self) -> aiosqlite.Connection:
        """Return database connection or raise if not connected.

        Returns:
            The aiosqlite database connection.

        Raises:
            RuntimeError: If database not initialized.
        """
        if self._connection is None:
            raise RuntimeError("Database not initialized. Call initialize() first.")
        return self._connection

    def _decode_summary_row(self, row) -> dict[str, Any]:
        """Convert a session_summaries row, decoding its JSON columns (#110)."""
        result = dict(row)
        for field in _SUMMARY_JSON_FIELDS:
            result[field] = self._deserialize_json(result.get(field))
        return result

    # Session operations

    async def save_session(self, session_data: dict[str, Any]) -> None:
        """Save or update a session."""
        conn = self._ensure_connected()

        await self._save_session_on(conn, session_data)
        await conn.commit()

    async def persist_batch(
        self,
        sessions: list[dict[str, Any]],
        decisions: list[dict[str, Any]],
        executions: list[dict[str, Any]],
    ) -> None:
        """Write sessions, decisions and executions in ONE transaction (issue #190).

        Runs the same statements as the save_* methods on the shared connection
        with a single commit at the end; any failure rolls the whole batch back.
        """
        conn = self._ensure_connected()

        # Held for the whole batch so a board_tx cannot commit it half-written.
        async with self._board_lock:
            try:
                for session_data in sessions:
                    await self._save_session_on(conn, session_data)
                for decision_data in decisions:
                    await self._save_decision_on(conn, decision_data)
                for execution_data in executions:
                    await self._save_agent_execution_on(conn, execution_data)
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

        for session_id in {d["session_id"] for d in decisions}:
            await self._reindex_quietly(session_id)

    async def _save_session_on(
        self, conn: aiosqlite.Connection, session_data: dict[str, Any]
    ) -> None:
        """Upsert a session without committing; shared by save_session/persist_batch."""
        started_at = session_data.get("started") or session_data.get("started_at")

        await conn.execute(
            """
            INSERT OR REPLACE INTO sessions
            (id, started_at, ended_at, last_seen_at, project_path, project_name,
             session_name, mode, status, metadata, performance_metrics, health_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                session_data["id"],
                started_at,
                session_data.get("completed") or session_data.get("ended_at"),
                session_data.get("last_seen_at") or started_at,
                session_data.get("project_path", ""),
                session_data.get("project_name"),
                session_data.get("session_name"),
                session_data.get("mode", "local"),
                session_data.get("status", "active"),
                self._serialize_json(session_data.get("metadata", {})),
                self._serialize_json(session_data.get("performance_metrics", {})),
                self._serialize_json(session_data.get("health_status", {})),
            ),
        )

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get a session by ID."""
        conn = self._ensure_connected()

        cursor = await conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
        row = await cursor.fetchone()
        if row:
            return self._normalize_session_data(dict(row))
        return None

    async def list_successor_session_ids(self, session_id: str, limit: int = 20) -> list[str]:
        """IDs of sessions whose metadata.parent_session is ``session_id`` (issue #284)."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            "SELECT id FROM sessions WHERE json_extract(metadata, '$.parent_session') = ? "
            "ORDER BY started_at DESC, id DESC LIMIT ?",
            (session_id, limit),
        )
        return [row["id"] for row in await cursor.fetchall()]

    async def heal_session_project(
        self,
        session_id: str,
        project_path: str,
        project_name: str | None,
        server_cwd: str | None = None,
    ) -> bool:
        """Bind a healable session to a real path (issue #241)."""
        conn = self._ensure_connected()

        # A NULL server_cwd makes the cwd clause NULL (false) -- sentinel only.
        cwd_clause = "(project_path = ? AND metadata LIKE '%\"hook-bound\"%')"
        cursor = await conn.execute(
            f"""
            UPDATE sessions SET
                project_name = CASE
                    WHEN ? IS NOT NULL
                         AND (project_name IN ('_unbound_', 'unknown') OR {cwd_clause})
                    THEN ? ELSE project_name END,
                project_path = ?
            WHERE id = ?
              AND (project_path IS NULL OR project_path IN ('', '_unknown_')
                   OR {cwd_clause})
            """,  # noqa: S608 - cwd_clause is a constant
            (project_name, server_cwd, project_name, project_path, session_id, server_cwd),
        )
        await conn.commit()
        return cursor.rowcount > 0

    async def rebind_session_project(
        self,
        session_id: str,
        new_name: str,
        new_path: str | None,
        old_name: str | None,
        old_path: str | None,
    ) -> dict[str, int]:
        """Move a session and its old-scope entries to a new project (issue #281)."""
        conn = self._ensure_connected()
        counts: dict[str, int] = {}
        try:
            # Take the old scope from the stored row (see the PostgreSQL backend).
            cursor = await conn.execute(
                "SELECT project_name, project_path FROM sessions WHERE id = ?", (session_id,)
            )
            current = await cursor.fetchone()
            if current is not None:
                old_name, old_path = current["project_name"], current["project_path"]
            await conn.execute(
                "UPDATE sessions SET project_name = ?, "
                "project_path = COALESCE(?, project_path) WHERE id = ?",
                (new_name, new_path, session_id),
            )
            for table, session_col in transfer.REBIND_TABLES:
                cursor = await conn.execute(
                    f"UPDATE {table} SET project_name = ?, "  # noqa: S608 - constant table names
                    "project_path = CASE WHEN ? IS NOT NULL AND project_path = ? "
                    f"THEN ? ELSE project_path END WHERE {session_col} = ? AND "
                    "(project_name = ? OR (project_name IS NULL AND project_path = ?))",
                    (new_name, new_path, old_path, new_path, session_id, old_name, old_path),
                )
                counts[table] = cursor.rowcount
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise
        return counts

    async def set_project_parent(
        self, name: str, parent_name: str | None, description: str | None = None
    ) -> dict[str, Any]:
        """Upsert a projects row (issue #244 part 2)."""
        conn = self._ensure_connected()
        now = datetime.now(UTC).isoformat()
        await conn.execute(
            """
            INSERT INTO projects (name, parent_name, description, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                parent_name = excluded.parent_name,
                description = COALESCE(excluded.description, projects.description),
                updated_at = excluded.updated_at
            """,
            (name, parent_name, description, now, now),
        )
        await conn.commit()
        project = await self.get_project(name)
        assert project is not None
        return project

    async def get_project(self, name: str) -> dict[str, Any] | None:
        """Return the projects row for ``name`` or None."""
        conn = self._ensure_connected()
        cursor = await conn.execute(
            "SELECT name, parent_name, description, created_at, updated_at "
            "FROM projects WHERE name = ?",
            (name,),
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def get_project_ancestors(self, name: str) -> list[str]:
        """Return [parent, grandparent, ...] (depth-capped, cycle-safe)."""

        async def _parent(current: str) -> str | None:
            project = await self.get_project(current)
            return project["parent_name"] if project else None

        return await walk_project_ancestors(_parent, name)

    async def list_project_children(self, name: str) -> list[str]:
        """Return names of projects whose parent is ``name``."""
        conn = self._ensure_connected()
        cursor = await conn.execute(
            "SELECT name FROM projects WHERE parent_name = ? ORDER BY name", (name,)
        )
        return [row["name"] for row in await cursor.fetchall()]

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
        """Move entries between project scopes (issue #244 part 1)."""
        conn = self._ensure_connected()
        plan = transfer.plan_selections(
            decision_ids=decision_ids,
            learning_ids=learning_ids,
            notebook_session_ids=notebook_session_ids,
            session_id=session_id,
            from_project_name=from_project_name,
            from_project_path=from_project_path,
            since=since.isoformat() if since else None,
            until=until.isoformat() if until else None,
        )
        found: dict[tuple[str, str], dict[str, Any]] = {}
        for sel in plan:
            where, args = transfer.render(sel.cond, sel.params, "sqlite")
            cursor = await conn.execute(
                f"{transfer.SELECTS[sel.kind]} WHERE {where}",  # noqa: S608 - fixed templates
                args,
            )
            for row in await cursor.fetchall():
                found.setdefault((sel.kind, row["id"]), transfer.make_entry(sel.kind, dict(row)))
        entries, missing = transfer.finalize_entries(found, plan, max_entries)
        if not dry_run and entries:
            groups = transfer.split_for_apply(entries)
            statements = transfer.apply_statements(
                groups, target_project_name, target_project_path, "sqlite"
            )
            try:
                for sql, args in statements:
                    await conn.execute(sql, args)
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return transfer.build_result(dry_run, entries, missing)

    async def query_sessions(
        self,
        limit: int = 50,
        project_path: str | None = None,
        status: str | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query sessions with optional filters."""
        conn = self._ensure_connected()

        query = "SELECT * FROM sessions WHERE 1=1"
        params: list[Any] = []

        if project_path:
            query += " AND project_path = ?"
            params.append(project_path)
        if status:
            query += " AND status = ?"
            params.append(status)

        query += " ORDER BY started_at DESC, id DESC LIMIT ? OFFSET ?"
        params.append(limit)
        params.append(offset)

        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()
        return [self._normalize_session_data(dict(row)) for row in rows]

    async def get_active_session_for_project(self, project_path: str) -> dict[str, Any] | None:
        """Get the most recent active session for a project path.

        Issue #69: excludes sessions older than get_session_max_age_hours() so a
        session abandoned without an explicit finalize is not resurrected as the
        current session for new work. Issue #82: staleness is judged by
        COALESCE(last_seen_at, started_at) so a heartbeat-updated session is not
        excluded just because it started long ago.
        """
        conn = self._ensure_connected()
        cutoff = (datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())).isoformat()

        cursor = await conn.execute(
            """
            SELECT * FROM sessions
            WHERE project_path = ? AND status = 'active'
              AND COALESCE(last_seen_at, started_at) >= ?
            ORDER BY started_at DESC
            LIMIT 1
            """,
            (project_path, cutoff),
        )
        row = await cursor.fetchone()
        if row:
            return self._normalize_session_data(dict(row))
        return None

    async def reap_abandoned_sessions(self, older_than_hours: int | None = None) -> int:
        """Flip stale 'active' sessions to 'abandoned'. Returns rows affected.

        Issue #69: run once at server startup so no process resurrects a
        months-old 'active' session via get_active_session_for_project /
        find_recent_session_by_project. Uses 'abandoned', not 'completed', so
        the data stays honest about never having been finalized. Issue #82:
        staleness is judged by COALESCE(last_seen_at, started_at), matching
        the read guard, so a heartbeat-updated session is not reaped early.
        """
        conn = self._ensure_connected()
        hours = older_than_hours if older_than_hours is not None else get_session_max_age_hours()
        cutoff = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()

        cursor = await conn.execute(
            """
            UPDATE sessions
            SET status = 'abandoned'
            WHERE status = 'active' AND COALESCE(last_seen_at, started_at) < ?
            """,
            (cutoff,),
        )
        await conn.commit()
        return cursor.rowcount

    async def reap_stale_executions(self, older_than_hours: int | None = None) -> int:
        """Flip stale 'running' agent_executions to 'abandoned'. Returns rows affected.

        Issue #70: see postgresql.py counterpart for rationale. Run once at
        server startup, alongside reap_abandoned_sessions. Issue #82:
        staleness is judged by COALESCE(last_seen_at, started_at).
        Issue #208: rows for INTERNAL_AGENT_NAMES never get agent_stop by
        design, so they become 'indeterminate' instead of 'abandoned'.
        """
        conn = self._ensure_connected()
        hours = older_than_hours if older_than_hours is not None else get_execution_max_age_hours()
        cutoff = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
        now = datetime.now(UTC).isoformat()
        internal = sorted(INTERNAL_AGENT_NAMES)
        placeholders = ", ".join("?" for _ in internal)

        cursor = await conn.execute(
            f"""
            UPDATE agent_executions
            SET status = CASE WHEN agent_name IN ({placeholders})
                              THEN 'indeterminate' ELSE 'abandoned' END,
                completed_at = COALESCE(completed_at, ?)
            WHERE status = 'running' AND COALESCE(last_seen_at, started_at) < ?
            """,  # noqa: S608 -- placeholders are "?" only; names are bound
            (*internal, now, cutoff),
        )
        await conn.commit()
        return cursor.rowcount

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session by ID."""
        conn = self._ensure_connected()

        # Delete related records first (cascade)
        await conn.execute("DELETE FROM decisions WHERE session_id = ?", (session_id,))
        await conn.execute("DELETE FROM metrics WHERE session_id = ?", (session_id,))
        await conn.execute("DELETE FROM notes WHERE session_id = ?", (session_id,))
        await conn.execute("DELETE FROM file_operations WHERE session_id = ?", (session_id,))
        await conn.execute("DELETE FROM agent_executions WHERE session_id = ?", (session_id,))

        cursor = await conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        deleted = cursor.rowcount > 0
        try:  # a reused session id must not inherit the old FTS row
            await conn.execute("DELETE FROM session_search WHERE session_id = ?", (session_id,))
        except aiosqlite.OperationalError:
            pass  # index table absent (setup skipped)
        await conn.commit()
        return deleted

    async def find_session_by_name(
        self, session_name: str, project_name: str | None = None
    ) -> dict[str, Any] | None:
        """Find a session by its human-readable name, optionally scoped to a project.

        Returns the most-recent match (ORDER BY started_at DESC LIMIT 1), or None
        if no session with that name exists. When project_name is provided, only
        sessions belonging to that project are considered.
        """
        conn = self._ensure_connected()

        if project_name is not None:
            cursor = await conn.execute(
                """
                SELECT * FROM sessions
                WHERE session_name = ? AND project_name = ?
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (session_name, project_name),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT * FROM sessions
                WHERE session_name = ?
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (session_name,),
            )

        row = await cursor.fetchone()
        if row:
            return self._normalize_session_data(dict(row))
        return None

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
        conn = self._ensure_connected()

        if status == "active":
            cutoff = (datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())).isoformat()
            cursor = await conn.execute(
                """
                SELECT * FROM sessions
                WHERE project_name = ? AND status = ?
                  AND COALESCE(last_seen_at, started_at) >= ?
                  AND (? IS NULL OR project_path = ?)
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (project_name, status, cutoff, project_path, project_path),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT * FROM sessions
                WHERE project_name = ? AND status = ?
                  AND (? IS NULL OR project_path = ?)
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (project_name, status, project_path, project_path),
            )

        row = await cursor.fetchone()
        if row:
            return self._normalize_session_data(dict(row))
        return None

    async def find_active_sessions_by_project(
        self, project_name: str, project_path: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """All non-stale active sessions of a project, newest first (#282).

        Same WHERE as find_recent_session_by_project(status='active'), but
        returns every candidate so a writer can refuse to guess among several.
        """
        conn = self._ensure_connected()
        cutoff = (datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())).isoformat()
        cursor = await conn.execute(
            """
            SELECT * FROM sessions
            WHERE project_name = ? AND status = 'active'
              AND COALESCE(last_seen_at, started_at) >= ?
              AND (? IS NULL OR project_path = ?)
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (project_name, cutoff, project_path, project_path, limit),
        )
        rows = await cursor.fetchall()
        return [self._normalize_session_data(dict(r)) for r in rows]

    async def count_recent_sessions_by_project(
        self, project_name: str, status: str = "active", project_path: str | None = None
    ) -> int:
        """Count the sessions find_recent_session_by_project would choose among.

        Same WHERE as that lookup (including the active-status staleness
        cutoff), so a count > 1 means its LIMIT 1 pick was a guess.
        """
        conn = self._ensure_connected()
        params: list[Any] = [project_name, status]
        sql = "SELECT COUNT(*) FROM sessions WHERE project_name = ? AND status = ?"
        if status == "active":
            cutoff = (datetime.now(UTC) - timedelta(hours=get_session_max_age_hours())).isoformat()
            sql += " AND COALESCE(last_seen_at, started_at) >= ?"
            params.append(cutoff)
        sql += " AND (? IS NULL OR project_path = ?)"
        params += [project_path, project_path]
        cursor = await conn.execute(sql, params)
        row = await cursor.fetchone()
        return int(row[0]) if row else 0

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
        conn = self._ensure_connected()

        cursor = await conn.execute(
            """
            SELECT project_path FROM sessions
            WHERE project_name = ?
              AND project_path IS NOT NULL
              AND project_path NOT IN ('_unknown_', '_unbound_')
              AND project_path LIKE '/%'
            ORDER BY started_at DESC
            LIMIT 1
            """,
            (project_name,),
        )
        row = await cursor.fetchone()
        return row["project_path"] if row else None

    # Decision operations

    async def save_decision(self, decision_data: dict[str, Any]) -> None:
        """Save a decision."""
        conn = self._ensure_connected()

        await self._save_decision_on(conn, decision_data)
        await conn.commit()
        await self._reindex_quietly(decision_data["session_id"])

    async def _save_decision_on(
        self, conn: aiosqlite.Connection, decision_data: dict[str, Any]
    ) -> None:
        """Upsert a decision without committing; shared by save_decision/persist_batch."""
        await conn.execute(
            """
            INSERT INTO decisions
            (id, session_id, timestamp, category, description, rationale,
             context, impact_level, artifacts, supersedes, summary)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                description = excluded.description,
                rationale = excluded.rationale,
                context = excluded.context,
                supersedes = COALESCE(excluded.supersedes, decisions.supersedes),
                summary = COALESCE(excluded.summary, decisions.summary)
        """,
            (
                decision_data.get("decision_id") or decision_data.get("id"),
                decision_data["session_id"],
                decision_data.get("timestamp", self._get_timestamp()),
                decision_data.get("category"),
                decision_data.get("description") or decision_data.get("decision", ""),
                decision_data.get("rationale"),
                self._serialize_json(decision_data.get("context", {})),
                decision_data.get("impact_level", "medium"),
                self._serialize_json(decision_data.get("artifacts", [])),
                decision_data.get("supersedes"),
                decision_data.get("summary"),
            ),
        )

    async def query_decisions_by_category(
        self, category: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Query decisions by category across sessions."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            """
            SELECT d.id, d.session_id, d.timestamp, d.category, d.description,
                   d.rationale, d.context, d.impact_level, d.artifacts, d.supersedes,
                   d.summary, d.retired_at, d.retired_reason,
                   COALESCE(d.project_name, s.project_name) AS project_name
            FROM decisions d
            JOIN sessions s ON d.session_id = s.id
            WHERE d.category = ?
            ORDER BY d.timestamp DESC, d.id DESC
            LIMIT ? OFFSET ?
        """,
            (category, limit, offset),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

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
        Matches the ISO-text cutoff-comparison convention used elsewhere
        in this module (e.g. recall_project, get_agent_usage_stats):
        compute the cutoff in Python and compare as text, rather than
        SQLite's datetime('now', ...) modifiers.
        """
        if since_days is not None and since_days < 1:
            raise ValueError("since_days must be >= 1")

        conn = self._ensure_connected()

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

        params: list[Any] = [session_id]
        since_clause = ""
        if since_days is not None:
            cutoff = (datetime.now(UTC) - timedelta(days=since_days)).isoformat()
            since_clause = "AND timestamp >= ?"
            params.append(cutoff)

        params.extend([limit, offset])

        cursor = await conn.execute(
            f"""
            SELECT * FROM decisions
            WHERE session_id = ?
              {supersede_clause}
              {since_clause}
            ORDER BY timestamp DESC, id DESC
            LIMIT ? OFFSET ?
        """,
            params,
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    # Metrics operations

    async def save_metrics(self, metrics_data: dict[str, Any]) -> None:
        """Save metrics snapshot."""
        conn = self._ensure_connected()

        await conn.execute(
            """
            INSERT INTO metrics
            (session_id, branch, timestamp, coverage, complexity, test_count,
             agents_executed, execution_time_ms, custom_metrics)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                metrics_data["session_id"],
                metrics_data.get("branch"),
                metrics_data.get("timestamp", self._get_timestamp()),
                metrics_data.get("coverage"),
                metrics_data.get("complexity"),
                metrics_data.get("test_count"),
                metrics_data.get("agents_executed"),
                metrics_data.get("execution_time_ms"),
                self._serialize_json(metrics_data.get("custom_metrics", {})),
            ),
        )
        await conn.commit()

    async def query_metrics_by_branch(self, branch: str, limit: int = 100) -> list[dict[str, Any]]:
        """Query metrics by branch across sessions."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            """
            SELECT * FROM metrics
            WHERE branch = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """,
            (branch, limit),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def query_metrics_by_session(
        self, session_id: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Query metrics for a specific session."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            """
            SELECT * FROM metrics
            WHERE session_id = ?
            ORDER BY timestamp DESC, id DESC
            LIMIT ? OFFSET ?
        """,
            (session_id, limit, offset),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    # Notes operations

    async def save_note(self, note_data: dict[str, Any]) -> None:
        """Save a session note.

        Idempotent when note_data carries a non-None "id": the row is
        upserted by id (SQLite AUTOINCREMENT bookkeeping in sqlite_sequence
        is updated automatically on explicit-id inserts, so no sequence
        resync is needed here, unlike PostgreSQL's SERIAL). Without an "id"
        this is a plain insert, preserving prior behaviour for normal note
        creation — two id-less notes with identical content still produce
        two rows.
        """
        conn = self._ensure_connected()

        note_id = note_data.get("id")
        if note_id is not None:
            await conn.execute(
                """
                INSERT OR REPLACE INTO notes (id, session_id, date, content, tags)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    note_id,
                    note_data["session_id"],
                    note_data.get("date", datetime.now().strftime("%Y-%m-%d")),
                    note_data["content"],
                    self._serialize_json(note_data.get("tags", [])),
                ),
            )
        else:
            await conn.execute(
                """
                INSERT INTO notes (session_id, date, content, tags)
                VALUES (?, ?, ?, ?)
            """,
                (
                    note_data["session_id"],
                    note_data.get("date", datetime.now().strftime("%Y-%m-%d")),
                    note_data["content"],
                    self._serialize_json(note_data.get("tags", [])),
                ),
            )
        await conn.commit()
        await self._reindex_quietly(note_data["session_id"])

    async def query_notes_by_date(self, date: str, limit: int = 100) -> list[dict[str, Any]]:
        """Query notes by date across sessions."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            """
            SELECT n.*, s.project_name
            FROM notes n
            JOIN sessions s ON n.session_id = s.id
            WHERE n.date = ?
            ORDER BY n.id DESC
            LIMIT ?
        """,
            (date, limit),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def query_notes(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """Query notes across all sessions, ordered by id. Not joined to sessions,
        so orphaned notes (missing session row) are still returned."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            "SELECT * FROM notes ORDER BY id LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    # File operations tracking

    async def save_file_operation(self, file_op_data: dict[str, Any]) -> None:
        """Save a file operation record."""
        conn = self._ensure_connected()

        await conn.execute(
            """
            INSERT INTO file_operations
            (session_id, timestamp, operation, file_path, lines_added, lines_removed,
             summary, tool_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                file_op_data["session_id"],
                file_op_data.get("timestamp", self._get_timestamp()),
                file_op_data["operation"],
                file_op_data["file_path"],
                file_op_data.get("lines_added", 0),
                file_op_data.get("lines_removed", 0),
                file_op_data.get("summary"),
                file_op_data.get("tool_name"),
            ),
        )
        await conn.commit()

    async def query_file_operations_by_session(
        self, session_id: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Query file operations for a specific session."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            """
            SELECT * FROM file_operations
            WHERE session_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """,
            (session_id, limit),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    # Session summaries (notebooks)

    async def save_session_summary(self, summary_data: dict[str, Any]) -> None:
        """Save or update a session summary/notebook."""
        conn = self._ensure_connected()

        # INSERT OR REPLACE deletes and re-inserts the whole row, which would
        # null authored_body on every regeneration since it is absent from
        # callers that only refresh the derived snapshot. Use a real upsert
        # instead so authored_body survives regeneration.
        await conn.execute(
            """
            INSERT INTO session_summaries
            (session_id, title, summary_markdown, authored_body, key_changes, tags, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                title = excluded.title,
                summary_markdown = excluded.summary_markdown,
                authored_body = COALESCE(excluded.authored_body, session_summaries.authored_body),
                key_changes = excluded.key_changes,
                tags = excluded.tags,
                created_at = excluded.created_at
            """,
            (
                summary_data["session_id"],
                summary_data.get("title"),
                summary_data.get("summary_markdown"),
                summary_data.get("authored_body"),
                json.dumps(summary_data.get("key_changes", [])),
                json.dumps(summary_data.get("tags", [])),
                summary_data.get("created_at", self._get_timestamp()),
            ),
        )
        await conn.commit()
        await self._reindex_quietly(summary_data["session_id"])

    async def insert_session_summary_if_absent(self, summary_data: dict[str, Any]) -> bool:
        """Insert a notebook row unless one exists; True only when this call inserted."""
        async with self.board_tx() as tx:
            inserted = await tx.execute(
                "INSERT INTO session_summaries "
                "(session_id, title, summary_markdown, authored_body, key_changes, tags, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO NOTHING",
                summary_data["session_id"],
                summary_data.get("title"),
                summary_data.get("summary_markdown"),
                summary_data.get("authored_body"),
                json.dumps(summary_data.get("key_changes", [])),
                json.dumps(summary_data.get("tags", [])),
                summary_data.get("created_at", self._get_timestamp()),
            )
        if inserted > 0:
            await self._reindex_quietly(summary_data["session_id"])
        return inserted > 0

    async def modify_session_summary_body(
        self,
        session_id: str,
        compose: Callable[[str | None], tuple[str | None, Any]],
        title: str | None = None,
    ) -> tuple[bool, Any]:
        """Atomically read-modify-write authored_body in one BEGIN IMMEDIATE tx.

        ``compose(existing_body)`` returns ``(new_body, extra)``; a ``None``
        new_body writes nothing. Returns ``(row_found, extra)``.
        """
        written = False
        async with self.board_tx() as tx:
            row = await tx.fetchrow(
                "SELECT authored_body FROM session_summaries WHERE session_id = ?",
                session_id,
            )
            if row is None:
                return False, None
            new_body, extra = compose(row["authored_body"])
            if new_body is not None:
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
                written = True
        if written:
            await self._reindex_quietly(session_id)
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

        conn = self._ensure_connected()

        set_clauses = []
        params: list[Any] = []
        if authored_body is not None:
            set_clauses.append("authored_body = ?")
            params.append(authored_body)
        if title is not None:
            set_clauses.append("title = ?")
            params.append(title)
        params.append(session_id)

        cursor = await conn.execute(
            f"UPDATE session_summaries SET {', '.join(set_clauses)} WHERE session_id = ?",
            tuple(params),
        )
        await conn.commit()
        updated = cursor.rowcount > 0
        if updated:
            await self._reindex_quietly(session_id)
        return updated

    async def get_session_summary(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve a session summary by session ID."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            "SELECT * FROM session_summaries WHERE session_id = ?",
            (session_id,),
        )
        row = await cursor.fetchone()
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
        conn = self._ensure_connected()

        conditions: list[str] = []
        params: list[Any] = []
        if tags:
            conditions.append("EXISTS (SELECT 1 FROM json_each(ss.tags) WHERE value = ?)")
            params.append(tags[0])  # Match first tag
        if project_name:
            conditions.append("COALESCE(ss.project_name, s.project_name) = ?")
            params.append(project_name)
        if session_id is not None:
            conditions.append("ss.session_id = ?")
            params.append(session_id)
        if title is not None:
            escaped = title.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append("LOWER(ss.title) LIKE LOWER(?) ESCAPE '\\'")
            params.append(f"%{escaped}%")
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
            LIMIT ?
        """  # noqa: S608 -- only fixed clause text is interpolated; values are bound params

        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()
        return [self._decode_summary_row(row) for row in rows]

    # Agent execution operations

    async def save_agent_execution(self, execution_data: dict[str, Any]) -> None:
        """Save agent execution record.

        Accepts either raw DB-column-shaped dicts (id/started_at/completed_at)
        or Pydantic AgentExecution.model_dump() shaped dicts
        (execution_id/started/completed). See postgresql.py counterpart for
        the same normalisation rationale.
        """
        conn = self._ensure_connected()

        await self._save_agent_execution_on(conn, execution_data)
        await conn.commit()

    async def _save_agent_execution_on(
        self, conn: aiosqlite.Connection, execution_data: dict[str, Any]
    ) -> None:
        """Upsert an execution without committing; shared by save_agent_execution/persist_batch."""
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
        completed_at = execution_data.get("completed_at") or execution_data.get("completed")
        last_seen_at = execution_data.get("last_seen_at") or started_at

        await conn.execute(
            """
            INSERT OR REPLACE INTO agent_executions
            (id, session_id, agent_name, agent_type, started_at, completed_at,
             last_seen_at, status, execution_steps, performance, errors)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                execution_id,
                execution_data["session_id"],
                execution_data["agent_name"],
                execution_data.get("agent_type"),
                started_at,
                completed_at,
                last_seen_at,
                str(execution_data.get("status", "running")),
                self._serialize_json(execution_data.get("execution_steps", [])),
                self._serialize_json(execution_data.get("performance", {})),
                self._serialize_json(execution_data.get("errors", [])),
            ),
        )

    async def query_agent_executions(
        self,
        session_id: str | None = None,
        agent_name: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Query agent executions with optional filters."""
        conn = self._ensure_connected()

        query = "SELECT * FROM agent_executions WHERE 1=1"
        params: list[Any] = []

        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        if agent_name:
            query += " AND agent_name = ?"
            params.append(agent_name)

        query += " ORDER BY started_at DESC, id DESC LIMIT ? OFFSET ?"
        params.append(limit)
        params.append(offset)

        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_agent_stats(self, time_window_hours: int = 168) -> dict[str, Any]:
        """Return per-agent-type usage statistics over the last time_window_hours hours.

        Queries the agent_executions table directly (not the sessions JSON blob),
        aggregates by agent_type, and returns sorted by invocations descending.

        Returns a dict with "total_sessions_scanned" (int) and "agents" (list).
        See postgresql.py counterpart for why this isn't a bare per-row sentinel.

        Issue #171: rows with status 'indeterminate' (ExecutionStatus.INDETERMINATE
        in models/session_models.py) are neither a success nor a failure, so
        they are excluded from "invocations"/"successes"/"failures" and from
        the average duration, mirroring how 'abandoned' is already excluded
        via the WHERE clause below. Each agent's indeterminate count is still
        reported separately (per-agent "indeterminate" key).

        Issue #179: avg_duration_ms uses a positive performance-blob duration
        when present, else falls back to completed_at - started_at (see
        base.execution_duration_ms); rows with neither contribute nothing.
        """
        from datetime import timedelta

        conn = self._ensure_connected()

        cutoff = (datetime.now(UTC) - timedelta(hours=time_window_hours)).isoformat()

        cursor = await conn.execute(
            """
            SELECT agent_type, agent_name, status, performance, started_at, completed_at
            FROM agent_executions
            WHERE started_at >= ? AND status IS NOT 'abandoned'
            ORDER BY started_at DESC
            """,
            (cutoff,),
        )
        rows = await cursor.fetchall()

        # Count sessions in the window for context
        session_cursor = await conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE started_at >= ?",
            (cutoff,),
        )
        session_row = await session_cursor.fetchone()
        total_sessions = session_row[0] if session_row else 0

        # Aggregate by agent_type (fall back to agent_name if type is NULL)
        stats_map: dict[str, dict[str, Any]] = {}
        for row in rows:
            row_dict = dict(row)
            agent_type = display_agent_key(row_dict.get("agent_type"), row_dict.get("agent_name"))
            status = row_dict.get("status") or ""
            started_at = row_dict.get("started_at") or ""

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
                    "last_used": started_at,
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
            if started_at > entry["last_used"]:
                entry["last_used"] = started_at

        # Build final list
        result = []
        for entry in stats_map.values():
            invocations = entry["invocations"]
            dur_count = entry["duration_ms_count"]
            avg_duration_ms = (
                round(entry["duration_ms_total"] / dur_count, 1) if dur_count > 0 else None
            )
            result.append(
                {
                    "agent_type": entry["agent_type"],
                    "invocations": invocations,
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

    async def save_mcp_session(self, mcp_session_data: dict[str, Any]) -> None:
        """Save MCP session mapping."""
        conn = self._ensure_connected()

        await conn.execute(
            """
            INSERT OR REPLACE INTO mcp_sessions
            (mcp_session_id, engine_session_id, created_at, last_activity, client_info)
            VALUES (?, ?, ?, ?, ?)
        """,
            (
                mcp_session_data["mcp_session_id"],
                mcp_session_data.get("engine_session_id"),
                mcp_session_data.get("created_at", self._get_timestamp()),
                mcp_session_data.get("last_activity", self._get_timestamp()),
                self._serialize_json(mcp_session_data.get("client_info", {})),
            ),
        )
        await conn.commit()

    async def get_mcp_session(self, mcp_session_id: str) -> dict[str, Any] | None:
        """Get MCP session by ID."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            "SELECT * FROM mcp_sessions WHERE mcp_session_id = ?",
            (mcp_session_id,),
        )
        row = await cursor.fetchone()
        if row:
            return dict(row)
        return None

    async def update_mcp_session_activity(self, mcp_session_id: str) -> None:
        """Update last activity timestamp for MCP session."""
        conn = self._ensure_connected()

        await conn.execute(
            "UPDATE mcp_sessions SET last_activity = ? WHERE mcp_session_id = ?",
            (self._get_timestamp(), mcp_session_id),
        )
        await conn.commit()

    async def link_mcp_to_engine_session(self, mcp_session_id: str, engine_session_id: str) -> None:
        """Link MCP session to engine session."""
        conn = self._ensure_connected()

        await conn.execute(
            "UPDATE mcp_sessions SET engine_session_id = ? WHERE mcp_session_id = ?",
            (engine_session_id, mcp_session_id),
        )
        await conn.commit()

    async def delete_stale_mcp_sessions(self, older_than: timedelta, batch_size: int = 1000) -> int:
        """Delete mcp_sessions idle longer than ``older_than``, in batches (issue #174)."""
        conn = self._ensure_connected()
        cutoff = (datetime.now(UTC) - older_than).isoformat()
        total = 0
        while True:
            cursor = await conn.execute(
                """
                DELETE FROM mcp_sessions WHERE mcp_session_id IN (
                    SELECT mcp_session_id FROM mcp_sessions
                    WHERE last_activity < ? LIMIT ?
                )
                """,
                (cutoff, batch_size),
            )
            await conn.commit()
            deleted = cursor.rowcount
            total += deleted
            if deleted < batch_size:
                return total

    async def query_mcp_sessions(self, limit: int = 1000, offset: int = 0) -> list[dict[str, Any]]:
        """Query MCP session mappings, ordered by mcp_session_id (the primary key)."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            "SELECT * FROM mcp_sessions ORDER BY mcp_session_id LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    # Duplicate methods removed - see lines 692-732 for session summary operations

    async def query_summaries_by_tag(self, tag: str, limit: int = 50) -> list[dict[str, Any]]:
        """Query session summaries that contain a specific tag."""
        conn = self._ensure_connected()

        # SQLite JSON search using json_each
        cursor = await conn.execute(
            """
            SELECT ss.session_id, ss.title, ss.summary_markdown, ss.authored_body,
                   ss.key_changes, ss.tags, ss.created_at,
                   COALESCE(ss.project_name, s.project_name) AS project_name,
                   COALESCE(ss.project_path, s.project_path) AS project_path
            FROM session_summaries ss
            JOIN sessions s ON ss.session_id = s.id
            WHERE EXISTS (
                SELECT 1 FROM json_each(ss.tags) WHERE value = ?
            )
            ORDER BY ss.created_at DESC
            LIMIT ?
        """,
            (tag, limit),
        )
        rows = await cursor.fetchall()
        return [self._decode_summary_row(row) for row in rows]

    async def query_recent_summaries(self, limit: int = 20) -> list[dict[str, Any]]:
        """Get most recent session summaries."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            """
            SELECT ss.session_id, ss.title, ss.summary_markdown, ss.authored_body,
                   ss.key_changes, ss.tags, ss.created_at,
                   COALESCE(ss.project_name, s.project_name) AS project_name,
                   COALESCE(ss.project_path, s.project_path) AS project_path
            FROM session_summaries ss
            JOIN sessions s ON ss.session_id = s.id
            ORDER BY ss.created_at DESC
            LIMIT ?
        """,
            (limit,),
        )
        rows = await cursor.fetchall()
        return [self._decode_summary_row(row) for row in rows]

    # Agent system operations

    async def save_agent(self, agent_data: dict[str, Any]) -> None:
        """Save or update an agent."""
        conn = self._ensure_connected()

        await conn.execute(
            """
            INSERT OR REPLACE INTO agents
            (id, name, agent_type, display_name, description, metadata, capabilities,
             first_seen_at, last_active_at, total_executions, total_decisions,
             total_learnings, total_notebooks, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                agent_data["id"],
                agent_data["name"],
                agent_data["agent_type"],
                agent_data.get("display_name"),
                agent_data.get("description"),
                self._serialize_json(agent_data.get("metadata", {})),
                self._serialize_json(agent_data.get("capabilities", [])),
                agent_data.get("first_seen_at", self._get_timestamp()),
                agent_data.get("last_active_at", self._get_timestamp()),
                agent_data.get("total_executions", 0),
                agent_data.get("total_decisions", 0),
                agent_data.get("total_learnings", 0),
                agent_data.get("total_notebooks", 0),
                1 if agent_data.get("is_active", True) else 0,
            ),
        )
        await conn.commit()

    async def get_agent(self, agent_id: str) -> dict[str, Any] | None:
        """Get an agent by ID."""
        conn = self._ensure_connected()

        cursor = await conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,))
        row = await cursor.fetchone()
        if row:
            result = dict(row)
            result["metadata"] = self._deserialize_json(result.get("metadata"))
            result["capabilities"] = self._deserialize_json(result.get("capabilities"))
            result["is_active"] = bool(result.get("is_active", 1))
            return result
        return None

    async def get_agent_by_name(self, name: str) -> dict[str, Any] | None:
        """Get an agent by unique name."""
        conn = self._ensure_connected()

        cursor = await conn.execute("SELECT * FROM agents WHERE name = ?", (name,))
        row = await cursor.fetchone()
        if row:
            result = dict(row)
            result["metadata"] = self._deserialize_json(result.get("metadata"))
            result["capabilities"] = self._deserialize_json(result.get("capabilities"))
            result["is_active"] = bool(result.get("is_active", 1))
            return result
        return None

    async def update_agent_stats(self, agent_id: str, stat_type: str) -> None:
        """Increment a stat counter for an agent.

        Args:
            agent_id: The agent ID
            stat_type: One of 'executions', 'decisions', 'learnings', 'notebooks'
        """
        conn = self._ensure_connected()

        valid_stats = {"executions", "decisions", "learnings", "notebooks"}
        if stat_type not in valid_stats:
            raise ValueError(f"Invalid stat_type: {stat_type}. Must be one of {valid_stats}")

        column = f"total_{stat_type}"
        now = self._get_timestamp()

        await conn.execute(
            f"""
            UPDATE agents
            SET {column} = {column} + 1, last_active_at = ?
            WHERE id = ?
            """,
            (now, agent_id),
        )
        await conn.commit()

    async def save_agent_decision(self, decision_data: dict[str, Any]) -> None:
        """Save an agent decision."""
        conn = self._ensure_connected()

        await conn.execute(
            """
            INSERT INTO agent_decisions
            (id, agent_id, timestamp, description, rationale, category, impact_level,
             context, artifacts, source_session_id, source_project_path,
             outcome, outcome_notes, outcome_updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_data["id"],
                decision_data["agent_id"],
                decision_data.get("timestamp", self._get_timestamp()),
                decision_data["description"],
                decision_data.get("rationale"),
                decision_data.get("category"),
                decision_data.get("impact_level", "medium"),
                self._serialize_json(decision_data.get("context", {})),
                self._serialize_json(decision_data.get("artifacts", [])),
                decision_data.get("source_session_id"),
                decision_data.get("source_project_path"),
                decision_data.get("outcome"),
                decision_data.get("outcome_notes"),
                decision_data.get("outcome_updated_at"),
            ),
        )
        await conn.commit()

    async def query_agent_decisions(
        self,
        agent_id: str,
        category: str | None = None,
        outcome: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query decisions for an agent with optional filters."""
        conn = self._ensure_connected()

        query = "SELECT * FROM agent_decisions WHERE agent_id = ?"
        params: list[Any] = [agent_id]

        if category:
            query += " AND category = ?"
            params.append(category)
        if outcome:
            query += " AND outcome = ?"
            params.append(outcome)

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()

        results = []
        for row in rows:
            result = dict(row)
            result["context"] = self._deserialize_json(result.get("context"))
            result["artifacts"] = self._deserialize_json(result.get("artifacts"))
            results.append(result)
        return results

    async def update_agent_decision_outcome(
        self, decision_id: str, outcome: str, notes: str | None = None
    ) -> None:
        """Update the outcome of an agent decision."""
        conn = self._ensure_connected()

        now = self._get_timestamp()
        await conn.execute(
            """
            UPDATE agent_decisions
            SET outcome = ?, outcome_notes = ?, outcome_updated_at = ?
            WHERE id = ?
            """,
            (outcome, notes, now, decision_id),
        )
        await conn.commit()

    async def save_agent_learning(self, learning_data: dict[str, Any]) -> None:
        """Save an agent learning."""
        conn = self._ensure_connected()

        now = self._get_timestamp()
        await conn.execute(
            """
            INSERT INTO agent_learnings
            (id, agent_id, category, trigger_context, learning_content, applies_to,
             success_count, failure_count, last_used_at, source_session_id,
             source_project_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                learning_data["id"],
                learning_data["agent_id"],
                learning_data["category"],
                learning_data.get("trigger_context"),
                learning_data["learning_content"],
                self._serialize_json(learning_data.get("applies_to", {})),
                learning_data.get("success_count", 1),
                learning_data.get("failure_count", 0),
                learning_data.get("last_used_at"),
                learning_data.get("source_session_id"),
                learning_data.get("source_project_path"),
                learning_data.get("created_at", now),
                learning_data.get("updated_at", now),
            ),
        )
        await conn.commit()

    async def query_agent_learnings(
        self,
        agent_id: str,
        category: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query learnings for an agent with optional category filter."""
        conn = self._ensure_connected()

        query = "SELECT * FROM agent_learnings WHERE agent_id = ?"
        params: list[Any] = [agent_id]

        if category:
            query += " AND category = ?"
            params.append(category)

        query += " ORDER BY success_count DESC, updated_at DESC LIMIT ?"
        params.append(limit)

        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()

        results = []
        for row in rows:
            result = dict(row)
            result["applies_to"] = self._deserialize_json(result.get("applies_to"))
            results.append(result)
        return results

    async def update_agent_learning_outcome(self, learning_id: str, success: bool) -> None:
        """Increment success or failure count for an agent learning."""
        conn = self._ensure_connected()

        now = self._get_timestamp()
        if success:
            await conn.execute(
                """
                UPDATE agent_learnings
                SET success_count = success_count + 1, last_used_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, learning_id),
            )
        else:
            await conn.execute(
                """
                UPDATE agent_learnings
                SET failure_count = failure_count + 1, last_used_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, learning_id),
            )
        await conn.commit()

    async def save_agent_notebook(self, notebook_data: dict[str, Any]) -> None:
        """Save an agent notebook."""
        conn = self._ensure_connected()

        now = self._get_timestamp()
        await conn.execute(
            """
            INSERT INTO agent_notebooks
            (id, agent_id, title, summary_markdown, notebook_type, tags,
             key_insights, related_sessions, created_at, updated_at,
             covers_from, covers_to)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                notebook_data["id"],
                notebook_data["agent_id"],
                notebook_data["title"],
                notebook_data["summary_markdown"],
                notebook_data.get("notebook_type", "summary"),
                self._serialize_json(notebook_data.get("tags", [])),
                self._serialize_json(notebook_data.get("key_insights", [])),
                self._serialize_json(notebook_data.get("related_sessions", [])),
                notebook_data.get("created_at", now),
                notebook_data.get("updated_at", now),
                notebook_data.get("covers_from"),
                notebook_data.get("covers_to"),
            ),
        )
        await conn.commit()

    async def query_agent_notebooks(
        self,
        agent_id: str,
        notebook_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query notebooks for an agent with optional type filter."""
        conn = self._ensure_connected()

        query = "SELECT * FROM agent_notebooks WHERE agent_id = ?"
        params: list[Any] = [agent_id]

        if notebook_type:
            query += " AND notebook_type = ?"
            params.append(notebook_type)

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()

        results = []
        for row in rows:
            result = dict(row)
            result["tags"] = self._deserialize_json(result.get("tags"))
            result["key_insights"] = self._deserialize_json(result.get("key_insights"))
            result["related_sessions"] = self._deserialize_json(result.get("related_sessions"))
            results.append(result)
        return results

    # Full-text search operations

    async def _ensure_search_index(self) -> None:
        """Create/upgrade session_search and index unindexed sessions, best-effort.

        Several connections may initialize the same database at once, so a
        concurrent schema change can surface as "vtable constructor failed" or
        "database schema has changed". Retry briefly; if it still fails, log a
        warning -- the index is resumable on the next startup and must never
        fail initialization.
        """
        attempts = 10
        for attempt in range(attempts):
            try:
                await self._migrate_contentless_search_index()
                await self._index_unindexed_sessions()
                return
            except Exception as e:
                if attempt == attempts - 1:
                    logger.warning(f"search index setup skipped: {e}")
                    return
                await asyncio.sleep(0.02 * (attempt + 1))

    async def _migrate_contentless_search_index(self) -> None:
        """Create session_search, or rebuild it from the old contentless definition (#285).

        A contentless FTS5 table returns NULL for every column, so session_id
        could never be joined back to sessions. The check and the DROP+CREATE
        run in one BEGIN IMMEDIATE transaction that re-reads sqlite_master
        after taking the write lock, so exactly one connection rebuilds and
        the rest see the new definition and skip. Reindexing happens afterwards
        (resumable via _index_unindexed_sessions).
        """
        conn = self._ensure_connected()
        await conn.commit()  # BEGIN fails inside an open transaction
        await conn.execute("BEGIN IMMEDIATE")  # waits up to busy_timeout
        try:
            cursor = await conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'session_search'"
            )
            row = await cursor.fetchone()
            definition = (row[0] or "").replace(" ", "").replace('"', "'") if row else ""
            if row is not None and "content=''" in definition:
                await conn.execute("DROP TABLE session_search")
                row = None
            if row is None:
                await conn.execute(self.FTS_SCHEMA)
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise

    async def _index_unindexed_sessions(self) -> None:
        """Index every session with content but no session_search row.

        Runs on every startup, so a rebuild that died partway resumes here.
        """
        conn = self._ensure_connected()
        cursor = await conn.execute(
            """
            SELECT s.id FROM sessions s
            WHERE s.id NOT IN (SELECT session_id FROM session_search)
              AND (EXISTS (SELECT 1 FROM session_summaries WHERE session_id = s.id)
                   OR EXISTS (SELECT 1 FROM decisions WHERE session_id = s.id)
                   OR EXISTS (SELECT 1 FROM notes WHERE session_id = s.id))
            """
        )
        for (session_id,) in await cursor.fetchall():
            await self._reindex_quietly(session_id)

    async def _reindex_quietly(self, session_id: str) -> None:
        """Refresh the FTS row for a session; indexing must never fail a save."""
        try:
            await self._update_search_index(session_id)
        except Exception as e:
            logger.warning(f"search index update failed for {session_id}: {e}")

    async def _update_search_index(self, session_id: str) -> None:
        """Update FTS index for a session (serialized so snapshots cannot interleave)."""
        async with self._reindex_lock:
            await self._update_search_index_locked(session_id)

    async def _update_search_index_locked(self, session_id: str) -> None:
        conn = self._ensure_connected()

        # Gather all searchable content for this session
        await self.get_session(session_id)
        summary = await self.get_session_summary(session_id)
        # Live decisions only, matching the dedicated decisions search.
        decisions = await self.query_decisions_by_session(
            session_id, limit=1_000_000, exclude_superseded=True
        )

        # Build searchable content (any column may be NULL)
        s = summary or {}
        title = s.get("title") or ""
        summary_text = " ".join(
            part for part in (s.get("summary_markdown"), s.get("authored_body")) if part
        )
        decisions_text = " ".join(
            (d.get("description") or "") + " " + (d.get("rationale") or "") for d in decisions
        )

        # Get notes for this session
        cursor = await conn.execute("SELECT content FROM notes WHERE session_id = ?", (session_id,))
        notes_rows = await cursor.fetchall()
        notes_text = " ".join(row[0] or "" for row in notes_rows)

        # JSON array text: decodable by session_search and still tokenized by FTS5.
        tags_text = json.dumps([str(t) for t in (s.get("tags") or [])])

        # Delete existing entry and insert new one; a failed insert must not
        # leave the DELETE pending on the shared connection.
        try:
            await conn.execute("DELETE FROM session_search WHERE session_id = ?", (session_id,))
            await conn.execute(
                """
                INSERT INTO session_search (session_id, title, summary, decisions, notes, tags)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (session_id, title, summary_text, decisions_text, notes_text, tags_text),
            )
            await conn.commit()
        except BaseException:
            await conn.rollback()
            raise

    async def recent_decision_texts(self, project_name: str, limit: int) -> list[tuple[str, str]]:
        """(id, description) of recent live decisions for a project (issue #89)."""
        conn = self._ensure_connected()
        cursor = await conn.execute(
            """
            SELECT d.id, d.description
            FROM decisions d
            JOIN sessions s ON d.session_id = s.id
            WHERE COALESCE(d.project_name, s.project_name) = ?
              AND d.id NOT IN (
                  SELECT supersedes FROM decisions WHERE supersedes IS NOT NULL
              )
              AND d.retired_at IS NULL
            ORDER BY d.timestamp DESC
            LIMIT ?
            """,
            (project_name, limit),
        )
        rows = await cursor.fetchall()
        return [(row["id"], row["description"] or "") for row in rows]

    async def recent_learning_texts(
        self, project_name: str, category: str, limit: int
    ) -> list[tuple[str, str]]:
        """(id, learning_content) of recent live learnings for project+category (issue #89)."""
        conn = self._ensure_connected()
        cursor = await conn.execute(
            """
            SELECT id, learning_content
            FROM project_learnings
            WHERE project_name = ?
              AND category = ?
              AND id NOT IN (
                  SELECT supersedes FROM project_learnings
                  WHERE supersedes IS NOT NULL
              )
              AND retired_at IS NULL
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (project_name, category, limit),
        )
        rows = await cursor.fetchall()
        return [(row["id"], row["learning_content"] or "") for row in rows]

    async def search_sessions(
        self,
        query: str,
        search_type: str = "fulltext",
        limit: int = 20,
        project_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search sessions/decisions/learnings using the shared query syntax.

        See src/utils/search_query.py. An empty/unusable query returns [].
        """
        conn = self._ensure_connected()

        groups = parse_search_query(query)
        if not groups:
            return []
        project_sql = ""
        project_params: tuple[str, ...] = ()
        if project_name is not None:
            project_params = (project_name,)

        if search_type == "decisions":
            # Search decisions table cross-project using LIKE pattern matching.
            # JOIN with sessions to surface project_name/project_path.
            like_sql, like_params = to_sqlite_like_clause(
                groups, ["d.description", "d.rationale", "d.category"]
            )
            if project_name is not None:
                project_sql = "AND COALESCE(d.project_name, s.project_name) = ?"
            cursor = await conn.execute(
                f"""
                SELECT
                    d.id as session_id,
                    d.category as title,
                    d.description as snippet,
                    NULL as relevance,
                    COALESCE(d.project_name, s.project_name) AS project_name,
                    COALESCE(d.project_path, s.project_path) AS project_path,
                    d.timestamp as started_at,
                    d.summary as summary,
                    '[]' as tags
                FROM decisions d
                JOIN sessions s ON d.session_id = s.id
                WHERE {like_sql}
                  AND d.id NOT IN (
                      SELECT supersedes FROM decisions WHERE supersedes IS NOT NULL
                  )
                  AND d.retired_at IS NULL
                  {project_sql}
                ORDER BY d.timestamp DESC
                LIMIT ?
                """,  # noqa: S608 - fragments built from constant columns; values bound
                (*like_params, *project_params, limit),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

        if search_type == "learnings":
            # Search project_learnings table using LIKE pattern matching
            like_sql, like_params = to_sqlite_like_clause(
                groups, ["learning_content", "trigger_context", "category"]
            )
            if project_name is not None:
                project_sql = "AND project_name = ?"
            cursor = await conn.execute(
                f"""
                SELECT
                    id as session_id,
                    id as learning_id,
                    category as title,
                    learning_content as snippet,
                    NULL as relevance,
                    project_name,
                    project_path,
                    created_at as started_at,
                    summary,
                    '[]' as tags
                FROM project_learnings
                WHERE {like_sql}
                  AND id NOT IN (
                      SELECT supersedes FROM project_learnings
                      WHERE supersedes IS NOT NULL
                  )
                  AND retired_at IS NULL
                  {project_sql}
                ORDER BY created_at DESC
                LIMIT ?
                """,  # noqa: S608 - fragments built from constant columns; values bound
                (*like_params, *project_params, limit),
            )
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

        # FTS5 MATCH built from parsed terms (never raw user text).
        # JOIN with sessions table to avoid N+1 query pattern
        if project_name is not None:
            project_sql = "AND COALESCE(sm.project_name, s.project_name) = ?"
        if any(all(t.negated for t in g) for g in groups):
            # FTS5 NOT is binary and has no match-all term, so a negative-only
            # group (e.g. "-foo", "a OR -b") is evaluated with the LIKE renderer
            # over the indexed columns instead (substring match, no ranking).
            like_sql, like_params = to_sqlite_like_clause(
                groups, ["ss.title", "ss.summary", "ss.decisions", "ss.notes", "ss.tags"]
            )
            cursor = await conn.execute(
                f"""
                SELECT
                    ss.session_id,
                    ss.title,
                    ss.summary,
                    ss.tags,
                    COALESCE(sm.project_name, s.project_name) AS project_name,
                    COALESCE(sm.project_path, s.project_path) AS project_path,
                    s.started_at,
                    NULL as relevance,
                    substr(ss.summary, 1, 300) as snippet
                FROM session_search ss
                JOIN sessions s ON ss.session_id = s.id
                LEFT JOIN session_summaries sm ON sm.session_id = ss.session_id
                WHERE {like_sql}
                {project_sql}
                ORDER BY s.started_at DESC
                LIMIT ?
                """,  # noqa: S608 - fragments built from constant columns; values bound
                (*like_params, *project_params, limit),
            )
            return [dict(row) for row in await cursor.fetchall()]
        match_query = to_fts5_query(groups)
        if match_query is None:
            return []
        cursor = await conn.execute(
            f"""
            SELECT
                ss.session_id,
                ss.title,
                ss.summary,
                ss.tags,
                COALESCE(sm.project_name, s.project_name) AS project_name,
                COALESCE(sm.project_path, s.project_path) AS project_path,
                s.started_at,
                bm25(session_search) as relevance,
                snippet(session_search, -1,'<mark>', '</mark>', '...', 32) as snippet
            FROM session_search ss
            JOIN sessions s ON ss.session_id = s.id
            LEFT JOIN session_summaries sm ON sm.session_id = ss.session_id
            WHERE session_search MATCH ?
            {project_sql}
            ORDER BY relevance
            LIMIT ?
        """,  # noqa: S608 - fragment is a constant; values bound
            (match_query, *project_params, limit),
        )
        rows = await cursor.fetchall()

        return [dict(row) for row in rows]

    async def search_by_file_change(
        self, file_pattern: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Search sessions by file changes."""
        conn = self._ensure_connected()

        # Search in key_changes JSON array
        cursor = await conn.execute(
            """
            SELECT ss.session_id, ss.title, ss.summary_markdown, ss.authored_body,
                   ss.key_changes, ss.tags, ss.created_at,
                   COALESCE(ss.project_name, s.project_name) AS project_name,
                   COALESCE(ss.project_path, s.project_path) AS project_path
            FROM session_summaries ss
            JOIN sessions s ON ss.session_id = s.id
            WHERE EXISTS (
                SELECT 1 FROM json_each(ss.key_changes)
                WHERE value LIKE ?
            )
            ORDER BY ss.created_at DESC
            LIMIT ?
        """,
            (f"%{file_pattern}%", limit),
        )
        rows = await cursor.fetchall()
        return [self._decode_summary_row(row) for row in rows]

    # Project Learnings operations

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
        conn = self._ensure_connected()

        now = datetime.now(UTC).isoformat()
        await conn.execute(
            """
            INSERT INTO project_learnings (
                id, project_path, project_name, category, trigger_context,
                learning_content, source_session_id, success_count, failure_count,
                last_used, promoted_to_universal, created_at, supersedes, summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0, ?, FALSE, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                learning_content = excluded.learning_content,
                trigger_context = excluded.trigger_context,
                project_name = excluded.project_name,
                supersedes = excluded.supersedes,
                summary = COALESCE(excluded.summary, project_learnings.summary),
                last_used = excluded.last_used
        """,
            (
                learning_id,
                project_path,
                project_name,
                category,
                trigger_context,
                learning_content,
                source_session_id,
                now,
                now,
                supersedes,
                summary,
            ),
        )
        await conn.commit()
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

        text_match, when set, keeps only rows whose learning_content plus
        trigger_context contains it as a literal, case-insensitive substring
        (no wildcard interpretation), applied before LIMIT.

        exclude_superseded defaults to False because migration/export paths
        (migration.py) must preserve retired rows; callers that render
        rollups (e.g. notebooks) opt in explicitly.

        since_days, when set, restricts results to learnings created
        within the last N days (rollup-wide time window, issue #106).
        Matches the ISO-text cutoff-comparison convention used elsewhere
        in this module (e.g. recall_project, get_agent_usage_stats).

        project_name, when set, widens scope to also match learnings
        stored under a sentinel project_path but tagged with this
        project_name (issue #120).
        """
        if since_days is not None and since_days < 1:
            raise ValueError("since_days must be >= 1")

        if project_path is None and not project_name:
            raise ValueError("project_path or project_name is required")

        conn = self._ensure_connected()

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

        params: list[Any] = []
        if project_path is None:
            params.append(project_name)
            scope_clause = "project_name = ?"
        else:
            params.append(project_path)
            scope_clause = "project_path = ?"
            if project_name:
                params.append(project_name)
                scope_clause = "(project_path = ? OR project_name = ?)"

        where_category = ""
        if category:
            where_category = "AND category = ?"
            params.append(category)

        since_clause = ""
        if since_days is not None:
            cutoff = (datetime.now(UTC) - timedelta(days=since_days)).isoformat()
            since_clause = "AND created_at >= ?"
            params.append(cutoff)

        text_clause = ""
        if text_match is not None:
            text_clause = (
                "AND instr(lower(learning_content || COALESCE(trigger_context, '')), lower(?)) > 0"
            )
            params.append(text_match)

        params.append(limit)

        cursor = await conn.execute(
            f"""
            SELECT * FROM project_learnings
            WHERE {scope_clause}
            {where_category}
            {supersede_clause}
            {since_clause}
            {text_clause}
            ORDER BY success_count DESC, (last_used IS NULL), last_used DESC, id
            LIMIT ?
        """,
            params,
        )

        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_project_learning(self, learning_id: str) -> dict[str, Any] | None:
        """Fetch one learning by id, with the ids of rows that supersede it (Issue #207)."""
        conn = self._ensure_connected()

        cursor = await conn.execute(
            "SELECT * FROM project_learnings WHERE id = ?",
            (learning_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        cursor = await conn.execute(
            "SELECT id FROM project_learnings WHERE supersedes = ? ORDER BY created_at, id",
            (learning_id,),
        )
        successors = await cursor.fetchall()
        learning = dict(row)
        learning["superseded_by"] = [s["id"] for s in successors]
        return learning

    async def _set_retired(
        self, table: str, row_id: str, retired: bool, reason: str | None
    ) -> bool:
        """Set or clear retired_at/retired_reason. table is a fixed internal literal."""
        conn = self._ensure_connected()
        retired_at = datetime.now(UTC).isoformat() if retired else None
        retired_reason = reason if retired else None
        cursor = await conn.execute(
            f"UPDATE {table} SET retired_at = ?, retired_reason = ? WHERE id = ?",  # noqa: S608
            (retired_at, retired_reason, row_id),
        )
        await conn.commit()
        return cursor.rowcount > 0

    async def _update_fields(
        self, table: str, row_id: str, fields: dict[str, Any], allowed: frozenset[str]
    ) -> bool:
        """Dynamic UPDATE restricted to an allowlist of columns. table is a fixed literal."""
        disallowed = set(fields) - allowed
        if disallowed:
            raise ValueError(f"Fields not updatable: {sorted(disallowed)}")
        if not fields:
            return False
        conn = self._ensure_connected()
        set_clause = ", ".join(f"{name} = ?" for name in fields)
        cursor = await conn.execute(
            f"UPDATE {table} SET {set_clause} WHERE id = ?",  # noqa: S608
            (*fields.values(), row_id),
        )
        await conn.commit()
        return cursor.rowcount > 0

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
        updated = await self._update_fields(
            "decisions", decision_id, fields, UPDATABLE_DECISION_FIELDS
        )
        if updated:
            conn = self._ensure_connected()
            cursor = await conn.execute(
                "SELECT session_id FROM decisions WHERE id = ?", (decision_id,)
            )
            row = await cursor.fetchone()
            if row is not None:
                await self._reindex_quietly(row[0])
        return updated

    async def update_learning_usage(self, learning_id: str, success: bool) -> dict[str, Any]:
        """Update success/failure count for a learning."""
        conn = self._ensure_connected()

        now = datetime.now(UTC).isoformat()
        if success:
            await conn.execute(
                """
                UPDATE project_learnings
                SET success_count = success_count + 1, last_used = ?
                WHERE id = ?
            """,
                (now, learning_id),
            )
        else:
            await conn.execute(
                """
                UPDATE project_learnings
                SET failure_count = failure_count + 1, last_used = ?
                WHERE id = ?
            """,
                (now, learning_id),
            )
        await conn.commit()
        return {"id": learning_id, "updated": True, "success": success}

    # Error Solutions operations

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
        conn = self._ensure_connected()
        import hashlib

        now = datetime.now(UTC).isoformat()
        error_hash = hashlib.sha256(error_pattern.encode()).hexdigest()[:16]

        await conn.execute(
            """
            INSERT INTO error_solutions (
                id, error_pattern, error_hash, error_category, solution_steps,
                context_requirements, success_rate, usage_count, project_path,
                source_session_id, created_at, last_used
            ) VALUES (?, ?, ?, ?, ?, ?, 1.0, 1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                solution_steps = excluded.solution_steps,
                context_requirements = excluded.context_requirements,
                last_used = excluded.last_used
        """,
            (
                solution_id,
                error_pattern,
                error_hash,
                error_category,
                json.dumps(solution_steps),
                json.dumps(context_requirements) if context_requirements else None,
                project_path,
                source_session_id,
                now,
                now,
            ),
        )
        await conn.commit()
        return {"id": solution_id, "error_hash": error_hash, "status": "saved"}

    async def find_error_solutions(
        self,
        error_text: str,
        project_path: str | None = None,
        include_universal: bool = True,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Find solutions matching an error pattern."""
        conn = self._ensure_connected()

        # Build query based on scope
        if project_path and include_universal:
            cursor = await conn.execute(
                """
                SELECT * FROM error_solutions
                WHERE (project_path = ? OR project_path IS NULL)
                AND (error_pattern LIKE ? OR ? LIKE '%' || error_pattern || '%')
                ORDER BY
                    CASE WHEN project_path = ? THEN 0 ELSE 1 END,
                    success_rate DESC,
                    usage_count DESC
                LIMIT ?
            """,
                (project_path, f"%{error_text[:100]}%", error_text, project_path, limit),
            )
        elif project_path:
            cursor = await conn.execute(
                """
                SELECT * FROM error_solutions
                WHERE project_path = ?
                AND (error_pattern LIKE ? OR ? LIKE '%' || error_pattern || '%')
                ORDER BY success_rate DESC, usage_count DESC
                LIMIT ?
            """,
                (project_path, f"%{error_text[:100]}%", error_text, limit),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT * FROM error_solutions
                WHERE project_path IS NULL
                AND (error_pattern LIKE ? OR ? LIKE '%' || error_pattern || '%')
                ORDER BY success_rate DESC, usage_count DESC
                LIMIT ?
            """,
                (f"%{error_text[:100]}%", error_text, limit),
            )

        rows = await cursor.fetchall()
        results = []
        for row in rows:
            result = dict(row)
            result["solution_steps"] = self._deserialize_json(result.get("solution_steps"))
            result["context_requirements"] = self._deserialize_json(
                result.get("context_requirements")
            )
            results.append(result)
        return results

    async def update_solution_outcome(self, solution_id: str, success: bool) -> dict[str, Any]:
        """Update success rate for a solution."""
        conn = self._ensure_connected()

        now = datetime.now(UTC).isoformat()

        # Get current stats
        cursor = await conn.execute(
            "SELECT usage_count, success_rate FROM error_solutions WHERE id = ?",
            (solution_id,),
        )
        row = await cursor.fetchone()
        if not row:
            return {"id": solution_id, "error": "Solution not found"}

        usage_count = row["usage_count"]
        current_rate = row["success_rate"]

        # Calculate new success rate as weighted average
        new_usage = usage_count + 1
        if success:
            new_rate = (current_rate * usage_count + 1.0) / new_usage
        else:
            new_rate = (current_rate * usage_count) / new_usage

        await conn.execute(
            """
            UPDATE error_solutions
            SET usage_count = ?, success_rate = ?, last_used = ?
            WHERE id = ?
        """,
            (new_usage, new_rate, now, solution_id),
        )
        await conn.commit()
        return {
            "id": solution_id,
            "usage_count": new_usage,
            "success_rate": new_rate,
            "updated": True,
        }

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
        marks = ", ".join("?" for _ in excluded)

        def _excl(col: str) -> str:
            if not excluded:
                return ""
            return f"AND ({col} IS NULL OR {col} NOT IN ({marks}))"

        conn = self._ensure_connected()
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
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

        if include is None or "sessions" in include:
            cursor = await conn.execute(
                f"""
                SELECT id, started_at, ended_at, status, mode
                FROM sessions
                WHERE project_name = ? AND started_at > ?
                  AND (? IS NULL OR project_path = ?)
                  {_excl("project_path")}
                ORDER BY started_at DESC
                LIMIT ?
                """,  # noqa: S608 - fixed template, values are bound
                (project_name, cutoff, project_path, project_path, *excluded, limit),
            )
            rows = await cursor.fetchall()
            result["sessions"] = [
                {
                    "id": row["id"],
                    "started_at": row["started_at"],
                    "status": row["status"],
                }
                for row in rows
            ]

        if include is None or "decisions" in include:
            cursor = await conn.execute(
                f"""
                SELECT d.id, d.description, d.category, d.rationale, d.summary,
                       d.impact_level, d.timestamp, s.id AS session_id,
                       COALESCE(d.project_path, s.project_path) AS project_path
                FROM decisions d
                JOIN sessions s ON d.session_id = s.id
                WHERE COALESCE(d.project_name, s.project_name) = ? AND d.timestamp > ?
                  AND (? IS NULL OR COALESCE(d.project_path, s.project_path) = ?)
                  {_excl("COALESCE(d.project_path, s.project_path)")}
                  AND d.id NOT IN (
                      SELECT supersedes FROM decisions WHERE supersedes IS NOT NULL
                  )
                  AND d.retired_at IS NULL
                ORDER BY d.timestamp DESC
                LIMIT ?
                """,  # noqa: S608 - fixed template, values are bound
                (project_name, cutoff, project_path, project_path, *excluded, limit),
            )
            rows = await cursor.fetchall()
            result["decisions"] = [
                {
                    "description": row["description"],
                    "category": row["category"],
                    "rationale": row["rationale"],
                    "summary": row["summary"],
                    "timestamp": row["timestamp"],
                    "project_path": row["project_path"],
                }
                for row in rows
            ]

        if include is None or "learnings" in include:
            cursor = await conn.execute(
                f"""
                SELECT id, category, trigger_context, learning_content, summary,
                       project_name, project_path, source_session_id, success_count,
                       failure_count, created_at, last_used
                FROM project_learnings
                WHERE (
                    project_name = ?
                    OR (project_name IS NULL AND project_path IN (
                        SELECT project_path FROM sessions
                        WHERE project_name = ?
                          AND project_path IS NOT NULL
                    ))
                )
                  AND (? IS NULL OR project_path = ?)
                  {_excl("project_path")}
                  AND id NOT IN (
                      SELECT supersedes FROM project_learnings
                      WHERE supersedes IS NOT NULL
                  )
                  AND retired_at IS NULL
                ORDER BY success_count DESC, (last_used IS NULL), last_used DESC, id
                LIMIT ?
                """,  # noqa: S608 - fixed template, values are bound
                (project_name, project_name, project_path, project_path, *excluded, limit),
            )
            rows = await cursor.fetchall()
            result["learnings"] = [dict(row) for row in rows]

        if include is None or "notebooks" in include:
            cursor = await conn.execute(
                f"""
                SELECT ss.title, ss.tags, ss.created_at, ss.session_id
                FROM session_summaries ss
                JOIN sessions s ON ss.session_id = s.id
                WHERE COALESCE(ss.project_name, s.project_name) = ? AND ss.created_at > ?
                  AND (? IS NULL OR COALESCE(ss.project_path, s.project_path) = ?)
                  {_excl("COALESCE(ss.project_path, s.project_path)")}
                ORDER BY ss.created_at DESC
                LIMIT ?
                """,  # noqa: S608 - fixed template, values are bound
                (project_name, cutoff, project_path, project_path, *excluded, limit),
            )
            rows = await cursor.fetchall()
            result["notebooks"] = [
                {
                    "title": row["title"],
                    "tags": self._deserialize_json(row["tags"]),
                    "created_at": row["created_at"],
                    "session_id": row["session_id"],
                }
                for row in rows
            ]

        result["counts"] = {
            "sessions": len(result["sessions"]),
            "decisions": len(result["decisions"]),
            "learnings": len(result["learnings"]),
            "notebooks": len(result["notebooks"]),
        }
        return result

    # Maintenance operations

    async def vacuum(self) -> None:
        """Optimize database storage."""
        conn = self._ensure_connected()
        await conn.execute("VACUUM")
        await conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        logger.info("SQLite database vacuumed")

    async def get_statistics(self) -> dict[str, Any]:
        """Get database statistics for monitoring."""
        conn = self._ensure_connected()

        stats: dict[str, Any] = {"backend": "sqlite", "path": str(self.db_path)}

        # Get table counts
        tables = [
            "sessions",
            "decisions",
            "metrics",
            "notes",
            "file_operations",
            "agent_executions",
            "mcp_sessions",
            "session_summaries",
            "agents",
            "agent_decisions",
            "agent_learnings",
            "agent_notebooks",
        ]
        for table in tables:
            cursor = await conn.execute(f"SELECT COUNT(*) FROM {table}")
            row = await cursor.fetchone()
            stats[f"{table}_count"] = row[0] if row else 0

        # Get database size
        if isinstance(self.db_path, Path) and self.db_path.exists():
            stats["size_bytes"] = self.db_path.stat().st_size
            wal_path = Path(str(self.db_path) + "-wal")
            if wal_path.exists():
                stats["wal_size_bytes"] = wal_path.stat().st_size

        return stats


# Backwards compatibility alias
Database = SQLiteBackend
