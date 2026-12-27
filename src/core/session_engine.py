"""
Session Intelligence Engine - Core business logic for session management and analytics.

This engine consolidates 42+ scattered claudecode session functions into a
unified, intelligent system with pattern recognition, optimization, and learning
capabilities.
"""

import asyncio
import copy
import json
import re
import secrets
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from typing import Any

from core.agent_validator import AgentValidator
from core.debug_logging import configure_debug_logger
from core.near_duplicate import NEAR_DUPLICATE_CANDIDATES, find_near_duplicates
from core.notebook_windowing import (
    apply_window,
    extract_section,
    find_matches,
    insert_after_section,
    parse_outline,
    validate_window_params,
)
from core.project_naming import UNBOUND, derive_project_identity, derive_project_name
from models.session_models import (
    INTERNAL_AGENT_NAMES,
    UNKNOWN_PROJECT_PATH,
    Agent,
    AgentContext,
    AgentDecision,
    AgentDecisionResult,
    AgentError,
    AgentExecution,
    AgentLearning,
    AgentLearningResult,
    AgentNotebook,
    AgentNotebookResult,
    AgentPerformance,
    AgentRegistrationResult,
    AnalysisScope,
    CommandAlternative,
    CommandAnalysisResult,
    CommandExecution,
    CoordinationResult,
    DashboardResult,
    DashboardType,
    Decision,
    DecisionContext,
    DecisionResult,
    ErrorSolution,
    ExecutionMode,
    ExecutionStatus,
    ExecutionStep,
    ExecutionTrackingResult,
    HealthStatus,
    ImpactLevel,
    LearningCategory,
    LearningResult,
    MissingFunctionResult,
    NotebookResult,
    NotebookSection,
    Optimization,
    OptimizationLevel,
    Pattern,
    PatternAnalysis,
    PatternAnalysisResult,
    PatternType,
    PerformanceMetrics,
    ProjectLearning,
    SearchResult,
    SearchResults,
    Session,
    SessionHealthResult,
    SessionMetadata,
    SessionNotebook,
    SessionResult,
    SessionStatus,
    SolutionResult,
    SolutionSearchResult,
    WorkflowResult,
    display_agent_key,
    is_healable_path,
    is_server_cwd_stamped,
    normalize_summary,
    server_cwd,
)

# Debug logging is opt-in via SESSION_INTELLIGENCE_DEBUG (issue #68).
debug_logger = configure_debug_logger(
    "session_intelligence_engine_debug", "%(asctime)s [ENGINE-DEBUG] %(message)s"
)

# Issue #284: how a session started, and caller-metadata keys with typed homes
# (everything else the caller sends is kept in metadata.custom_attributes).
_START_SOURCES = frozenset({"startup", "clear", "compact", "resume"})
_CREATE_TYPED_METADATA_KEYS = frozenset({"user", "tags", "project_path"})

# UNKNOWN_PROJECT_PATH is imported above from models.session_models (its
# canonical home as of issue #154, since models cannot import back from this
# module). Never fall back to the server's own cwd: this process runs from
# the systemd/pixi launch dir, so recording it silently misattributes the
# row to wherever the daemon lives rather than to the caller's project.
# Parallels the existing "_unbound_" sentinel used for project_name.

# query_agent_executions() is paginated. Loading only the first page would be
# actively harmful here, not merely incomplete: session_engine recomputes
# performance_metrics.agents_executed as len(session.agents_executed), so a
# truncated load would overwrite a correct stored count with a smaller one and
# the next persist pass would write that back. Hydration therefore pages to
# exhaustion; MAX_PAGES is only a runaway guard.
AGENT_EXECUTION_PAGE_SIZE = 200
AGENT_EXECUTION_MAX_PAGES = 100
MAX_EXCLUDE_PROJECT_PATHS = 50
MAX_TRANSFER_ENTRIES = 1000
DEFAULT_TRANSFER_ENTRIES = 200

# Issue #108: INTERNAL_AGENT_NAMES (imported from models.session_models,
# issue #208) are internal hook-driven pseudo-agents that never report a real
# `agent_type`. Sessions tracked under these names are resolved to
# agent_type "internal" instead of persisting "unknown".

# Issue #265: session statuses after which an internal-agent step is a "late
# write". failed/recovered are deliberately excluded (same as #218).
LATE_WRITE_SESSION_STATUSES = frozenset({SessionStatus.COMPLETED, SessionStatus.ABANDONED})


def usable_project_path(candidate: str | None) -> str | None:
    """Return a caller-supplied project_path only if it is trustworthy here.

    A RELATIVE path resolves against the SERVER's cwd, not the caller's, so it
    names a location that means nothing on this side and produces a row that
    looks like a real path but is unrecallable (issue #153). The "_unknown_"
    sentinel is likewise not a caller fact. Either way, return None so the
    caller falls through to the resolver-derived value, keeping the written
    row consistent with its session row.

    A trailing "/" is stripped ("/" itself kept) so "/wt/a/" and "/wt/a" match
    on exact-path lookups; this also applies on write paths, consistently.
    """
    if candidate and candidate != UNKNOWN_PROJECT_PATH and Path(candidate).is_absolute():
        return candidate.rstrip("/") or "/"
    return None


def path_source(resolved_path: str | None, caller_path: str | None) -> str:
    """Classify a recorded project_path: "caller", "derived" or "unknown" (#241).

    ``caller_path`` must already be vetted by :func:`usable_project_path`.
    """
    if not resolved_path or resolved_path == UNKNOWN_PROJECT_PATH:
        return "unknown"
    if caller_path and resolved_path.rstrip("/") == caller_path:
        return "caller"
    return "derived"


_DECISION_CONTEXT_KEYS = frozenset(DecisionContext.model_fields)
_UNWRAP_MAX_DEPTH = 16


def _unwrap_decision_context(ctx: Any) -> Any:
    """Undo #217 nesting: peel serialized DecisionContext dumps and JSON strings.

    A dict is peeled only when it looks like a DecisionContext dump (dict
    ``project_state``, a ``session_id``, keys a subset of its fields), so a
    caller dict that merely contains a ``project_state`` key is preserved.
    """
    for _ in range(_UNWRAP_MAX_DEPTH):
        if isinstance(ctx, str):
            try:
                ctx = json.loads(ctx)
            except (json.JSONDecodeError, TypeError):
                return {}
        elif (
            isinstance(ctx, dict)
            and "session_id" in ctx
            and isinstance(ctx.get("project_state"), dict)
            and set(ctx) <= _DECISION_CONTEXT_KEYS
        ):
            ctx = ctx["project_state"]
        else:
            break
    return ctx


def _unwrap_decision_artifacts(value: Any) -> list[str]:
    """Undo #226 double-encoding: peel JSON strings until a list remains.

    PostgreSQL rows written before the fix hold a JSONB string scalar (the
    list encoded twice). Anything that does not decode to a list yields [].
    """
    for _ in range(_UNWRAP_MAX_DEPTH):
        if not isinstance(value, str):
            break
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return []
    return value if isinstance(value, list) else []


def _json_or_default(value: Any, default: Any) -> Any:
    """Decode a column that may arrive as JSON text or already parsed.

    SQLite stores these columns as TEXT while PostgreSQL returns native JSONB,
    so every read site needs this guard. Without it SQLite yields the
    individual characters of a JSON string where a list was expected.
    """
    if value is None:
        return default
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return default
    return value


def _describe_step(step_data: dict[str, Any]) -> str:
    """Derive a short human-readable description from raw hook fields.

    Issue #108: hooks never send an explicit `description`; they send
    `phase` plus fields like `command`/`command_base`, `task_subject`/
    `task_description`, `task_id`/`new_status`, and `tools_used`/
    `tool_count`. This picks the most informative one available.

    Note: `tool_count` counts tool *calls*, while `tools_used` is a
    deduplicated list of tool names, so the two can legitimately differ.
    """
    command = step_data.get("command") or step_data.get("command_base")
    if command:
        return str(command)

    task_subject = step_data.get("task_subject")
    if task_subject:
        task_description = step_data.get("task_description")
        if task_description:
            return f"{task_subject}: {task_description}"
        return str(task_subject)

    task_id = step_data.get("task_id")
    new_status = step_data.get("new_status")
    if task_id and new_status:
        return f"task {task_id} -> {new_status}"

    tools_used = step_data.get("tools_used")
    if tools_used:
        tool_count = step_data.get("tool_count", len(tools_used))
        if tool_count and tool_count != len(tools_used):
            return f"{tool_count} tool calls ({len(tools_used)} unique): {', '.join(tools_used)}"
        return f"{len(tools_used)} tools: {', '.join(tools_used)}"

    return ""


def _build_commands_executed(
    step_data: dict[str, Any], started_at: datetime
) -> list[CommandExecution]:
    """Normalize hook-reported commands into `CommandExecution` records.

    Issue #115: hooks report a singular `command` string (see the
    `session_track_execution` example in lean_mcp_interface.py), not the
    plural `commands_executed` the model expects. Accept both, preferring
    the plural form when present; entries may be bare strings or dicts of
    `CommandExecution` fields.
    """
    raw_commands = step_data.get("commands_executed")
    if not raw_commands:
        single_command = step_data.get("command")
        raw_commands = [single_command] if single_command else []

    commands_executed = []
    for raw_command in raw_commands:
        if isinstance(raw_command, str):
            commands_executed.append(CommandExecution(command=raw_command, started=started_at))
        else:
            commands_executed.append(CommandExecution(**{"started": started_at, **raw_command}))
    return commands_executed


def safe_parse_datetime(value: Any) -> datetime | None:
    """Safely parse datetime from various input types.

    Handles:
    - None -> None
    - datetime objects -> returned as-is
    - ISO format strings -> parsed via fromisoformat
    - Other types -> None (with warning logged)
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            debug_logger.warning(f"Failed to parse datetime string: {value}")
            return None
    debug_logger.warning(f"Unexpected datetime type: {type(value)} - {value}")
    return None


class SessionContextRequiredError(ValueError):
    """Raised when a session_* write tool is called without any session identifier."""


class SessionBindingError(SessionContextRequiredError):
    """A write could not be bound to exactly one session (#282).

    Subclasses SessionContextRequiredError so every writer's existing
    ``except SessionContextRequiredError: raise`` lets it reach the caller
    instead of being swallowed into a half-formed result.
    """


class InvalidEntryContentError(ValueError):
    """Raised when logged content is a captured tool result rather than knowledge."""


# Closed alternation of the known generator prefixes (issue #96). Deliberately
# under-matches: a false positive is silent data loss, because a rejection is
# returned in-band as {"status": "error"} and wrapped in HTTP 200, so the caller
# sees success and its content vanishes. Widen this only by adding a newly
# observed prefix -- never by loosening the grammar to a general
# (\w+\s+)?(tool|command) form, which also matches ordinary prose.
_TOOL_RESULT_ENVELOPE_RE = re.compile(
    r"^\s*(?:Tool|Bash command|MCP tool)\s+'[^']*'\s+(?:failed|error)\b",
    re.IGNORECASE,
)


def _reject_tool_result_envelope(tool_name: str, field_name: str, content: str) -> None:
    """Reject content that is a captured tool result rather than durable knowledge."""
    if not isinstance(content, str):
        return
    if _TOOL_RESULT_ENVELOPE_RE.match(content):
        raise InvalidEntryContentError(
            f"{tool_name} rejected: {field_name} looks like a captured tool result "
            "(e.g. \"Tool 'X' failed: ...\"), not durable knowledge. Log what the "
            "failure taught you instead -- the fix, the root cause, or the pattern "
            "to avoid -- not the raw error output."
        )


# #220: the agent-stop hook used to log "Agent X encountered: toolu_..." -- a bare
# Claude Code tool_use id carries no knowledge. Full-match only, so prose that
# merely mentions a toolu id is still accepted.
_TOOLU_ID_ONLY_RE = re.compile(r"(?:Agent \S+ encountered: )?toolu_[A-Za-z0-9]{10,}")


def reject_toolu_id_only(tool_name: str, field_name: str, content: str) -> None:
    """Reject content that is only a tool_use id (optionally behind the hook template)."""
    if isinstance(content, str) and _TOOLU_ID_ONLY_RE.fullmatch(content.strip()):
        raise InvalidEntryContentError(
            f"{tool_name} rejected: {field_name} is only a tool_use id, not durable "
            "knowledge. Log what the failure taught you instead."
        )


@dataclass(frozen=True)
class ResolvedSessionContext:
    """Full context returned by _resolve_session_context.

    Carries session_id plus the resolved session's project metadata so callers
    can use the correct project_name / project_path without re-deriving them
    from engine state.
    """

    session_id: str
    project_name: str | None
    project_path: str | None
    # Non-blocking notes about how the session was chosen (e.g. a guessed
    # project_name binding among several active sessions).
    warnings: list[dict[str, Any]] = field(default_factory=list)
    # "caller" | "derived" | "unknown"; set by _resolve_session_context (#241).
    project_path_source: str | None = None


class _DirtyTrackingCache(dict[str, Session]):
    """Session cache that reports every key (re)assignment to ``on_set``.

    Every insertion of a Session object into the cache (create, hydrate,
    resume-from-disk, startup restore) therefore marks that session dirty
    without each call site having to remember to (issue #190).
    """

    def __init__(self, on_set: Callable[[str], None]) -> None:
        super().__init__()
        self._on_set = on_set

    def __setitem__(self, key: str, value: Session) -> None:
        super().__setitem__(key, value)
        self._on_set(key)


class SessionIntelligenceEngine:
    """
    Core session intelligence engine providing unified session management,
    execution tracking, pattern analysis, and optimization capabilities.

    Consolidates 42+ claudecode session functions into intelligent operations.
    """

    def __init__(
        self,
        repository_path: str | None = None,
        use_filesystem: bool = True,
        database: Any | None = None,
    ):
        """Initialize the session intelligence engine.

        Args:
            repository_path: Path to the repository root. If None, auto-detects
                project root.
            use_filesystem: If True, persist sessions to filesystem. If False,
                use memory only. Set to False for HTTP transport to avoid
                creating local folders.
            database: Optional async database for persistence (used by HTTP
                server).
        """
        debug_logger.info(
            "SessionIntelligenceEngine.__init__ called with "
            f"repository_path: {repository_path}, "
            f"use_filesystem: {use_filesystem}"
        )

        # Sessions whose cached state may differ from the database, mapped to a
        # version bumped on every mark. The HTTP persist sweep writes only these
        # (issue #190) and clears an id only if its version is unchanged, so a
        # mutation landing while a write is awaited is never lost.
        self._dirty_sessions: dict[str, int] = {}
        self.session_cache: dict[str, Session] = _DirtyTrackingCache(self.mark_dirty)
        self.pattern_cache: dict[str, list[PatternAnalysis]] = {}
        # Caches the last known-real agent_type per agent_name so a later
        # call (e.g. SubagentStop, which may report an empty string due to
        # a Claude Code harness quirk) can recover the type observed on an
        # earlier call (e.g. SubagentStart) for the same agent_name.
        # See issue #41.
        self._agent_type_cache: dict[str, str] = {}
        self.use_filesystem = use_filesystem
        self.database = database  # Optional database for persistence
        self._current_session_id: str | None = None
        # True only when THIS process explicitly created or adopted a session.
        # Disk-loaded (stale) session IDs leave this False so the pre-resolver
        # guard in session_log_decision (and peers) does not silently bind to
        # a 5-day-old session from a previous server run.
        self._current_session_set_in_process: bool = False

        # Use provided repository path or auto-detect project directory
        if repository_path:
            claude_path = Path(repository_path) / ".claude" / "session-intelligence"
            self.claude_sessions_path = claude_path
            debug_logger.info(f"Using provided repository_path: {repository_path}")
        else:
            self.claude_sessions_path = self._get_project_session_path()
            debug_logger.info(
                f"Auto-detected project path, claude_sessions_path: {self.claude_sessions_path}"
            )

        debug_logger.info(f"Final claude_sessions_path: {self.claude_sessions_path}")

        # Only create filesystem directories if filesystem persistence enabled
        if self.use_filesystem:
            self.claude_sessions_path.mkdir(parents=True, exist_ok=True)
            debug_logger.info(
                f"Created/ensured session directory exists at: {self.claude_sessions_path}"
            )
        else:
            debug_logger.info("Filesystem persistence disabled - using memory only")

        self._agent_validator = AgentValidator()  # env-driven config, defaults to strict

    def mark_dirty(self, session_id: str) -> None:
        """Record that a cached session was created or mutated (issue #190)."""
        self._dirty_sessions[session_id] = self._dirty_sessions.get(session_id, 0) + 1

    def dirty_snapshot(self) -> dict[str, int]:
        """Copy of the dirty map (session_id -> version) for a persist sweep."""
        return dict(self._dirty_sessions)

    def clear_dirty(self, session_id: str, version: int) -> None:
        """Clear ``session_id`` only if not re-marked since ``version`` was read."""
        if self._dirty_sessions.get(session_id) == version:
            del self._dirty_sessions[session_id]

    @staticmethod
    def _heal_session_path(
        session: Session, path: str | None, caller_name: str | None = None
    ) -> bool:
        """Bind a healable session to ``path`` (issue #241). In-memory only.

        Healable: sentinel path, or a hook-bound row stamped with the server
        cwd. The name is replaced when it is still UNBOUND or the row was
        cwd-stamped: by ``caller_name`` if given, else the name derived from
        ``path`` (when that is not UNBOUND).
        """
        if not path or not is_healable_path(session.project_path, session.metadata):
            return False
        if path == (session.project_path or "").rstrip("/"):
            return False
        cwd_stamped = is_server_cwd_stamped(session.project_path, session.metadata)
        session.project_path = path
        if cwd_stamped or session.project_name in (UNBOUND, "unknown"):
            new_name = caller_name or derive_project_name(path)
            if new_name != UNBOUND:
                session.project_name = new_name
        return True

    async def _find_project_session(
        self,
        project_name: str,
        path_scope: dict[str, str],
        require_unique_for: str | None,
    ) -> dict[str, Any] | None:
        """Newest active session of a project; for writers, refuse to guess.

        With ``require_unique_for`` (the calling tool's name) more than one
        candidate raises SessionBindingError listing up to 5 of them (#282).
        """
        assert self.database is not None
        if not require_unique_for:
            return await self.database.find_recent_session_by_project(
                project_name, status="active", **path_scope
            )
        candidates = await self.database.find_active_sessions_by_project(
            project_name, project_path=path_scope.get("project_path")
        )
        if len(candidates) > 1:
            lines = [
                f"  session_id={c['id']} session_name={c.get('session_name')!r} "
                f"project_path={c.get('project_path')!r} "
                f"started_at={c.get('started_at') or c.get('started')}"
                for c in candidates[:5]
            ]
            raise SessionBindingError(
                f"{require_unique_for}: {len(candidates)} active sessions match "
                f"project_name={project_name!r}; refusing to guess which one to write into. "
                "Pass session_id (the 'Session id:' line from the SessionStart context). "
                "Candidates:\n" + "\n".join(lines)
            )
        return candidates[0] if candidates else None

    async def _ambiguous_binding_warnings(
        self, bound_id: str, project_name: str, path_scope: dict[str, str]
    ) -> list[dict[str, Any]]:
        """Warn when a project_name-only binding was a pick among several
        active, non-stale sessions. Never raises."""
        if not self.database:
            return []
        try:
            count = await self.database.count_recent_sessions_by_project(
                project_name, status="active", **path_scope
            )
        except Exception as e:
            debug_logger.warning(f"Ambiguous-binding check failed: {e}")
            return []
        if count <= 1:
            return []
        return [
            {
                "kind": "ambiguous_session_binding",
                "message": (
                    f"bound to most recent active session {bound_id} by project_name; "
                    f"{count} active sessions matched. Pass session_id to bind explicitly."
                ),
            }
        ]

    async def _heal_resolved_session(
        self,
        session_id: str,
        path: str,
        row_name: str | None,
        caller_name: str | None = None,
        cwd_stamped: bool = False,
    ) -> tuple[str | None, str]:
        """Heal a healable session row (and cache entry) to ``path`` (#241).

        Returns the (project_name, project_path) now in force. The name changes
        only while it is unbound (or the row was server-cwd-stamped): to
        ``caller_name`` if given, else the name derived from ``path``.
        """
        new_name = None
        if cwd_stamped or row_name in (UNBOUND, "unknown"):
            candidate = caller_name or derive_project_name(path)
            new_name = candidate if candidate != UNBOUND else None
        if self.database:
            try:
                await self.database.heal_session_project(
                    session_id, path, new_name, server_cwd=server_cwd()
                )
            except Exception as e:
                debug_logger.error(f"Error healing project_path for {session_id}: {e}")
        cached = self.session_cache.get(session_id)
        if cached is not None and self._heal_session_path(cached, path, caller_name):
            self.mark_dirty(session_id)
        return (new_name or row_name), path

    async def _reconcile_caller_path(
        self,
        session_id: str,
        safe_path: str | None,
        row_name: str | None,
        row_path: str | None,
        row_metadata: Any = None,
        caller_name: str | None = None,
        *,
        enforce_name_match: bool = True,
    ) -> tuple[str | None, str | None, list[dict[str, Any]]]:
        """Reconcile an explicit session's stored binding with the caller's (#241).

        A healable row (see ``is_healable_path``) is healed to ``safe_path``; a
        different real path is kept and reported as ``project_path_mismatch``.
        A ``caller_name`` that differs from the resulting row name is reported
        as ``project_name_mismatch`` (decisions inherit the row's project).
        """
        warnings: list[dict[str, Any]] = []
        # #282: a bound row is never silently re-filed under another project.
        # Reject BEFORE any healing or caching so a rejected call changes
        # nothing. Only a row whose name the heal below replaces (unbound/
        # "unknown", or server-cwd-stamped with a usable caller path) may
        # take the caller's name.
        if (
            enforce_name_match
            and caller_name
            and row_name
            and caller_name != row_name
            and row_name not in (UNBOUND, "unknown")
            and not (safe_path and is_server_cwd_stamped(row_path, row_metadata))
        ):
            raise SessionBindingError(
                f"session {session_id} is bound to project_name={row_name!r}; caller "
                f"passed project_name={caller_name!r}. Nothing was written. Omit "
                "project_name when passing session_id, or pass the matching one."
            )
        if safe_path:
            if is_healable_path(row_path, row_metadata):
                cwd_stamped = is_server_cwd_stamped(row_path, row_metadata)
                row_name, row_path = await self._heal_resolved_session(
                    session_id, safe_path, row_name, caller_name, cwd_stamped
                )
            elif (row_path or "").rstrip("/") != safe_path:
                warnings.append(
                    {
                        "kind": "project_path_mismatch",
                        "message": (
                            f"session {session_id} is bound to {row_path!r}; caller passed "
                            f"project_path={safe_path!r}. The stored path was kept."
                        ),
                    }
                )
        if caller_name and row_name and caller_name != row_name:
            warnings.append(
                {
                    "kind": "project_name_mismatch",
                    "message": (
                        f"session {session_id} is bound to project_name={row_name!r}; caller "
                        f"passed project_name={caller_name!r}. Records are filed under "
                        f"{row_name!r}."
                    ),
                }
            )
        return row_name, row_path, warnings

    async def _resolve_session_context(
        self,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        *,
        allow_unbound: bool = False,
        create_if_missing: bool = True,
        project_path: str | None = None,
        set_current: bool = True,
        require_unique_for: str | None = None,
        enforce_name_match: bool = True,
    ) -> "ResolvedSessionContext":
        """Resolve a session and tag where its project_path came from (#241).

        ``set_current=False`` keeps the resolver from caching the result in the
        process-wide ``_current_session_id`` (read-only callers, issue #274).
        ``require_unique_for`` (a writer tool's name) makes a project_name-only
        lookup raise SessionBindingError when several active sessions match
        instead of binding to the newest (#282).

        ``project_path_source``: "caller" if the resolved path is the one the
        caller passed, "unknown" for the sentinel/no path, else "derived".
        """
        resolved = await self._resolve_session_context_inner(
            session_id,
            session_name,
            project_name,
            allow_unbound=allow_unbound,
            create_if_missing=create_if_missing,
            project_path=project_path,
            set_current=set_current,
            require_unique_for=require_unique_for,
            enforce_name_match=enforce_name_match,
        )
        return replace(
            resolved,
            project_path_source=path_source(
                resolved.project_path, usable_project_path(project_path)
            ),
        )

    async def _resolve_session_context_inner(
        self,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        *,
        allow_unbound: bool = False,
        create_if_missing: bool = True,
        project_path: str | None = None,
        set_current: bool = True,
        require_unique_for: str | None = None,
        enforce_name_match: bool = True,
    ) -> "ResolvedSessionContext":
        """Resolve a session ID from a flexible identifier set.

        Priority: session_id (exact) > session_name (scoped to project) >
        project_name (most-recent active session, or new one if create_if_missing).

        Raises SessionContextRequiredError if all three are None and
        allow_unbound is False.

        The legacy `_unbound_` fallback is reachable only via allow_unbound=True
        or via _get_or_create_current_session_id (kept for back-compat in code
        paths that don't go through the resolver).

        Args:
            project_path: Absolute path recorded on any session this call
                creates; ignored when relative.

        Returns:
            ResolvedSessionContext with session_id, project_name, project_path
            populated from the resolved session row.
        """
        # Only an absolute path is trustworthy: derive_project_name() and the
        # session row alike resolve a relative path against the SERVER's cwd,
        # not the caller's (see the #48/#49 rationale in session_log_decision).
        safe_project_path = usable_project_path(project_path)

        # 1. session_id: trust caller, validate
        if session_id is not None:
            if not self.database:
                return ResolvedSessionContext(
                    session_id=session_id,
                    project_name=None,
                    project_path=None,
                )
            existing = await self.database.get_session(session_id)
            if existing is None:
                raise ValueError(f"session_id={session_id!r} not found in database")
            row_name, row_path, warnings = await self._reconcile_caller_path(
                session_id,
                safe_project_path,
                existing.get("project_name"),
                existing.get("project_path"),
                existing.get("metadata"),
                project_name,
                enforce_name_match=enforce_name_match,
            )
            # Cache for back-compat; only after reconcile so a rejected
            # (mismatched) call leaves no ambient current session.
            if set_current:
                self._current_session_id = session_id
            return ResolvedSessionContext(
                session_id=session_id,
                project_name=row_name,
                project_path=row_path,
                warnings=warnings,
            )

        # 2. session_name (optionally scoped to project_name)
        if session_name is not None:
            if not self.database:
                raise ValueError("session_name resolution requires a database backend")
            # Caller-controlled label; query by name (and optionally project)
            match = await self.database.find_session_by_name(
                session_name, project_name=project_name
            )
            if match is not None:
                if set_current:
                    self._current_session_id = match["id"]
                return ResolvedSessionContext(
                    session_id=match["id"],
                    project_name=match.get("project_name"),
                    project_path=match.get("project_path"),
                )
            if not create_if_missing:
                raise ValueError(
                    f"session_name={session_name!r} not found (project_name={project_name!r})"
                )
            # Create with the given name + project
            result = self._create_session(
                mode="explicit",
                project_name=project_name or "_unbound_",
                metadata={
                    "session_name": session_name,
                    # #282: never borrow another session's path.
                    "project_path": safe_project_path,
                },
                session_name=session_name,
            )
            # Persist session to DB so FK references work: _create_session only
            # writes session_cache/filesystem, never the sessions row that
            # session_summaries.session_id FK-references, so a later
            # save_session_summary would fail FOREIGN KEY constraint failed.
            if result.status == "success" and self.database:
                if not isinstance(result.session_data, Session):
                    debug_logger.error(
                        f"Session {result.session_id} reported success but has no "
                        "session_data; skipping DB persistence"
                    )
                else:
                    try:
                        await self.database.save_session(
                            result.session_data.model_dump(mode="python")
                        )
                    except Exception as e:
                        debug_logger.error(f"Error persisting session to DB: {e}")
            cached = self.session_cache.get(result.session_id)
            return ResolvedSessionContext(
                session_id=result.session_id,
                project_name=cached.project_name if cached else project_name,
                project_path=cached.project_path if cached else None,
            )

        # 3. project_name: find most-recent active OR create new
        if project_name is not None:
            if self.database:
                # Issue #98: a caller-supplied path scopes the lookup, so two
                # worktrees sharing a project_name do not share a session.
                path_scope = {"project_path": safe_project_path} if safe_project_path else {}
                match = await self._find_project_session(
                    project_name, path_scope, require_unique_for
                )
                if match is None and safe_project_path:
                    # #98: separate worktrees get separate sessions, but adopt a
                    # legacy pathless session rather than minting a duplicate.
                    # Other worktrees' real-path sessions are never adopted (path
                    # check below), so only PATHLESS candidates count toward
                    # uniqueness: several of them is ambiguous for a writer (#282).
                    legacy = await self._find_project_session(project_name, {}, None)
                    if require_unique_for:
                        pathless = [
                            c
                            for c in await self.database.find_active_sessions_by_project(
                                project_name
                            )
                            if usable_project_path(c.get("project_path")) is None
                        ]
                        if len(pathless) > 1:
                            raise SessionBindingError(
                                f"{require_unique_for}: {len(pathless)} active pathless "
                                f"sessions match project_name={project_name!r}; refusing to "
                                "guess which one to adopt. Pass session_id (the 'Session "
                                "id:' line from the SessionStart context)."
                            )
                        legacy = pathless[0] if pathless else None
                    legacy_path = legacy.get("project_path") if legacy else None
                    if legacy is not None and usable_project_path(legacy_path) is None:
                        match = legacy
                        path_scope = {}
                if match is not None:
                    if set_current:
                        self._current_session_id = match["id"]
                    return ResolvedSessionContext(
                        session_id=match["id"],
                        project_name=match.get("project_name"),
                        project_path=match.get("project_path"),
                        warnings=(
                            []
                            if require_unique_for
                            else await self._ambiguous_binding_warnings(
                                match["id"], project_name, path_scope
                            )
                        ),
                    )
            if not create_if_missing:
                raise ValueError(f"no active session for project_name={project_name!r}")
            result = self._create_session(
                mode="explicit",
                project_name=project_name,
                # #282: never borrow another session's path.
                metadata={"project_path": safe_project_path},
            )
            # Persist session to DB so FK references work: _create_session only
            # writes session_cache/filesystem, never the sessions row that
            # session_summaries.session_id FK-references, so a later
            # save_session_summary would fail FOREIGN KEY constraint failed.
            if result.status == "success" and self.database:
                if not isinstance(result.session_data, Session):
                    debug_logger.error(
                        f"Session {result.session_id} reported success but has no "
                        "session_data; skipping DB persistence"
                    )
                else:
                    try:
                        await self.database.save_session(
                            result.session_data.model_dump(mode="python")
                        )
                    except Exception as e:
                        debug_logger.error(f"Error persisting session to DB: {e}")
            cached = self.session_cache.get(result.session_id)
            return ResolvedSessionContext(
                session_id=result.session_id,
                project_name=project_name,
                project_path=cached.project_path if cached else None,
            )

        # All three None
        if allow_unbound:
            fallback_id: str = self._get_or_create_current_session_id() or ""  # legacy path
            cached = self.session_cache.get(fallback_id) if fallback_id else None
            # Persist session to DB so FK references work: _create_session (used
            # internally by _get_or_create_current_session_id) only writes
            # session_cache/filesystem, never the sessions row that
            # session_summaries.session_id FK-references. save_session is an
            # upsert (INSERT OR REPLACE), so re-persisting a cache-hit session
            # here is harmless.
            if cached and self.database:
                try:
                    await self.database.save_session(cached.model_dump(mode="python"))
                except Exception as e:
                    debug_logger.error(f"Error persisting session to DB: {e}")
            return ResolvedSessionContext(
                session_id=fallback_id,
                project_name=cached.project_name if cached else None,
                project_path=cached.project_path if cached else None,
            )

        raise SessionContextRequiredError(
            "session_log_*, session_create_notebook require at least one of: "
            "session_id, session_name, or project_name. "
            "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
        )

    def _get_or_create_current_session_id(self) -> str | None:
        """Get current session ID from cache/file, or create new session if needed."""
        # Check in-memory cache first
        if self._current_session_id and self._current_session_id in self.session_cache:
            debug_logger.info(f"Using cached current session ID: {self._current_session_id}")
            return self._current_session_id

        # If filesystem enabled, try to read from file
        if self.use_filesystem:
            current_session_file = self.claude_sessions_path.parent / "current-session-id"
            debug_logger.info(f"Looking for current session ID in: {current_session_file}")

            if current_session_file.exists():
                try:
                    session_id = current_session_file.read_text().strip()
                    debug_logger.info(f"Found existing session ID: {session_id}")

                    if session_id in self.session_cache:
                        debug_logger.info(f"Session {session_id} found in cache")
                        self._current_session_id = session_id
                        return session_id

                    # Try to load session from disk
                    session_dir = self.claude_sessions_path / session_id
                    metadata_file = session_dir / "session-metadata.json"

                    if session_dir.exists() and metadata_file.exists():
                        debug_logger.info(f"Session {session_id} found on disk, loading to cache")
                        with open(metadata_file) as f:
                            session_data = json.load(f)
                        from models.session_models import Session

                        session = Session.model_validate(session_data)

                        # Don't resurrect completed sessions as current
                        # active session (issue #25 Bug 2). Fall through
                        # to the "create new session" path below.
                        if session.status == SessionStatus.COMPLETED:
                            debug_logger.info(
                                f"Session {session_id} on disk is "
                                "completed; starting a fresh session"
                            )
                            try:
                                current_session_file.unlink()
                            except Exception as e:
                                debug_logger.error(f"Error removing stale current-session-id: {e}")
                        else:
                            self.session_cache[session_id] = session
                            self._current_session_id = session_id
                            return session_id
                    else:
                        debug_logger.warning(
                            f"Session {session_id} not found on disk, creating new session"
                        )

                except Exception as e:
                    debug_logger.error(f"Error reading current session ID: {e}")

        # Create new session if none exists or is valid
        debug_logger.info("Creating new session")
        # Deliberately still "_unbound_". Unlike the hook-bound site below,
        # this path has no caller-supplied working directory -- it can only
        # use the *server process* cwd, which under the systemd HTTP
        # deployment is pinned to the session-intelligence checkout and would
        # stamp that name onto every caller's session. Callers reaching here
        # via allow_unbound=True have also explicitly opted into the legacy
        # sentinel; see tests/test_session_recall_project_binding.py::
        # test_log_without_create_with_allow_unbound_uses_sentinel.
        result = self._create_session(
            mode="auto",
            project_name="_unbound_",
            metadata={},  # issue #241: sentinel path, never the server cwd
            session_name=None,
        )

        if result.status == "success":
            self._current_session_id = result.session_id
            # Only write to file if filesystem is enabled
            if self.use_filesystem:
                current_session_file = self.claude_sessions_path.parent / "current-session-id"
                current_session_file.write_text(result.session_id + "\n")
                debug_logger.info(f"Saved new session ID to file: {result.session_id}")
            else:
                debug_logger.info(f"New session ID (memory only): {result.session_id}")
            return result.session_id

        debug_logger.error(f"Failed to create session: {result.message}")
        return None

    def _get_project_session_path(self) -> Path:
        """
        Get the session intelligence path for the current project.

        Looks for project root by finding common markers, then uses
        .claude/session-intelligence within that project.
        """
        current_path = Path.cwd()

        # Look for common project root markers
        project_markers = [
            ".git",
            "pyproject.toml",
            "package.json",
            "Cargo.toml",
            "go.mod",
            ".project",
            "composer.json",
        ]

        # Start from current directory and walk up to find project root
        for path in [current_path] + list(current_path.parents):
            for marker in project_markers:
                if (path / marker).exists():
                    return path / ".claude" / "session-intelligence"

        # Fallback to current directory if no project root found
        return current_path / ".claude" / "session-intelligence"

    # ===== SESSION LIFECYCLE MANAGEMENT =====

    async def session_manage_lifecycle(
        self,
        operation: str,
        mode: str = "local",
        project_name: str | None = None,
        project_path: str | None = None,
        metadata: dict[str, Any] | None = None,
        auto_recovery: bool = True,
        session_id: str | None = None,
        session_name: str | None = None,
        allow_unbound: bool = False,
        include_details: bool = False,
        parent_project_name: str | None = None,
        rebind_project: bool = False,
        previous_session_id: str | None = None,
        start_source: str | None = None,
    ) -> SessionResult:
        """
        Comprehensive session lifecycle management with intelligent tracking.

        create (adopt path), finalize and validate return a compact summary in
        session_data by default; pass include_details=True for the full
        Session, or page through steps with session_get_steps.

        Consolidates: claudecode_create_session_metadata,
            claudecode_get_or_create_session_id,
            claudecode_create_session_notes,
            claudecode_finalize_session_summary,
            claudecode_save_session_state,
            claudecode_capture_enhanced_state

        The resume/finalize/validate operations require at least one of
        session_id, session_name, or project_name (derived from project_path
        as a last resort). Pass allow_unbound=True to opt into the legacy
        ambient-session fallback (deprecated). project_name/project_path
        remain optional for create. If create is given a session_id, that id
        is used verbatim (e.g. to bind to Claude Code's native session UUID)
        instead of minting a new one; if a session already exists under that
        id, it is adopted idempotently rather than replaced (issue #115); a completed or abandoned
        session is reactivated on adoption (issue #218). On adopt, a different
        non-empty session_name replaces the stored one (latest wins, #281);
        parent_project_name sets the bound project's parent (rejections become
        ``warnings``); rebind_project=True moves an adopted session (and its
        entries scoped to the old name) to a different project_name.

        On create (new or adopt), previous_session_id links the session to the
        one it replaced after /clear, /compact or /resume (stored as
        metadata.parent_session; first link wins) and start_source records how
        the session started. Rejected links are reported in ``warnings``; the
        predecessor row is never modified (issue #284).
        """
        try:
            result = await self._manage_lifecycle_impl(
                operation,
                mode,
                project_name,
                project_path,
                metadata,
                auto_recovery,
                session_id=session_id,
                session_name=session_name,
                allow_unbound=allow_unbound,
                include_details=include_details,
                parent_project_name=parent_project_name,
                rebind_project=rebind_project,
                previous_session_id=previous_session_id,
                start_source=start_source,
            )
            # Issue #241: say who supplied the recorded path. No session_data
            # (e.g. an error/no-row result) leaves it unset (legacy fallback).
            data = result.session_data
            if data is not None:
                recorded = data.get("project_path") if isinstance(data, dict) else data.project_path
                result.project_path_source = path_source(
                    recorded, usable_project_path(project_path)
                )
            await self._fill_parent_project(result)
            await self._fill_session_link(result, data)
            return result
        except SessionContextRequiredError:
            raise
        except Exception as e:
            return SessionResult(
                session_id="error",
                operation=operation,
                status="error",
                message=f"Session lifecycle error: {str(e)}",
            )

    async def _manage_lifecycle_impl(
        self,
        operation: str,
        mode: str,
        project_name: str | None,
        project_path: str | None,
        metadata: dict[str, Any] | None,
        auto_recovery: bool,
        session_id: str | None = None,
        session_name: str | None = None,
        allow_unbound: bool = False,
        include_details: bool = False,
        parent_project_name: str | None = None,
        rebind_project: bool = False,
        previous_session_id: str | None = None,
        start_source: str | None = None,
    ) -> SessionResult:
        """Session lifecycle management.

        Forwards session_id/session_name/project_name/project_path/
        allow_unbound into the resume/finalize/validate branches -- issue
        #77: these used to be dropped here, so a caller-supplied scope
        (e.g. the Stop hook's project_name) was silently discarded and
        finalize/resume/validate fell back to ambient session_cache state
        shared across every project on the HTTP transport.
        """

        if operation == "create":
            if isinstance(project_name, str):
                # Store the same trimmed name the projects table will see.
                project_name = project_name.strip() or None
            create_metadata = dict(metadata or {})
            if not create_metadata.get("project_path") and project_path:
                # Relative paths would resolve against the server's cwd, not the
                # caller's, so only an absolute path is recorded (issue #72).
                if Path(project_path).is_absolute():
                    create_metadata["project_path"] = project_path

            # Issue #115 (cause 1): `create` used to always mint a fresh
            # `session-<ts>-<hex>` id, while SubagentStop/SubagentStart hooks
            # call session_track_execution(session_id=<native Claude Code
            # session UUID>), which _track_execution_sync auto-creates under
            # that literal UUID (issue #33). The two id-spaces could never
            # meet, so a caller-supplied session_id here must be honored
            # verbatim instead of discarded, AND if the hooks already created
            # (and populated) that row, `create` must adopt it idempotently
            # rather than clobbering it with a blank session. This process's
            # session_cache may not hold that row at all -- e.g. after a
            # `systemctl --user restart` the cache is empty but the row (and
            # its agent_executions) persist in the database -- so adoption
            # reuses `_hydrate_session`, the same cache-miss-falls-back-to-DB
            # recovery path `_hydrate_session`'s own callers rely on
            # (issue #103), rather than a shallow `Session.model_validate`
            # that would silently drop agents_executed/decisions.
            if session_id:
                existing = await self._hydrate_session(session_id)

                if existing is not None:
                    adopted = await self._adopt_existing_session(
                        existing,
                        project_name=project_name,
                        new_path=usable_project_path(create_metadata.get("project_path")),
                        session_name=session_name,
                        rebind_project=rebind_project,
                        include_details=include_details,
                        extra_metadata=create_metadata,
                        previous_session_id=previous_session_id,
                        start_source=start_source,
                    )
                    return await self._finish_create(adopted, parent_project_name)

            created_path = usable_project_path(create_metadata.get("project_path"))
            if not project_name and created_path:
                # Same derivation as session_log_decision; a derived UNBOUND
                # result is discarded so the row is not hidden behind the sentinel.
                derived_name, derived_parent = derive_project_identity(created_path)
                if derived_name != UNBOUND:
                    project_name = derived_name
                    # A linked worktree keeps its repository as parent even when
                    # the caller did not pass parent_project_name.
                    if parent_project_name is None:
                        parent_project_name = derived_parent

            result = self._create_session(
                mode,
                project_name,
                create_metadata,
                session_name=session_name,
                session_id=session_id,
            )
            if isinstance(result.session_data, Session):
                if isinstance(start_source, str) and start_source in _START_SOURCES:
                    # A valid explicit start_source beats metadata.start_source.
                    result.session_data.metadata.custom_attributes.pop("start_source", None)
                await self._link_previous_session(
                    result.session_data, previous_session_id, start_source, result.warnings
                )
                if self.use_filesystem:
                    self._write_session_metadata_file(result.session_data)
            # Persist session to DB so FK references work
            if result.status == "success" and self.database:
                if not isinstance(result.session_data, Session):
                    debug_logger.error(
                        f"Session {result.session_id} reported success but has no "
                        "session_data; skipping DB persistence"
                    )
                else:
                    try:
                        await self.database.save_session(
                            result.session_data.model_dump(mode="python")
                        )
                    except Exception as e:
                        debug_logger.error(f"Error persisting session to DB: {e}")
                        result.warnings.append(
                            {
                                "kind": "session_persist_failed",
                                "message": (
                                    "session is cached in memory but the database write "
                                    "failed; it may not survive a restart"
                                ),
                            }
                        )
            return await self._finish_create(result, parent_project_name)
        elif operation == "resume":
            return await self._resume_session(
                auto_recovery,
                session_id=session_id,
                session_name=session_name,
                project_name=project_name,
                project_path=project_path,
                allow_unbound=allow_unbound,
            )
        elif operation == "finalize":
            return await self._finalize_session(
                session_id=session_id,
                session_name=session_name,
                project_name=project_name,
                project_path=project_path,
                allow_unbound=allow_unbound,
                include_details=include_details,
            )
        elif operation == "validate":
            return await self._validate_session(
                session_id=session_id,
                session_name=session_name,
                project_name=project_name,
                project_path=project_path,
                allow_unbound=allow_unbound,
                include_details=include_details,
            )
        else:
            return SessionResult(
                session_id="error",
                operation=operation,
                status="error",
                message=f"Unknown operation: {operation}",
            )

    async def _adopt_existing_session(
        self,
        existing: Session,
        *,
        project_name: str | None,
        new_path: str | None,
        session_name: str | None,
        rebind_project: bool,
        include_details: bool,
        extra_metadata: dict[str, Any] | None = None,
        previous_session_id: str | None = None,
        start_source: str | None = None,
    ) -> SessionResult:
        """Create-adopt of an existing session row (issues #115, #218, #241, #281, #284)."""
        session_id = existing.id
        self._current_session_id = session_id
        self._current_session_set_in_process = True
        message = f"Session {session_id} already exists; adopted existing session"
        warnings: list[dict[str, Any]] = []
        changed = False
        # Issue #218: a completed/abandoned session being reused must
        # become active again, or status='active' filters (e.g.
        # find_recent_session_by_project) and the reaper stop seeing it.
        if existing.status in (SessionStatus.COMPLETED, SessionStatus.ABANDONED):
            prior_status = existing.status.value
            existing.status = SessionStatus.ACTIVE
            existing.completed = None
            existing.last_seen_at = datetime.now(UTC)
            message = (
                f"Session {session_id} already exists; adopted and "
                f"reactivated existing session (was {prior_status})"
            )
            changed = True
        # Issue #281: the latest non-empty name wins (a rename re-sends create).
        if session_name and existing.session_name != session_name:
            if existing.session_name:
                message += f"; renamed session_name {existing.session_name!r} -> {session_name!r}"
            existing.session_name = session_name
            changed = True
        # Issue #284: caller metadata fills gaps (never overwrites), and the
        # optional predecessor link / start_source are recorded.
        # The link runs first so an explicit start_source beats metadata.start_source.
        if await self._link_previous_session(existing, previous_session_id, start_source, warnings):
            changed = True
        if self._merge_caller_metadata(existing, extra_metadata):
            changed = True
        # _merge_caller_metadata may add an invalid metadata start_source.
        if await self._link_previous_session(existing, None, None, warnings):
            changed = True
        # Issue #241: adopting a hook-created (sentinel-path) session
        # with a real path binds it; a real stored path is kept.
        # The stored scope before any healing: entries still carry it, so the
        # rebind must move them from here, not from the healed values.
        orig_name = existing.project_name
        orig_path = existing.project_path
        if self._heal_session_path(existing, new_path, project_name):
            changed = True
        moved_from: dict[str, str | None] | None = None
        if rebind_project and project_name and project_name != orig_name:
            moved_from = {"project_name": orig_name, "project_path": orig_path}
            existing.project_name = project_name
            if new_path:
                existing.project_path = new_path
            changed = True
        elif (
            not rebind_project
            and project_name
            and project_name != existing.project_name
            and existing.project_name not in (UNBOUND, "unknown")
        ):
            warnings.append(
                {
                    "kind": "project_name_ignored",
                    "message": (
                        f"session {session_id} is bound to project_name="
                        f"{existing.project_name!r}; caller passed {project_name!r}, "
                        "which was ignored. Pass rebind_project=true to move the "
                        "session (and its entries) to the new project."
                    ),
                }
            )
        moved_counts: dict[str, int] | None = None
        if changed:
            self.mark_dirty(session_id)
            if self.use_filesystem and (self.claude_sessions_path / session_id).is_dir():
                self._write_session_metadata_file(existing)
            if self.database:
                if moved_from is not None:
                    # Rebind first: it moves the session row and its entries in one
                    # transaction, so a failure leaves nothing half-moved. The
                    # save_session that follows only persists the other fields.
                    try:
                        moved_counts = await self.database.rebind_session_project(
                            session_id,
                            existing.project_name,
                            new_path,
                            moved_from["project_name"],
                            moved_from["project_path"],
                        )
                    except Exception:
                        # Keep the cache in step with the unchanged database rows.
                        existing.project_name = orig_name
                        existing.project_path = orig_path
                        raise
                await self.database.save_session(existing.model_dump(mode="python"))
        return SessionResult(
            session_id=session_id,
            operation="create",
            status="success",
            message=message,
            session_data=(existing if include_details else self._compact_session_data(existing)),
            next_steps=["Initialize agent tracking", "Set up workflow state"],
            warnings=warnings,
            moved_from=moved_from,
            moved_counts=moved_counts if moved_from is not None else None,
        )

    @staticmethod
    def _merge_caller_metadata(session: Session, extra: dict[str, Any] | None) -> bool:
        """Merge caller metadata into an adopted session without overwriting (issue #284).

        git_branch/git_commit fill typed gaps; other keys (e.g. the SessionStart
        hook's claude_session_id) go to custom_attributes. user, tags and
        project_path are handled elsewhere. Returns True if anything changed.
        """
        meta = session.metadata
        changed = False
        tags = (extra or {}).get("tags")
        if isinstance(tags, list):
            for tag in tags:
                if isinstance(tag, str) and tag not in meta.tags:
                    meta.tags.append(tag)
                    changed = True
        user = (extra or {}).get("user")
        if isinstance(user, str) and user and meta.user == "claude" and user != "claude":
            # "claude" is the create default, so it is a gap, not a caller choice.
            meta.user = user
            changed = True
        for key, value in (extra or {}).items():
            if key in _CREATE_TYPED_METADATA_KEYS or value is None:
                continue
            if key in ("git_branch", "git_commit"):
                if getattr(meta, key) is None:
                    setattr(meta, key, value)
                    changed = True
            elif key not in meta.custom_attributes:
                meta.custom_attributes[key] = value
                changed = True
        return changed

    async def _link_previous_session(
        self,
        session: Session,
        previous_session_id: str | None,
        start_source: str | None,
        warnings: list[dict[str, Any]],
    ) -> bool:
        """Record the predecessor link and start_source on ``session`` (issue #284).

        First link wins: a different later value gives ``previous_session_conflict``;
        a self-link gives ``previous_session_self``; an id with no session gives
        ``previous_session_unknown``. The predecessor itself is never touched.
        Returns True if the session metadata changed.
        """
        meta = session.metadata
        changed = False
        prev = previous_session_id.strip() if isinstance(previous_session_id, str) else ""
        if prev:
            if prev == session.id:
                kind, text = "previous_session_self", "previous_session_id equals this session"
            elif meta.parent_session == prev:
                kind, text = "", ""
            elif meta.parent_session:
                kind = "previous_session_conflict"
                text = f"already linked to {meta.parent_session!r}; {prev!r} was not stored"
            else:
                exists = await self._session_exists(prev)
                if exists is None:
                    kind, text = (
                        "previous_session_lookup_failed",
                        f"could not look up {prev!r}; link not stored, retry",
                    )
                elif not exists:
                    kind, text = "previous_session_unknown", f"no session {prev!r}"
                elif meta.parent_session and meta.parent_session != prev:
                    # Re-checked after the await: a concurrent call may have
                    # linked this session meanwhile; the first link wins.
                    kind = "previous_session_conflict"
                    text = f"already linked to {meta.parent_session!r}; {prev!r} was not stored"
                else:
                    if meta.parent_session != prev:
                        meta.parent_session = prev
                        changed = True
                    kind, text = "", ""
            if kind:
                warnings.append({"kind": kind, "message": text})
        if start_source is not None:
            if isinstance(start_source, str) and start_source in _START_SOURCES:
                if "start_source" not in meta.custom_attributes:
                    meta.custom_attributes["start_source"] = start_source
                    changed = True
            else:
                warnings.append(
                    {
                        "kind": "start_source_invalid",
                        "message": f"start_source must be one of {sorted(_START_SOURCES)}",
                    }
                )
        # A metadata-supplied start_source is validated like the explicit one.
        stored = meta.custom_attributes.get("start_source")
        if stored is not None and not (isinstance(stored, str) and stored in _START_SOURCES):
            del meta.custom_attributes["start_source"]
            changed = True
            warnings.append(
                {
                    "kind": "start_source_invalid",
                    "message": f"metadata.start_source must be one of {sorted(_START_SOURCES)}",
                }
            )
        return changed

    async def _session_exists(self, session_id: str) -> bool | None:
        """Read-only existence check that never hydrates or dirties session_cache.

        Returns None when the lookup itself failed (not the same as missing).
        """
        if session_id in self.session_cache:
            return True
        if not self.database:
            return False
        try:
            return bool(await self.database.get_session(session_id))
        except Exception as e:
            debug_logger.warning(f"Predecessor lookup failed for {session_id!r}: {e!r}")
            return None

    def _write_session_metadata_file(self, session: Session) -> None:
        """Rewrite session-metadata.json so filesystem resume sees link/metadata edits."""
        try:
            path = self.claude_sessions_path / session.id / "session-metadata.json"
            with open(path, "w") as f:
                json.dump(session.model_dump(), f, indent=2, default=str)
        except Exception as e:
            debug_logger.warning(f"Session metadata file rewrite skipped: {e!r}")

    async def _fill_session_link(self, result: SessionResult, data: Any) -> None:
        """Set top-level previous_session_id/start_source on a lifecycle result (issue #284).

        Reads the Session in hand, else the cache, else the stored row directly;
        never hydrates, so a finalized session is not put back in session_cache.
        """
        meta: Any
        if isinstance(data, dict) and "previous_session_id" in data and "start_source" in data:
            # Compact result (no metadata blob): it already carries both fields.
            result.previous_session_id = data["previous_session_id"]
            result.start_source = data["start_source"]
            return
        if isinstance(data, Session):
            meta = data.metadata
        elif (cached := self.session_cache.get(result.session_id)) is not None:
            meta = cached.metadata
        elif self.database and result.session_id not in ("error", "none"):
            try:
                row = await self.database.get_session(result.session_id)
            except Exception as e:
                debug_logger.warning(f"Session link lookup skipped: {e!r}")
                return
            meta = (row or {}).get("metadata")
            if not isinstance(meta, dict):
                return
        else:
            return
        if isinstance(meta, dict):
            parent = meta.get("parent_session")
            attrs = meta.get("custom_attributes") or {}
        else:
            parent, attrs = meta.parent_session, meta.custom_attributes
        result.previous_session_id = parent
        result.start_source = attrs.get("start_source")

    async def _fill_parent_project(self, result: SessionResult) -> None:
        """Fill ``parent_project_name`` from the projects table when still unset.

        A lookup failure is logged and leaves the field null.
        """
        if result.parent_project_name is not None or not self.database:
            return
        data = result.session_data
        if data is None:
            # e.g. the resume filesystem fallback returns no session_data but
            # caches the loaded session under its id.
            data = self.session_cache.get(result.session_id)
        if data is None:
            return
        name = data.get("project_name") if isinstance(data, dict) else data.project_name
        if not name or name in (UNBOUND, "unknown"):
            return
        try:
            project = await self.database.get_project(name)
        except Exception as e:
            # %r-style escaping keeps caller-supplied newlines out of the log.
            debug_logger.warning(f"Parent project lookup skipped for {name!r}: {e!r}")
            return
        if project:
            result.parent_project_name = project["parent_name"]

    async def _finish_create(
        self, result: SessionResult, parent_project_name: str | None
    ) -> SessionResult:
        """Apply the optional ``parent_project_name`` to a bound session (issue #281).

        Reuses session_set_project_parent (validation, cycle check, idempotent
        upsert); a rejection becomes a warning and create still succeeds.
        """
        parent = parent_project_name.strip() if isinstance(parent_project_name, str) else ""
        if not parent or result.status != "success":
            return result
        data = result.session_data
        name = (
            data.get("project_name")
            if isinstance(data, dict)
            else getattr(data, "project_name", None)
        )
        result.parent_project_name = parent
        if not name or name in (UNBOUND, "unknown"):
            result.warnings.append(
                {
                    "kind": "parent_project_skipped",
                    "message": "session has no project_name; parent_project_name was not applied.",
                }
            )
        elif parent != name:
            outcome = await self.session_set_project_parent(name, parent)
            if outcome.get("status") == "error":
                result.warnings.append(
                    {"kind": "parent_project_rejected", "message": str(outcome.get("message"))}
                )
        return result

    def _create_session(
        self,
        mode: str,
        project_name: str | None,
        metadata: dict[str, Any],
        session_name: str | None = None,
        session_id: str | None = None,
    ) -> SessionResult:
        """Create a new session with comprehensive setup.

        If `session_id` is provided, it is used verbatim as the cache/DB key
        instead of minting a `session-...` id. This lets callers bind a
        session to an externally-supplied identifier (e.g. Claude Code's
        native subagent session UUID) so later lookups by that same id hit
        the cache instead of failing.

        `project_name` may be None (e.g. the `create` lifecycle operation has
        no project scope to offer); the `project_name or "unknown"` below
        already coalesces that case when constructing the stored `Session`.
        """
        session_id = (
            session_id
            or f"session-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        )

        # Create session metadata
        session_metadata = SessionMetadata(
            session_type="development",
            environment=mode,
            user=metadata.get("user", "claude"),
            git_branch=metadata.get("git_branch"),
            git_commit=metadata.get("git_commit"),
            tags=metadata.get("tags", []),
            custom_attributes={
                k: v
                for k, v in metadata.items()
                if k not in _CREATE_TYPED_METADATA_KEYS
                and k not in ("git_branch", "git_commit")
                and v is not None
            },
        )

        # Create session object
        session = Session(
            id=session_id,
            started=datetime.now(UTC),
            mode=mode,
            project_name=project_name or "unknown",
            project_path=metadata.get("project_path") or UNKNOWN_PROJECT_PATH,
            session_name=session_name,
            metadata=session_metadata,
            health_status=HealthStatus(),
            performance_metrics=PerformanceMetrics(),
        )

        # Cache session in memory
        self.session_cache[session_id] = session
        self._current_session_id = session_id
        self._current_session_set_in_process = True  # in-process creation

        # Only create filesystem artifacts if enabled
        if self.use_filesystem:
            session_dir = self.claude_sessions_path / session_id
            session_dir.mkdir(exist_ok=True)
            (session_dir / "agents").mkdir(exist_ok=True)

            metadata_file = session_dir / "session-metadata.json"
            with open(metadata_file, "w") as f:
                json.dump(session.model_dump(), f, indent=2, default=str)
            debug_logger.info(f"Saved session to filesystem: {session_dir}")
        else:
            debug_logger.info(f"Session {session_id} created in memory only")

        return SessionResult(
            session_id=session_id,
            operation="create",
            status="success",
            message=f"Session {session_id} created successfully",
            session_data=session,
            next_steps=["Initialize agent tracking", "Set up workflow state"],
        )

    async def _resume_session(
        self,
        auto_recovery: bool,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
    ) -> SessionResult:
        """Resume an existing session with recovery if needed.

        Requires at least one of session_id, session_name, or project_name
        (or an absolute project_path a project_name can be derived from), or
        allow_unbound=True. Issue #77: this used to pick
        `list(self.session_cache.keys())[-1]` -- whichever project last
        created a session in the shared HTTP-transport engine -- with no
        scope check at all.
        """
        if (
            not (session_id or session_name or project_name)
            and not allow_unbound
            and project_path
            and project_path != UNKNOWN_PROJECT_PATH
            and Path(project_path).is_absolute()
        ):
            derived_name = derive_project_name(project_path)
            if derived_name != UNBOUND:
                project_name = derived_name

        if not (session_id or session_name or project_name) and not allow_unbound:
            raise SessionContextRequiredError(
                "session_manage_lifecycle(resume) requires at least one of: "
                "session_id, session_name, project_name. "
                "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
            )

        try:
            resolved = await self._resolve_session_context(
                session_id=session_id,
                session_name=session_name,
                project_name=project_name,
                allow_unbound=allow_unbound,
                create_if_missing=False,
                project_path=project_path,
            )
        except ValueError:
            resolved = None

        # Scoped cache lookup (replaces the ambient last-cache-key pick)
        # Issue #144: on a cache miss (e.g. after a restart, with
        # use_filesystem=False) load the session from the database via
        # _hydrate_session, which also caches it. Resume changes neither status
        # nor dirty state, so a hydrated session needs no extra handling.
        if resolved is not None:
            from_cache = resolved.session_id in self.session_cache
            session = await self._hydrate_session(resolved.session_id)
            if session is not None:
                resumed_id = resolved.session_id
                self._current_session_id = resumed_id
                source = "cache" if from_cache else "database"
                return SessionResult(
                    session_id=resumed_id,
                    operation="resume",
                    status="success",
                    message=f"Resumed session {resumed_id} from {source}",
                    session_data=session,
                    recovery_options=(
                        ["Validate continuity", "Check health"] if auto_recovery else []
                    ),
                )

        # If filesystem enabled, try to load from disk
        if self.use_filesystem:
            try:
                session_dirs = [d for d in self.claude_sessions_path.iterdir() if d.is_dir()]
                if session_dirs:
                    latest_session_dir = max(session_dirs, key=lambda x: x.stat().st_mtime)
                    session_id = latest_session_dir.name

                    metadata_file = latest_session_dir / "session-metadata.json"
                    if metadata_file.exists():
                        with open(metadata_file) as f:
                            session_data = json.load(f)
                            session = Session.model_validate(session_data)
                            self.session_cache[session_id] = session
                            self._current_session_id = session_id

                    return SessionResult(
                        session_id=session_id,
                        operation="resume",
                        status="success",
                        message=f"Resumed session {session_id} from filesystem",
                        recovery_options=(
                            ["Validate continuity", "Check health"] if auto_recovery else []
                        ),
                    )
            except Exception as e:
                debug_logger.error(f"Error resuming from filesystem: {e}")

        return SessionResult(
            session_id="none",
            operation="resume",
            status="error",
            message="No existing sessions found",
        )

    async def _finalize_session(
        self,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
        include_details: bool = False,
    ) -> SessionResult:
        """Finalize current session with comprehensive summary.

        Persists status='completed' to the database so that subsequent
        find_recent_session_by_project(status='active') queries stop
        returning this session, and removes the session from the
        in-memory cache so disk reloads don't resurrect stale state
        (see issue #25).

        Requires at least one of session_id, session_name, or project_name
        (or an absolute project_path a project_name can be derived from), or
        allow_unbound=True. Issue #77: this used to resolve the target
        session via `_get_or_create_current_session_id()`, which is ambient
        process-wide state -- on the HTTP transport's single shared engine,
        that could finalize a DIFFERENT project's session than the caller's.
        """
        if (
            not (session_id or session_name or project_name)
            and not allow_unbound
            and project_path
            and project_path != UNKNOWN_PROJECT_PATH
            and Path(project_path).is_absolute()
        ):
            derived_name = derive_project_name(project_path)
            if derived_name != UNBOUND:
                project_name = derived_name

        if not (session_id or session_name or project_name) and not allow_unbound:
            raise SessionContextRequiredError(
                "session_manage_lifecycle(finalize) requires at least one of: "
                "session_id, session_name, project_name. "
                "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
            )

        try:
            resolved = await self._resolve_session_context(
                session_id=session_id,
                session_name=session_name,
                project_name=project_name,
                allow_unbound=allow_unbound,
                create_if_missing=False,
                project_path=project_path,
            )
        except ValueError:
            resolved = None

        if resolved is None:
            # #145: an explicit id that resolves to nothing is reported by id.
            if session_id:
                return SessionResult(
                    session_id=session_id,
                    operation="finalize",
                    status="error",
                    message=f"Session {session_id!r} not found",
                )
            return SessionResult(
                session_id="none",
                operation="finalize",
                status="error",
                message="No active session to finalize",
            )

        # #145: hydrate DB-only sessions (e.g. abandoned) instead of discarding the id.
        session = await self._hydrate_session(resolved.session_id)
        if session is None:
            return SessionResult(
                session_id=resolved.session_id,
                operation="finalize",
                status="error",
                message=f"Session {resolved.session_id!r} not found",
            )

        session_id = resolved.session_id
        self.mark_dirty(session_id)

        # Update session status
        session.status = SessionStatus.COMPLETED
        session.completed = datetime.now(UTC)

        # Calculate final metrics
        total_time = (session.completed - session.started).total_seconds() * 1000
        session.performance_metrics.total_execution_time_ms = int(total_time)

        # Issue #70: reconcile executions that never reported a stop event.
        # #40 only transitions an AgentExecution out of RUNNING when the
        # SubagentStop hook fires (phase == "agent_stop"). If that event never
        # arrives -- agent killed, hook fails/times out, session ends
        # mid-flight -- the row stays RUNNING forever, permanently inflating
        # the success_rate denominator (see get_agent_stats). ABANDONED is
        # distinct from ERROR: "never reported" is not "failed". This must
        # happen BEFORE the session is persisted below, and each reconciled
        # execution must also be persisted individually since agent_executions
        # is a separate table from sessions.
        # Issue #208: INTERNAL_AGENT_NAMES executions are hook-side containers
        # that never get agent_stop by design, so they close as INDETERMINATE
        # (no outcome to judge), not ABANDONED.
        reconciled_at = session.completed
        for agent_exec in session.agents_executed:
            if agent_exec.status != ExecutionStatus.RUNNING:
                continue
            closed_status = (
                ExecutionStatus.INDETERMINATE
                if agent_exec.agent_name in INTERNAL_AGENT_NAMES
                else ExecutionStatus.ABANDONED
            )
            agent_exec.status = closed_status
            agent_exec.completed = reconciled_at
            for step in agent_exec.execution_steps:
                if step.status == ExecutionStatus.RUNNING:
                    step.status = closed_status
                    step.completed = reconciled_at
            if self.database:
                try:
                    exec_data = agent_exec.model_dump(mode="python")
                    exec_data["session_id"] = session_id
                    await self.database.save_agent_execution(exec_data)
                except Exception as e:
                    debug_logger.error(
                        f"Error persisting reconciled ({closed_status.value}) execution "
                        f"{agent_exec.execution_id}: {e}"
                    )

        # Issue #115: recompute after the RUNNING->ABANDONED reconciliation
        # above (which changes the successful/failed split) and before the
        # session is persisted/returned below, so both the stored row and
        # this call's session_data carry correct counters.
        self._recompute_derived_metrics(session)

        # Persist completed status to DB (issue #25 Bug 1). Without this,
        # the row stays status='active' forever and stale sessions keep
        # matching find_recent_session_by_project lookups.
        if self.database:
            try:
                await self.database.save_session(session.model_dump(mode="python"))
            except Exception as e:
                debug_logger.error(f"Error persisting finalized session to DB: {e}")

        # Only do filesystem operations if enabled
        if self.use_filesystem:
            session_dir = self.claude_sessions_path / session_id
            metadata_file = session_dir / "session-metadata.json"
            with open(metadata_file, "w") as f:
                json.dump(session.model_dump(), f, indent=2, default=str)

            current_session_file = self.claude_sessions_path.parent / "current-session-id"
            try:
                if current_session_file.exists():
                    current_session_file.unlink()
                    debug_logger.info(f"Removed current-session-id file: {current_session_file}")
            except Exception as e:
                debug_logger.error(f"Error removing current-session-id file: {e}")
        else:
            debug_logger.info(f"Session {session_id} finalized in memory only")

        # Clear in-memory current session and drop from cache so disk
        # reloads can't resurrect this completed session (issue #25 Bug 2).
        self._current_session_id = None
        self.session_cache.pop(session_id, None)

        return SessionResult(
            session_id=session_id,
            operation="finalize",
            status="success",
            message=f"Session {session_id} finalized successfully",
            session_data=session if include_details else self._compact_session_data(session),
        )

    async def _validate_session(
        self,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
        include_details: bool = False,
    ) -> SessionResult:
        """Validate session continuity and health.

        Requires at least one of session_id, session_name, or project_name
        (or an absolute project_path a project_name can be derived from), or
        allow_unbound=True. Issue #77: this used to pick
        `list(self.session_cache.keys())[-1]` with no scope check.
        """
        if (
            not (session_id or session_name or project_name)
            and not allow_unbound
            and project_path
            and project_path != UNKNOWN_PROJECT_PATH
            and Path(project_path).is_absolute()
        ):
            derived_name = derive_project_name(project_path)
            if derived_name != UNBOUND:
                project_name = derived_name

        if not (session_id or session_name or project_name) and not allow_unbound:
            raise SessionContextRequiredError(
                "session_manage_lifecycle(validate) requires at least one of: "
                "session_id, session_name, project_name. "
                "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
            )

        try:
            resolved = await self._resolve_session_context(
                session_id=session_id,
                session_name=session_name,
                project_name=project_name,
                allow_unbound=allow_unbound,
                create_if_missing=False,
                project_path=project_path,
            )
        except ValueError:
            resolved = None

        if resolved is None:
            # #145: an explicit id that resolves to nothing is reported by id.
            if session_id:
                return SessionResult(
                    session_id=session_id,
                    operation="validate",
                    status="error",
                    message=f"Session {session_id!r} not found",
                )
            return SessionResult(
                session_id="none",
                operation="validate",
                status="error",
                message="No active session to validate",
            )

        # #145: hydrate DB-only sessions (e.g. abandoned) instead of discarding the id.
        session = await self._hydrate_session(resolved.session_id)
        if session is None:
            return SessionResult(
                session_id=resolved.session_id,
                operation="validate",
                status="error",
                message=f"Session {resolved.session_id!r} not found",
            )

        session_id = resolved.session_id
        self.mark_dirty(session_id)

        # Perform validation checks
        issues = []

        # Only check filesystem if enabled
        if self.use_filesystem:
            session_dir = self.claude_sessions_path / session_id
            if not session_dir.exists():
                issues.append("Session directory missing")
            if not (session_dir / "session-metadata.json").exists():
                issues.append("Session metadata file missing")

        # Update health status
        session.health_status.continuity_valid = len(issues) == 0
        session.health_status.files_valid = len(issues) == 0
        session.health_status.overall_score = 100.0 if not issues else 50.0
        session.health_status.issues = issues

        # Issue #115: validate returns session_data=session, and decisions
        # logged via session_log_decision since this session was last built
        # or hydrated don't update performance_metrics themselves -- derive
        # the counters here so this read-back path can't surface stale ones.
        self._recompute_derived_metrics(session)

        status = "success" if not issues else "warning"
        message = (
            "Session validation passed" if not issues else f"Validation issues: {', '.join(issues)}"
        )

        return SessionResult(
            session_id=session_id,
            operation="validate",
            status=status,
            message=message,
            session_data=session if include_details else self._compact_session_data(session),
        )

    @staticmethod
    def _compact_session_data(session: Session) -> dict[str, Any]:
        """Compact lifecycle summary of a Session: ids, status, counts and the
        last 10 agents -- no execution step, command or error bodies."""
        agents = session.agents_executed
        return {
            "id": session.id,
            "project_name": session.project_name,
            "project_path": session.project_path,
            "session_name": session.session_name,
            "status": session.status.value,
            "mode": session.mode,
            "started_at": session.started.isoformat(),
            "completed_at": session.completed.isoformat() if session.completed else None,
            "last_seen_at": session.last_seen_at.isoformat() if session.last_seen_at else None,
            "previous_session_id": session.metadata.parent_session,
            "start_source": session.metadata.custom_attributes.get("start_source"),
            "counts": {
                "agents_executed": len(agents),
                "total_steps": sum(len(a.execution_steps) for a in agents),
                "errors": sum(len(a.errors) for a in agents),
                "decisions": len(session.decisions),
            },
            "recent_agents": [
                {
                    "agent_name": a.agent_name,
                    "agent_type": a.agent_type,
                    "display_name": display_agent_key(a.agent_type, a.agent_name),
                    "status": a.status.value,
                    "step_count": len(a.execution_steps),
                    "error_count": len(a.errors),
                    "started_at": a.started.isoformat(),
                }
                for a in agents[-10:]
            ],
            "details_omitted": True,
        }

    async def session_get_steps(
        self,
        session_id: str,
        agent_name: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Paginated, flattened execution steps of one session.

        limit is clamped to [1, 200], offset to >= 0. Long string fields are
        truncated to 500 chars. Raises ValueError if the session is not found.
        """
        session = await self._hydrate_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")

        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))

        steps: list[dict[str, Any]] = []
        for agent_exec in session.agents_executed:
            if agent_name and agent_name not in (agent_exec.agent_name, agent_exec.agent_type):
                continue
            for step in agent_exec.execution_steps:
                row = step.model_dump(
                    mode="json",
                    exclude={"commands_executed", "patterns_detected", "optimizations_available"},
                )
                row["agent_name"] = agent_exec.agent_name
                row["agent_execution_id"] = agent_exec.execution_id
                row["commands_count"] = len(step.commands_executed)
                for key, value in row.items():
                    if isinstance(value, str) and len(value) > 500:
                        row[key] = value[:500]
                steps.append(row)

        page = steps[offset : offset + limit]
        return {
            "session_id": session_id,
            "total": len(steps),
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(page) < len(steps),
            "steps": page,
        }

    # ===== EXECUTION TRACKING =====

    @staticmethod
    def _stop_has_evidence(step_data: dict[str, Any]) -> bool:
        """True if an agent_stop reports an outcome, tools, or errors (#255)."""
        tool_count = step_data.get("tool_count")
        return bool(
            step_data.get("success") is not None
            or step_data.get("tools_used")
            or (isinstance(tool_count, int) and tool_count > 0)
            or step_data.get("errors")
            or step_data.get("error_count")
        )

    async def session_track_execution(
        self,
        session_id: str | None,
        agent_name: str,
        step_data: dict[str, Any],
        track_patterns: bool = True,
        suggest_optimizations: bool = True,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
    ) -> ExecutionTrackingResult:
        """
        Advanced execution tracking with pattern detection and optimization.

        Consolidates: claudecode_initialize_agent_execution_log,
            claudecode_add_execution_step,
            claudecode_log_execution_step,
            claudecode_write_agent_execution_log,
            claudecode_update_agent_status

        When session_id is omitted, at least one of session_name or
        project_name (or an absolute project_path) is required, unless
        allow_unbound=True opts into the legacy ambient-session fallback.
        A caller-supplied session_id that isn't yet cached (e.g. a hook's
        native Claude Code session UUID) is still auto-bound regardless of
        scope -- that path is unaffected by this guard.
        """
        try:
            return await self._track_execution_sync(
                session_id,
                agent_name,
                step_data,
                track_patterns,
                suggest_optimizations,
                session_name,
                project_name,
                project_path,
                allow_unbound,
            )
        except SessionContextRequiredError:
            raise
        except Exception:
            return ExecutionTrackingResult(
                step_id="error",
                session_id=session_id or "unknown",
                agent_name=agent_name,
                status="error",
                patterns_detected=[],
                optimizations=[],
            )

    async def _track_execution_sync(
        self,
        session_id: str | None,
        agent_name: str,
        step_data: dict[str, Any],
        track_patterns: bool,
        suggest_optimizations: bool,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
    ) -> ExecutionTrackingResult:
        """Execution tracking (retains the `_sync` name for continuity with
        existing call sites/tests; issue #77 made it async so it can resolve
        scope through `_resolve_session_context()`)."""

        debug_logger.info("_track_execution_sync called")
        debug_logger.info(f"session_id: {session_id}")
        debug_logger.info(f"agent_name: {agent_name}")
        debug_logger.info(f"step_data: {step_data}")
        debug_logger.info(f"claude_sessions_path: {self.claude_sessions_path}")
        debug_logger.info(f"session_cache keys: {list(self.session_cache.keys())}")

        # No explicit session_id: resolve scope instead of falling back to
        # ambient `_current_session_id` state, which is shared across every
        # project on the HTTP transport's single engine (issue #77).
        if not session_id:
            if (
                not (session_name or project_name)
                and not allow_unbound
                and project_path
                and project_path != UNKNOWN_PROJECT_PATH
                and Path(project_path).is_absolute()
            ):
                derived_name = derive_project_name(project_path)
                if derived_name != UNBOUND:
                    project_name = derived_name

            if not (session_name or project_name) and not allow_unbound:
                raise SessionContextRequiredError(
                    "session_track_execution requires at least one of: "
                    "session_id, session_name, project_name. "
                    "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
                )

            resolved = await self._resolve_session_context(
                session_id=None,
                session_name=session_name,
                project_name=project_name,
                allow_unbound=allow_unbound,
                project_path=project_path,
                require_unique_for="session_track_execution",
            )
            session_id = resolved.session_id
            debug_logger.info(f"Resolved session_id: {session_id}")
        elif project_name and self.database:
            # #282: an explicit session_id skips the resolver, so validate the
            # caller's project_name against the bound row here. A missing row
            # stays on the existing hydrate/auto-create path below.
            row = await self.database.get_session(session_id)
            bound = row.get("project_name") if row else None
            if bound and bound not in (UNBOUND, "unknown") and bound != project_name:
                raise SessionBindingError(
                    f"session {session_id} is bound to project_name={bound!r}; caller "
                    f"passed project_name={project_name!r}. Nothing was written. Omit "
                    "project_name when passing session_id, or pass the matching one."
                )

        if not session_id:
            debug_logger.error("ERROR: No session_id available after auto-detection")
            return ExecutionTrackingResult(
                step_id="error",
                session_id="unknown",
                agent_name=agent_name,
                status="error-no-session",
                patterns_detected=[],
                optimizations=[],
            )

        # Issue #184: an explicit session_id missing from the cache is
        # normal after a service restart or after _finalize_session evicts
        # it (#25). Hydrate it from the database BEFORE the #108 guard (which
        # consults the cached executions) and before the auto-create block
        # below (which would build a blank session and let the post-call
        # sweep overwrite the persisted row). _hydrate_session caches its
        # result, creates nothing when the row does not exist, and leaves
        # status untouched, so a completed session is not reopened.
        if session_id not in self.session_cache:
            hydrated = await self._hydrate_session(session_id)
            if hydrated is not None:
                self.session_cache[session_id] = hydrated

        # Issue #108: Claude Code's background-task progress summarizer
        # fires a typeless SubagentStop (phase="agent_stop", agent_type=""
        # or "unknown") roughly every 32s with no matching SubagentStart.
        # These are not real agents -- ignore them outright, before the
        # session auto-create block below, so they never spawn a session,
        # bump a heartbeat, or create a step/execution. A stop reporting a
        # real agent_type, or one whose start WAS observed (cached
        # agent_type or a RUNNING execution already tracked), is still
        # recorded exactly as before.
        supplied_agent_type = step_data.get("agent_type") or "unknown"
        if step_data.get("phase") == "agent_stop" and supplied_agent_type == "unknown":
            if agent_name not in self._agent_type_cache:
                cached_session = self.session_cache.get(session_id)
                has_running_execution = cached_session is not None and any(
                    agent_exec.agent_name == agent_name
                    and agent_exec.status == ExecutionStatus.RUNNING
                    for agent_exec in cached_session.agents_executed
                )
                if not has_running_execution:
                    debug_logger.info(
                        f"Ignoring typeless agent_stop with no prior start for "
                        f"agent_name={agent_name!r} (issue #108)"
                    )
                    return ExecutionTrackingResult(
                        step_id="ignored",
                        session_id=session_id,
                        agent_name=agent_name,
                        status="ignored-no-start",
                        patterns_detected=[],
                        optimizations=[],
                    )

        # Issue #255: type-agnostic extension of the guard above. A stop with
        # no execution at all for this agent (no start, no earlier stop) and
        # no evidence (outcome indeterminate, no tools, no errors) is a phantom
        # from a failed SubagentStart + empty transcript. A stop carrying any
        # evidence still creates its row; internal pseudo-agents are untouched.
        if (
            step_data.get("phase") == "agent_stop"
            and agent_name not in INTERNAL_AGENT_NAMES
            and not self._stop_has_evidence(step_data)
        ):
            cached_session = self.session_cache.get(session_id)
            has_execution = cached_session is not None and any(
                agent_exec.agent_name == agent_name for agent_exec in cached_session.agents_executed
            )
            if not has_execution:
                debug_logger.info(
                    f"Ignoring evidence-free agent_stop with no prior start for "
                    f"agent_name={agent_name!r} (issue #255)"
                )
                return ExecutionTrackingResult(
                    step_id="ignored",
                    session_id=session_id,
                    agent_name=agent_name,
                    status="ignored-no-start",
                    patterns_detected=[],
                    optimizations=[],
                )

        if session_id not in self.session_cache:
            debug_logger.info(
                f"session_id {session_id} not in cache; auto-creating and "
                "binding a session-intelligence session to it (likely a "
                "hook-supplied Claude Code native session id)"
            )
            # Issue #241: never fall back to the SERVER's cwd -- that stamps the
            # session with this repo's path/name. Without a usable absolute
            # working_directory the session stays unbound (sentinel path) and
            # is healed by the first later event that does carry one.
            hook_cwd = usable_project_path(step_data.get("working_directory"))
            create_result = self._create_session(
                mode="auto",
                project_name=(derive_project_name(hook_cwd) if hook_cwd else UNBOUND),
                metadata={
                    "project_path": hook_cwd,
                    "tags": ["hook-bound", "claude-native-session"],
                },
                session_name=None,
                session_id=session_id,
            )
            if create_result.status != "success":
                debug_logger.error(
                    f"ERROR: failed to auto-create session for {session_id}: "
                    f"{create_result.message}"
                )
                debug_logger.error(f"Available sessions: {list(self.session_cache.keys())}")
                return ExecutionTrackingResult(
                    step_id="error",
                    session_id=session_id,
                    agent_name=agent_name,
                    status="error-session-not-found",
                    patterns_detected=[],
                    optimizations=[],
                )

        session = self.session_cache[session_id]
        # Issue #190: every mutation below (heartbeat, executions, steps, metrics)
        # belongs to this one session; the post-call sweep persists only it.
        self.mark_dirty(session_id)
        # Issue #241: self-heal a sentinel-path session from a later event that
        # carries a real working_directory. Never overwrites a real path.
        self._heal_session_path(session, usable_project_path(step_data.get("working_directory")))
        debug_logger.info(f"Found session in cache: {session.id}")
        debug_logger.info(f"Session project_path: {session.project_path}")
        debug_logger.info(f"Session agents_executed count: {len(session.agents_executed)}")

        # Issue #82: an execution step is session activity; bump the
        # heartbeat on the in-memory session object. No extra DB write is
        # added here -- the HTTP transport persists session_track_execution's
        # session_cache entry (and its agents_executed) via the existing
        # post-call sweep (_persist_sessions_to_database), so this mutation
        # is picked up without a second save_session call.
        session.last_seen_at = datetime.now(UTC)

        # Create execution step
        # UTC (matches started_at) plus a uuid suffix: parallel tool calls land
        # within the same second and must not share an id.
        stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
        step_id = f"{agent_name}-{stamp}-{uuid.uuid4().hex[:8]}"
        debug_logger.info(f"Created step_id: {step_id}")

        # The SubagentStop hook reports phase="agent_stop" with a "success"
        # flag once an agent finishes. That is the only signal we have to
        # transition an execution out of RUNNING into a terminal state.
        # Issue #138: `success` is tri-state, not boolean. An absent key or
        # an explicit `None` means the transcript parser could not determine
        # an outcome (INDETERMINATE) and must not be conflated with a real
        # observed failure (ERROR). `.get("success")` alone cannot tell
        # "missing" apart from "None" from "False", so check explicitly.
        is_agent_stop = step_data.get("phase") == "agent_stop"
        raw_success = step_data.get("success")
        if raw_success is None:
            terminal_status = ExecutionStatus.INDETERMINATE
        elif raw_success:
            terminal_status = ExecutionStatus.SUCCESS
        else:
            terminal_status = ExecutionStatus.ERROR
        completed_at = datetime.now(UTC) if is_agent_stop else None

        # Issue #108: hooks never send `operation`/`description`; they send
        # `phase` plus raw fields (`command`/`command_base`, `task_subject`,
        # `tools_used`, ...). Prefer explicit values, then derive.
        operation = step_data.get("operation") or step_data.get("phase") or "unknown"
        description = step_data.get("description") or _describe_step(step_data)

        started_at = datetime.now(UTC)

        # Issue #115: hooks report a singular `command` string, and neither
        # `commands_executed` nor `duration_ms` was ever read from step_data --
        # so the notebook's derived "Commands Executed" row was always 0 and no
        # step duration was recorded. Source both here. This does NOT affect
        # session_agent_stats' avg_duration_ms: get_agent_stats in the
        # persistence layer reads the AgentExecution.performance blob and
        # falls back to started_at/completed_at timestamps (#179).
        commands_executed = _build_commands_executed(step_data, started_at)
        duration_ms = step_data.get("duration_ms", 0)

        execution_step = ExecutionStep(
            step_id=step_id,
            step_number=0,  # assigned below, once the owning execution is known
            agent=agent_name,
            operation=operation,
            description=description,
            tools_used=step_data.get("tools_used", []),
            commands_executed=commands_executed,
            started=started_at,
            completed=completed_at,
            duration_ms=duration_ms,
            status=terminal_status if is_agent_stop else ExecutionStatus.RUNNING,
        )
        debug_logger.info(f"Created execution_step: {execution_step}")

        # Pattern detection
        patterns = []
        if track_patterns:
            patterns = self._detect_patterns(agent_name, step_data)

        # Optimization suggestions
        optimizations = []
        if suggest_optimizations:
            optimizations = self._suggest_optimizations(agent_name, step_data)

        execution_step.patterns_detected = patterns
        execution_step.optimizations_available = optimizations

        # Resolve agent_type, preferring a cached real value over an
        # empty/"unknown" one reported on this particular call. See issue
        # #41: the SubagentStop hook can report agent_type as "" (a
        # present-but-falsy key) due to a Claude Code harness quirk, which
        # `.get(key, default)` does not substitute a default for.
        raw_agent_type = step_data.get("agent_type", "unknown")
        if raw_agent_type and raw_agent_type != "unknown":
            resolved_agent_type = raw_agent_type
            self._agent_type_cache[agent_name] = raw_agent_type
        elif agent_name in INTERNAL_AGENT_NAMES:
            # Issue #108: task-manager/bash-executor are internal
            # hook-driven pseudo-agents that never report a real
            # agent_type; label them distinctly instead of "unknown".
            resolved_agent_type = self._agent_type_cache.get(agent_name, "internal")
        else:
            resolved_agent_type = self._agent_type_cache.get(
                agent_name, raw_agent_type or "unknown"
            )

        # Issue #265: an internal pseudo-agent step arriving after the session
        # ended (the hook records the finalize call itself, and conversations
        # continue after finalize) must not leave a RUNNING row that nothing
        # will ever close. Neither reopen the session nor drop the step: fold
        # it into one already-INDETERMINATE execution per agent name, started
        # at or after the session end (the row finalize reconcile closed
        # started before it, so it is never mistaken for a late row).
        late_internal = (
            agent_name in INTERNAL_AGENT_NAMES and session.status in LATE_WRITE_SESSION_STATUSES
        )
        if late_internal:
            execution_step.status = ExecutionStatus.INDETERMINATE
            execution_step.completed = started_at

        # Find or create agent execution
        agent_execution = None
        if late_internal:
            if session.completed is None:
                # An abandoned session may have no end timestamp. Stamp the
                # boundary now so rows that predate the late write (including
                # historical INDETERMINATE ones) are never reused, while
                # later late steps still share the one row created below.
                session.completed = started_at
            ended_at = session.completed
            if ended_at.tzinfo is None:
                ended_at = ended_at.replace(tzinfo=UTC)
            for agent_exec in reversed(session.agents_executed):
                exec_started = agent_exec.started
                if exec_started.tzinfo is None:
                    exec_started = exec_started.replace(tzinfo=UTC)
                if (
                    agent_exec.agent_name == agent_name
                    and agent_exec.status == ExecutionStatus.INDETERMINATE
                    and exec_started >= ended_at
                ):
                    agent_execution = agent_exec
                    break
        else:
            for agent_exec in session.agents_executed:
                if (
                    agent_exec.agent_name == agent_name
                    and agent_exec.status == ExecutionStatus.RUNNING
                ):
                    agent_execution = agent_exec
                    break

        # Issue #174: Claude Code can fire SubagentStop twice for one agent
        # (before and after the SubagentHandback). The first stop already moved
        # the execution to a terminal status, so fold a later stop into the most
        # recent terminal execution of the same agent instead of creating a
        # start-less duplicate. Internal agents reuse fixed names; never fold.
        if not agent_execution and is_agent_stop and agent_name not in INTERNAL_AGENT_NAMES:
            for agent_exec in reversed(session.agents_executed):
                if (
                    agent_exec.agent_name == agent_name
                    and agent_exec.status != ExecutionStatus.RUNNING
                ):
                    agent_execution = agent_exec
                    break

        if not agent_execution:
            from models.session_models import AgentContext, AgentPerformance

            agent_execution = AgentExecution(
                agent_name=agent_name,
                agent_type=resolved_agent_type,
                execution_id=f"{agent_name}-{uuid.uuid4().hex[:8]}",
                started=started_at if late_internal else datetime.now(UTC),
                status=(
                    ExecutionStatus.INDETERMINATE if late_internal else ExecutionStatus.RUNNING
                ),
                context=AgentContext(
                    session_id=session_id,
                    project_path=session.project_path,
                    working_directory=step_data.get("working_directory", session.project_path),
                ),
                performance=AgentPerformance(),
            )
            session.agents_executed.append(agent_execution)

        if late_internal:
            agent_execution.completed = started_at

        # Issue #82: bump the execution's own heartbeat too, whether it was
        # just created above or is an existing RUNNING execution receiving
        # another step. Same no-extra-write rationale as the session bump
        # above -- the post-call sweep persists agents_executed changes.
        agent_execution.last_seen_at = datetime.now(UTC)

        if is_agent_stop:
            # Issue #174: an INDETERMINATE late stop must not overwrite an
            # already-determinate (SUCCESS/ERROR) status from a folded stop.
            # Issue #265: a late internal stop stays INDETERMINATE so the one
            # late row keeps being reused and never reports a determinate outcome.
            if not late_internal and not (
                terminal_status == ExecutionStatus.INDETERMINATE
                and agent_execution.status in (ExecutionStatus.SUCCESS, ExecutionStatus.ERROR)
            ):
                agent_execution.status = terminal_status
            agent_execution.completed = completed_at
            if resolved_agent_type not in ("unknown", "internal") and (
                not agent_execution.agent_type
                or agent_execution.agent_type in ("unknown", "internal")
            ):
                agent_execution.agent_type = resolved_agent_type

        # Add step to agent execution. step_number is per-execution: one past
        # the highest persisted number (not len(agents_executed), which repeated
        # for every step of a long-lived execution).
        execution_step.step_number = (
            max((s.step_number for s in agent_execution.execution_steps), default=0) + 1
        )
        agent_execution.execution_steps.append(execution_step)
        debug_logger.info("Added execution_step to agent_execution")
        debug_logger.info(f"Agent execution steps count: {len(agent_execution.execution_steps)}")

        # Update performance metrics
        self._recompute_derived_metrics(session)
        debug_logger.info(
            "Updated performance metrics - agents executed: "
            f"{session.performance_metrics.agents_executed}"
        )

        # Save session data to disk only if filesystem is enabled
        if self.use_filesystem:
            try:
                session_dir = self.claude_sessions_path / session_id
                session_dir.mkdir(parents=True, exist_ok=True)
                debug_logger.info(f"Ensured session directory exists: {session_dir}")

                # Save session metadata
                metadata_file = session_dir / "session-metadata.json"
                with open(metadata_file, "w") as f:
                    json.dump(session.model_dump(), f, indent=2, default=str)
                debug_logger.info(f"Saved session metadata to: {metadata_file}")

                # Save individual agent execution log
                agent_dir = session_dir / "agents" / agent_name
                agent_dir.mkdir(parents=True, exist_ok=True)
                agent_log_file = agent_dir / "execution-log.json"
                with open(agent_log_file, "w") as f:
                    json.dump(agent_execution.model_dump(), f, indent=2, default=str)
                debug_logger.info(f"Saved agent execution log to: {agent_log_file}")

            except Exception as save_error:
                debug_logger.error(f"ERROR saving session/agent data: {save_error}")
                import traceback

                debug_logger.error(f"Save error traceback: {traceback.format_exc()}")
        else:
            debug_logger.info("Execution tracking updated in memory only (filesystem disabled)")

        result = ExecutionTrackingResult(
            step_id=step_id,
            session_id=session_id,
            agent_name=agent_name,
            status="success",
            patterns_detected=patterns,
            optimizations=optimizations,
        )
        debug_logger.info(f"Returning ExecutionTrackingResult: {result}")
        return result

    def _detect_patterns(self, agent_name: str, step_data: dict[str, Any]) -> list[Pattern]:
        """Detect execution patterns for optimization."""
        patterns = []

        # Simple pattern detection (can be enhanced with ML)
        if "error" in step_data.get("description", "").lower():
            patterns.append(
                Pattern(
                    pattern_id=f"error-pattern-{uuid.uuid4().hex[:8]}",
                    pattern_type=PatternType.ERROR,
                    description="Error pattern detected in execution",
                    frequency=1,
                    confidence=0.8,
                    impact="negative",
                )
            )

        if step_data.get("duration_ms", 0) > 30000:  # >30 seconds
            patterns.append(
                Pattern(
                    pattern_id=(f"performance-pattern-{uuid.uuid4().hex[:8]}"),
                    pattern_type=PatternType.PERFORMANCE,
                    description="Long execution time detected",
                    frequency=1,
                    confidence=0.9,
                    impact="negative",
                )
            )

        return patterns

    def _suggest_optimizations(
        self, agent_name: str, step_data: dict[str, Any]
    ) -> list[Optimization]:
        """Suggest optimizations based on execution data."""
        optimizations = []

        # Simple optimization suggestions
        if step_data.get("tools_used") and len(step_data["tools_used"]) > 5:
            optimizations.append(
                Optimization(
                    optimization_id=f"tool-opt-{uuid.uuid4().hex[:8]}",
                    description=("Consider batching tool calls to reduce overhead"),
                    potential_impact="Reduce execution time by 20-30%",
                    effort_level="low",
                    confidence=0.7,
                )
            )

        return optimizations

    # ===== AGENT COORDINATION =====

    def session_coordinate_agents(
        self,
        session_id: str | None,
        agents: list[dict[str, Any]],
        execution_mode: ExecutionMode = ExecutionMode.SEQUENTIAL,
        dependency_graph: dict[str, Any] | None = None,
        optimization_level: OptimizationLevel = OptimizationLevel.BALANCED,
    ) -> CoordinationResult:
        """
        Multi-agent coordination with dependency management and parallel
        execution.

        Consolidates: claudecode_log_agent_start,
            claudecode_log_agent_complete,
            claudecode_log_agent_error,
            claudecode_create_agent_context,
            claudecode_workflow_dispatch_parallel
        """
        try:
            return self._coordinate_agents_sync(
                session_id, agents, execution_mode, dependency_graph, optimization_level
            )
        except Exception as e:
            return CoordinationResult(
                coordination_id="error",
                session_id=session_id or "unknown",
                execution_plan={"error": str(e)},
                timing_estimate=0,
            )

    def _coordinate_agents_sync(
        self,
        session_id: str | None,
        agents: list[dict[str, Any]],
        execution_mode: ExecutionMode,
        dependency_graph: dict[str, Any] | None,
        optimization_level: OptimizationLevel,
    ) -> CoordinationResult:
        """Synchronous agent coordination."""

        coordination_id = f"coord-{uuid.uuid4().hex[:8]}"

        # Create execution plan
        execution_plan = {
            "mode": execution_mode.value,
            "agents": [agent.get("name", "unknown") for agent in agents],
            "optimization_level": optimization_level.value,
            "created_at": datetime.now(UTC).isoformat(),
        }

        # Dependency resolution
        dependency_resolution = []
        if dependency_graph:
            dependency_resolution = self._resolve_dependencies(agents, dependency_graph)

        # Parallel execution grouping
        parallel_groups = []
        if execution_mode == ExecutionMode.PARALLEL:
            parallel_groups = [agent.get("name", "unknown") for agent in agents]
        elif execution_mode == ExecutionMode.SEQUENTIAL:
            parallel_groups = [[agent.get("name", "unknown")] for agent in agents]

        # Estimate timing
        timing_estimate = len(agents) * 5000  # 5 seconds per agent estimate
        if execution_mode == ExecutionMode.PARALLEL:
            timing_estimate = max(5000, timing_estimate // len(agents))

        return CoordinationResult(
            coordination_id=coordination_id,
            session_id=session_id or "unknown",
            execution_plan=execution_plan,
            timing_estimate=timing_estimate,
            dependency_resolution=dependency_resolution,
            parallel_execution_groups=([parallel_groups] if parallel_groups else []),
        )

    def _resolve_dependencies(
        self, agents: list[dict[str, Any]], dependency_graph: dict[str, Any]
    ) -> list[str]:
        """Resolve agent dependencies for optimal execution order."""
        # Simple dependency resolution (can be enhanced)
        resolved = []
        agent_names = [agent.get("name", "unknown") for agent in agents]

        for agent_name in agent_names:
            dependencies = dependency_graph.get(agent_name, [])
            if all(dep in resolved for dep in dependencies):
                resolved.append(agent_name)

        return resolved

    # ===== DECISION LOGGING =====

    async def _near_duplicate_warnings(
        self,
        kind: str,
        project_name: str | None,
        text: str,
        supersedes: str | None,
        category: str = "",
    ) -> list[dict[str, Any]]:
        """Issue #89: non-blocking near-duplicate warnings. Never raises."""
        if not self.database or not project_name or project_name == UNBOUND:
            return []
        try:
            if kind == "decision":
                candidates = await self.database.recent_decision_texts(
                    project_name, NEAR_DUPLICATE_CANDIDATES
                )
            else:
                candidates = await self.database.recent_learning_texts(
                    project_name, category, NEAR_DUPLICATE_CANDIDATES
                )
            candidates = [c for c in candidates if c[0] != supersedes]
            return find_near_duplicates(text, candidates)
        except Exception as e:
            debug_logger.warning(f"Near-duplicate check failed ({kind}): {e}")
            return []

    async def session_log_decision(
        self,
        decision: str,
        session_id: str | None = None,
        context: dict[str, Any] | str | None = None,
        impact_analysis: bool = True,
        link_artifacts: list[str] | None = None,
        project_name: str | None = None,
        session_name: str | None = None,
        project_path: str | None = None,
        supersedes: str | None = None,
        allow_unbound: bool = False,
        summary: str | None = None,
    ) -> DecisionResult:
        """
        Intelligent decision logging with context and impact analysis.

        Consolidates: claudecode_log_decision, claudecode_log_workflow_step
        Enhanced: Adds decision impact analysis and relationship mapping

        Pass at least one of session_id, session_name, project_name, or
        project_path.
        Use allow_unbound=True to opt into the legacy unbound fallback (deprecated).
        """
        _reject_tool_result_envelope("session_log_decision", "decision", decision)
        summary = normalize_summary(summary)  # #86: raises before any write
        try:
            # Coerce context to dict if caller passed a string
            if isinstance(context, str):
                context = {"description": context}

            decision_id = f"decision-{uuid.uuid4().hex[:8]}"

            # No explicit session identifier: try to derive a project_name from
            # a caller-supplied project_path before falling back to anything
            # ambient. This mirrors session_log_learning (issue #53 restored the
            # symmetry that PR #52 established there but did not extend here);
            # see that method for the full rationale. The same two guards apply:
            # a relative project_path is rejected because derive_project_name()
            # resolves it against the SERVER's cwd -- under the systemd
            # deployment that is this checkout, so deriving from a relative path
            # would misattribute every caller's row to "session-intelligence",
            # the exact bug #48/#49 fixed -- and a derived UNBOUND result is
            # discarded rather than used, to avoid recreating the invisible-rows
            # bug #48 fixed.
            #
            # This runs BEFORE the scope check below, so a caller who supplies
            # only project_path still resolves instead of being rejected. The
            # in-process-session guard this used to precede was removed in
            # issue #72; see the comment on that check.
            if (
                not (session_id or session_name or project_name)
                and not allow_unbound
                and project_path
                and project_path != UNKNOWN_PROJECT_PATH
                and Path(project_path).is_absolute()
            ):
                derived_name = derive_project_name(project_path)
                if derived_name != UNBOUND:
                    project_name = derived_name

            # An in-process current session used to be substituted here when the
            # caller supplied no identifier. That guard assumed one engine per
            # project; the HTTP transport builds a SINGLE engine shared by every
            # project (http_server.py lifespan()), so
            # _current_session_set_in_process turns True as soon as ANY project
            # creates a session in this process. An unbound decision then bound
            # silently to whichever project most recently created one — issue
            # #72, where session-intelligence decisions landed under
            # package-incubator. Demand a scope instead, exactly as
            # session_log_learning already does.
            if not (session_id or session_name or project_name) and not allow_unbound:
                raise SessionContextRequiredError(
                    "session_log_decision requires at least one of: "
                    "session_id, session_name, project_name. "
                    "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
                )
            effective_session_id = session_id

            # Resolve session via the flexible resolver
            resolved = await self._resolve_session_context(
                session_id=effective_session_id,
                session_name=session_name,
                project_name=project_name,
                allow_unbound=allow_unbound,
                project_path=project_path,
                require_unique_for="session_log_decision",
            )
            resolved_id = resolved.session_id
            # Persist newly-created session to DB if needed
            if resolved_id and resolved_id not in (session_id or ""):
                cached = self.session_cache.get(resolved_id)
                if cached and self.database:
                    try:
                        # Issue #82: bump before persisting, not after, so
                        # this save carries the fresh heartbeat instead of
                        # whatever last_seen_at the object already had.
                        self.mark_dirty(resolved_id)  # #190: heartbeat mutates the cache
                        cached.last_seen_at = datetime.now(UTC)
                        await self.database.save_session(cached.model_dump(mode="python"))
                    except Exception:
                        pass  # Best-effort
            session_id = resolved_id

            # Update in-memory cache if session exists there
            if session_id and session_id in self.session_cache:
                session = self.session_cache[session_id]
                self.mark_dirty(session_id)

                from models.session_models import DecisionContext

                decision_context = DecisionContext(
                    session_id=session_id, project_state=context or {}
                )

                decision_obj = Decision(
                    decision_id=decision_id,
                    timestamp=datetime.now(UTC),
                    description=decision,
                    context=decision_context,
                    impact_level=ImpactLevel.MEDIUM,
                    artifacts=link_artifacts or [],
                    supersedes=supersedes,
                    summary=summary,
                )

                session.decisions.append(decision_obj)

            # Always persist to database (not gated by session_cache)
            warnings: list[dict[str, Any]] = list(resolved.warnings)
            if self.database and session_id:
                warnings += await self._near_duplicate_warnings(
                    "decision", resolved.project_name, decision, supersedes
                )
                decision_data = {
                    "id": decision_id,
                    "session_id": session_id,
                    "timestamp": datetime.now(UTC),
                    "description": decision,
                    # #217: pass the dict; each backend encodes exactly once
                    # (PG json.dumps a pre-encoded str into a JSONB string).
                    "context": context or {},
                    "impact_level": "medium",
                    # #226: raw list too; the backend encodes exactly once.
                    "artifacts": list(link_artifacts or []),
                    # Issue #87: supersedes is intentionally NOT validated
                    # against existing IDs. A rejection here would surface as
                    # {"status": "error"} wrapped in an HTTP 200 (in-band
                    # error), so a false rejection is silent data loss -- see
                    # issue #96. A dangling pointer is accepted and simply
                    # never retires anything.
                    "supersedes": supersedes,
                    "summary": summary,
                }
                await self.database.save_decision(decision_data)

            # Impact analysis
            impact_analysis_result = {}
            if impact_analysis:
                impact_analysis_result = {
                    "estimated_impact": "medium",
                    "affected_components": [],
                    "risk_assessment": "low",
                }

            return DecisionResult(
                decision_id=decision_id,
                session_id=session_id or "unknown",
                impact_analysis=impact_analysis_result,
                linked_decisions=[],
                predicted_outcomes=["Continue with planned execution"],
                supersedes=supersedes,
                project_name=resolved.project_name,
                project_path=resolved.project_path,
                warnings=warnings,
            )
        except SessionContextRequiredError:
            raise
        except Exception as e:
            return DecisionResult(
                decision_id="error",
                session_id=session_id or "unknown",
                impact_analysis={"error": str(e)},
            )

    async def session_track_file_operation(
        self,
        operation: str,
        file_path: str,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        lines_added: int = 0,
        lines_removed: int = 0,
        summary: str | None = None,
        tool_name: str | None = None,
        allow_unbound: bool = False,
    ) -> dict[str, Any]:
        """Track a file operation for the session notebook.

        Pass at least one of session_id, session_name, project_name, or
        project_path.
        Use allow_unbound=True to opt into the legacy unbound fallback
        (deprecated).
        """
        # No explicit session identifier: try to derive a project_name from a
        # caller-supplied project_path before falling back to anything ambient.
        # Same two guards as session_log_decision and session_log_learning: a
        # relative project_path is rejected because derive_project_name()
        # resolves it against the SERVER's cwd -- under the systemd deployment
        # that is this checkout, so a relative path would misattribute every
        # caller's row to "session-intelligence" (bug #48/#49) -- and a derived
        # UNBOUND result is discarded rather than used.
        if (
            not (session_id or session_name or project_name)
            and not allow_unbound
            and project_path
            and project_path != UNKNOWN_PROJECT_PATH
            and Path(project_path).is_absolute()
        ):
            derived_name = derive_project_name(project_path)
            if derived_name != UNBOUND:
                project_name = derived_name

        # This used to be `session_id = list(self.session_cache.keys())[-1]`:
        # whatever sat last in dict insertion order won, with no project check
        # at all. That is weaker even than the guard #72 removed, which at
        # least required that SOME session had been created in-process. The
        # HTTP transport builds a SINGLE engine shared by every project
        # (http_server.py lifespan()), so session_cache is cross-project state
        # and its last key belongs to whichever project most recently created a
        # session -- not the caller. Demand a scope instead, exactly as
        # session_log_decision and session_log_learning now do. Issue #74.
        if not (session_id or session_name or project_name) and not allow_unbound:
            raise SessionContextRequiredError(
                "session_track_file_operation requires at least one of: "
                "session_id, session_name, project_name. "
                "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
            )

        # Resolve session via the flexible resolver, so all three tools share
        # one resolution path instead of reaching into session_cache directly.
        resolved = await self._resolve_session_context(
            session_id=session_id,
            session_name=session_name,
            project_name=project_name,
            allow_unbound=allow_unbound,
            project_path=project_path,
            require_unique_for="session_track_file_operation",
        )
        resolved_id = resolved.session_id
        # Persist newly-created session to DB if needed
        if resolved_id and resolved_id != session_id:
            cached = self.session_cache.get(resolved_id)
            if cached and self.database:
                try:
                    # Issue #82: bump before persisting (see session_log_decision).
                    self.mark_dirty(resolved_id)  # #190: heartbeat mutates the cached session
                    cached.last_seen_at = datetime.now(UTC)
                    await self.database.save_session(cached.model_dump(mode="python"))
                except Exception:
                    pass  # Best-effort
        session_id = resolved_id

        if not session_id:
            return {"status": "error", "message": "No active session"}

        file_op_data = {
            "session_id": session_id,
            "timestamp": datetime.now(UTC),
            "operation": operation,
            "file_path": file_path,
            "lines_added": lines_added,
            "lines_removed": lines_removed,
            "summary": summary,
            "tool_name": tool_name,
        }

        if self.database:
            await self.database.save_file_operation(file_op_data)

        return {
            "status": "success",
            "session_id": session_id,
            "operation": operation,
            "file_path": file_path,
        }

    # ===== HEALTH MONITORING =====

    async def session_monitor_health(
        self,
        session_id: str | None = None,
        health_checks: list[str] | None = None,
        auto_recover: bool = True,
        alert_thresholds: dict[str, float] | None = None,
        include_diagnostics: bool = True,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
    ) -> SessionHealthResult:
        """
        Real-time session health monitoring with auto-recovery capabilities.

        Consolidates: claudecode_check_session_health,
            claudecode_validate_session_files,
            claudecode_session_continuity_check,
            claudecode_meta_session_health

        When session_id is None/omitted, at least one of session_name or
        project_name (or an absolute project_path) is required, unless
        allow_unbound=True opts into the legacy ambient-session fallback.
        """
        if health_checks is None:
            health_checks = ["continuity", "files", "state", "agents"]

        try:
            return await self._monitor_health_sync(
                session_id,
                health_checks,
                auto_recover,
                alert_thresholds,
                include_diagnostics,
                session_name,
                project_name,
                project_path,
                allow_unbound,
            )
        except SessionContextRequiredError:
            raise
        except Exception as e:
            return SessionHealthResult(
                session_id=session_id or "unknown",
                health_score=0.0,
                issues=[f"Health monitoring error: {str(e)}"],
            )

    async def _resolve_scoped_session_id(
        self,
        tool_name: str,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
    ) -> str | None:
        """Resolve a read-only tool's session from name/project scope (#77).

        Derives project_name from an absolute project_path, raises
        SessionContextRequiredError (naming tool_name) when no scope is given,
        and returns None when nothing resolves. Never creates a session.
        """
        if (
            not (session_name or project_name)
            and not allow_unbound
            and project_path
            and project_path != UNKNOWN_PROJECT_PATH
            and Path(project_path).is_absolute()
        ):
            derived_name = derive_project_name(project_path)
            if derived_name != UNBOUND:
                project_name = derived_name

        if not (session_name or project_name) and not allow_unbound:
            raise SessionContextRequiredError(
                f"{tool_name} requires at least one of: "
                "session_id, session_name, project_name. "
                "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
            )

        try:
            resolved = await self._resolve_session_context(
                session_id=None,
                session_name=session_name,
                project_name=project_name,
                allow_unbound=allow_unbound,
                create_if_missing=False,
                project_path=project_path,
            )
        except ValueError:
            return None
        return resolved.session_id

    async def _monitor_health_sync(
        self,
        session_id: str | None,
        health_checks: list[str],
        auto_recover: bool,
        alert_thresholds: dict[str, float] | None,
        include_diagnostics: bool,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
    ) -> SessionHealthResult:
        """Health monitoring (retains the `_sync` name for continuity with
        existing call sites/tests; issue #77 made it async so it can resolve
        scope through `_resolve_session_context()`)."""

        # Get current session, scoped -- replaces the ambient
        # `list(self.session_cache.keys())[-1]` pick (issue #77).
        if not session_id:
            session_id = await self._resolve_scoped_session_id(
                "session_monitor_health",
                session_name=session_name,
                project_name=project_name,
                project_path=project_path,
                allow_unbound=allow_unbound,
            )

        # #148: hydrate DB-only sessions (e.g. after a restart) the way
        # validate/finalize do (#145), instead of gating on cache membership.
        session = await self._hydrate_session(session_id) if session_id else None
        if not session_id or session is None:
            return SessionHealthResult(
                session_id=session_id or "unknown",
                health_score=0.0,
                issues=["No active session found"],
            )
        issues = []
        warnings: list[str] = []
        split_peers: list[str] = []
        recovery_actions = []
        health_score = 100.0

        # #195: filesystem checks only apply when filesystem persistence is on
        # (DB-backed servers never write these files).
        # Continuity check
        if self.use_filesystem and "continuity" in health_checks:
            session_dir = self.claude_sessions_path / session_id
            if not session_dir.exists():
                issues.append("Session directory missing")
                recovery_actions.append("Recreate session directory")
                health_score -= 25.0

        # Files check
        if self.use_filesystem and "files" in health_checks:
            session_dir = self.claude_sessions_path / session_id
            required_files = ["session-metadata.json"]
            for file_name in required_files:
                if not (session_dir / file_name).exists():
                    issues.append(f"Required file missing: {file_name}")
                    recovery_actions.append(f"Recreate {file_name}")
                    health_score -= 10.0

        # State check
        if "state" in health_checks:
            if session.status == SessionStatus.FAILED:
                issues.append("Session in failed state")
                recovery_actions.append("Reset session state")
                health_score -= 30.0

        # Agents check
        if "agents" in health_checks:
            failed_agents = [
                agent for agent in session.agents_executed if agent.status == ExecutionStatus.ERROR
            ]
            if failed_agents:
                issues.append(f"Failed agents: {len(failed_agents)}")
                recovery_actions.append("Restart failed agents")
                health_score -= len(failed_agents) * 5.0

            # #146: an orphaned session (no executions) while an active peer of
            # the same project recorded executions after it started.
            split_peers = await self._find_split_binding_peers(session_id, session)
            if split_peers:
                shown = ", ".join(split_peers[:3])
                warnings.append(
                    "Possible split binding: this session has no recorded executions, "
                    f"but active session(s) {shown} for project '{session.project_name}' "
                    "recorded executions after it started. Activity may be bound to a "
                    "different session id."
                )
                recovery_actions.append(
                    "Create the session with the native Claude Code session UUID as "
                    "session_id (session_manage_lifecycle create) so hooks and the "
                    "caller bind to one session"
                )
                health_score -= 10.0

        # No auto-recovery is implemented, so the result must not claim an
        # attempt (#195). `auto_recover` is kept for signature compatibility.
        auto_recovery_attempted = False

        # Diagnostics
        diagnostics: dict[str, Any] = {}
        if include_diagnostics:
            diagnostics = {
                "session_age_minutes": ((datetime.now(UTC) - session.started).total_seconds() / 60),
                "agents_count": len(session.agents_executed),
                "decisions_count": len(session.decisions),
                # None means no terminal (success/failed) execution has
                # been recorded yet -- surface that explicitly rather than
                # coercing to 0.0, which would assert "0% efficient".
                "performance_score": session.performance_metrics.efficiency_score,
            }
            if split_peers:
                diagnostics["split_binding_peers"] = split_peers

        return SessionHealthResult(
            session_id=session_id,
            health_score=max(0.0, health_score),
            issues=issues,
            warnings=warnings,
            recovery_actions=recovery_actions,
            diagnostics=diagnostics,
            auto_recovery_attempted=auto_recovery_attempted,
        )

    async def _iter_active_sessions(
        self, page_size: int = 100, max_pages: int = 10
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield active session rows page by page (bounded by `max_pages`)."""
        if self.database is None:
            return
        for page in range(max_pages):
            rows = await self.database.query_sessions(
                status="active", limit=page_size, offset=page * page_size
            )
            for row in rows:
                yield row
            if len(rows) < page_size:
                return

    async def _find_split_binding_peers(self, session_id: str, session: Session) -> list[str]:
        """Return ids of active same-project peers with executions newer than
        `session.started` when `session` itself has none (#146). Never raises."""
        project = session.project_name
        if self.database is None or not project or project == UNBOUND:
            return []
        try:
            own = await self.database.query_agent_executions(session_id=session_id, limit=1)
            if own or session.agents_executed:
                return []
            started = session.started
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            matched: list[str] = []
            async for peer in self._iter_active_sessions():
                peer_id = peer.get("id")
                if not peer_id or peer_id == session_id or peer.get("project_name") != project:
                    continue
                rows = await self.database.query_agent_executions(session_id=peer_id, limit=1)
                newest = safe_parse_datetime(rows[0].get("started_at")) if rows else None
                if newest is None:
                    continue
                if newest.tzinfo is None:
                    newest = newest.replace(tzinfo=UTC)
                if newest > started:
                    matched.append(peer_id)
            return matched
        except Exception as e:
            debug_logger.warning(f"Split-binding check skipped for {session_id}: {e}")
            return []

    # ===== PLACEHOLDER IMPLEMENTATIONS FOR OTHER FUNCTIONS =====

    # NOTE: Unregistered from the tool registry (src/lean_mcp_interface.py)
    # per #64 — this was a dead, fake-success placeholder that built a
    # WorkflowResult around a StateMachine(current_state="placeholder"),
    # reporting success for a workflow that never ran. It now raises
    # NotImplementedError instead so dead code stays visibly dead. Do not
    # re-register this tool without a real implementation.
    def session_orchestrate_workflow(self, **kwargs) -> WorkflowResult:
        """Workflow orchestration - placeholder implementation."""
        raise NotImplementedError(
            "session_orchestrate_workflow is an unregistered placeholder (see #64) "
            "and has no real implementation."
        )

    def session_analyze_patterns(self, **kwargs) -> PatternAnalysisResult:
        """Pattern analysis - placeholder implementation."""
        return PatternAnalysisResult(
            analysis_id="placeholder",
            scope=AnalysisScope.CURRENT,
            patterns=[],
            trends=[],
            recommendations=[],
        )

    async def session_analyze_commands(
        self,
        session_id: str | None = None,
        command_types: list[str] | None = None,
        detect_inefficiencies: bool = True,
        suggest_alternatives: bool = True,
        include_timing: bool = True,
        **_kwargs: Any,
    ) -> CommandAnalysisResult:
        """Analyze recorded commands for patterns, inefficiencies and metrics (#256).

        session_id defaults to the current session. A missing or unknown
        session yields an empty result rather than an error.
        """
        resolved_id = session_id or self._current_session_id
        session = await self._hydrate_session(resolved_id) if resolved_id else None
        empty = CommandAnalysisResult(
            session_id=resolved_id or "unknown",
            analysis_period="current",
            patterns=[],
            inefficiencies=[],
            suggestions=[],
            metrics={},
        )
        if session is None:
            return empty

        commands, step_count = self._flatten_commands(session)
        if command_types:
            wanted = {t.lower() for t in command_types}
            commands = [c for c in commands if self._command_base(c.command) in wanted]
        if not commands:
            return empty

        timing = include_timing and any(c.duration_ms > 0 for c in commands)
        return CommandAnalysisResult(
            session_id=resolved_id or "unknown",
            analysis_period=(
                f"{commands[0].started.isoformat()} to {commands[-1].started.isoformat()}"
            ),
            patterns=self._command_patterns(commands),
            inefficiencies=(
                self._command_inefficiencies(commands, timing) if detect_inefficiencies else []
            ),
            suggestions=(self._command_suggestions(commands) if suggest_alternatives else []),
            metrics=self._command_metrics(commands, step_count, timing),
        )

    @staticmethod
    def _flatten_commands(session: Session) -> tuple[list[CommandExecution], int]:
        """Return all session commands ordered by start time, plus the step count."""
        commands: list[CommandExecution] = []
        steps = 0
        for execution in session.agents_executed:
            for step in execution.execution_steps:
                steps += 1
                commands.extend(step.commands_executed)
        commands.sort(key=lambda c: c.started.timestamp())
        return commands, steps

    @staticmethod
    def _command_base(command: str) -> str:
        tokens = command.split()
        base = tokens[0].lower() if tokens else ""
        # Git MCP tool calls (git_status, git_log, ...) belong to the git category.
        return "git" if base.startswith("git_") else base

    @staticmethod
    def _command_patterns(commands: list[CommandExecution]) -> list[str]:
        """Top 10 command bases and 'base sub' prefixes seen at least twice."""
        counts: Counter[str] = Counter()
        for cmd in commands:
            tokens = cmd.command.split()
            if not tokens:
                continue
            counts[tokens[0]] += 1
            if len(tokens) > 1:
                counts[f"{tokens[0]} {tokens[1]}"] += 1
        return [f"{name} x{n}" for name, n in counts.most_common(10) if n >= 2]

    @staticmethod
    def _repeated_commands(commands: list[CommandExecution]) -> dict[str, int]:
        """Commands run >= 3 times in total or >= 2 times back to back."""
        totals = Counter(c.command for c in commands)
        repeated = {cmd: n for cmd, n in totals.items() if n >= 3}
        for cmd, run in groupby(c.command for c in commands):
            if sum(1 for _ in run) >= 2:
                repeated[cmd] = totals[cmd]
        return repeated

    @staticmethod
    def _command_failed(cmd: CommandExecution) -> bool:
        return (not cmd.success) or cmd.exit_code != 0

    def _command_inefficiencies(self, commands: list[CommandExecution], timing: bool) -> list[str]:
        findings: list[str] = []
        totals = Counter(c.command for c in commands)
        for cmd, n in totals.items():
            if n >= 3:
                findings.append(f"'{cmd}' run {n} times in total")
        for cmd, run in groupby(c.command for c in commands):
            n = sum(1 for _ in run)
            if n >= 2:
                findings.append(f"'{cmd}' run {n} times consecutively")
        for failed, fail_run in groupby(self._command_failed(c) for c in commands):
            n = sum(1 for _ in fail_run)
            if failed and n >= 2:
                findings.append(f"{n} consecutive failing commands")
        if timing:
            findings.extend(
                f"'{c.command}' took {c.duration_ms} ms (>60000 ms)"
                for c in commands
                if c.duration_ms > 60000
            )
        return findings

    def _command_suggestions(self, commands: list[CommandExecution]) -> list[CommandAlternative]:
        suggestions: list[CommandAlternative] = []
        for cmd, n in self._repeated_commands(commands).items():
            text = cmd.strip()
            if text == "git status":
                alt = "use the /git-status-summary skill or mcp__git__ git_status once"
            elif text.startswith(("pytest", "pixi run test")):
                alt = "run the targeted test subset or use -x/--lf"
            else:
                alt = f"batch or cache the result of '{cmd}' instead of re-running it"
            suggestions.append(
                CommandAlternative(
                    alternative_command=alt,
                    expected_improvement=f"avoid {n - 1} redundant runs of '{cmd}'",
                    risk_level="low",
                )
            )
        return suggestions

    def _command_metrics(
        self, commands: list[CommandExecution], step_count: int, timing: bool
    ) -> dict[str, float]:
        total = len(commands)
        unique = len({c.command for c in commands})
        metrics: dict[str, float] = {
            "total_commands": float(total),
            "unique_commands": float(unique),
            "repeat_ratio": (1 - unique / total) if total else 0.0,
            "commands_per_step": (total / step_count) if step_count else 0.0,
        }
        failures = sum(1 for c in commands if self._command_failed(c))
        if failures:
            metrics["failure_rate"] = failures / total
        if timing:
            durations = [c.duration_ms for c in commands if c.duration_ms > 0]
            metrics["avg_duration_ms"] = sum(durations) / len(durations)
        return metrics

    def session_track_missing_functions(self, **kwargs) -> MissingFunctionResult:
        """Missing function tracking - placeholder implementation."""
        return MissingFunctionResult(
            session_id=kwargs.get("session_id", "unknown"),
            functions=[],
            priorities={},
            suggestions=[],
            impact={},
        )

    async def session_get_dashboard(
        self,
        dashboard_type: str = "overview",
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        project_path: str | None = None,
        allow_unbound: bool = False,
    ) -> DashboardResult:
        """JSON dashboard for one session (issue #147).

        Views (all derived from the hydrated Session, scoped like
        session_monitor_health):
          overview     counts, status, and efficiency from agents/decisions
          performance  session.performance_metrics plus derived outcome counts
          agents       per-agent executions and a status breakdown
          decisions    decision count and the most recent decisions
          health       health_score/issues/recovery_actions from monitor_health

        Raises SessionContextRequiredError when no scope is given, and
        ValueError when the session is not found or dashboard_type is invalid.
        """
        try:
            view = DashboardType(dashboard_type)
        except ValueError:
            valid = ", ".join(t.value for t in DashboardType)
            raise ValueError(
                f"Invalid dashboard_type {dashboard_type!r}; valid values: {valid}"
            ) from None

        if not session_id:
            session_id = await self._resolve_scoped_session_id(
                "session_get_dashboard",
                session_name=session_name,
                project_name=project_name,
                project_path=project_path,
                allow_unbound=allow_unbound,
            )

        session = await self._hydrate_session(session_id) if session_id else None
        if session_id is None or session is None:
            raise ValueError(f"Session {session_id or '(unresolved)'} not found")

        if view == DashboardType.HEALTH:
            metrics = await self._dashboard_health_metrics(session_id)
        else:
            metrics = {
                DashboardType.OVERVIEW: self._dashboard_overview_metrics,
                DashboardType.PERFORMANCE: self._dashboard_performance_metrics,
                DashboardType.AGENTS: self._dashboard_agents_metrics,
                DashboardType.DECISIONS: self._dashboard_decisions_metrics,
            }[view](session)

        # Issue #284: the /clear-/compact-/resume chain, both directions.
        metrics["previous_session_id"] = session.metadata.parent_session
        metrics["successor_session_ids"] = await self._successor_session_ids(session_id)

        insights: list[str] = []
        failed = self._derive_execution_counts(session)["failed_executions"]
        if failed and view != DashboardType.HEALTH:
            insights.append(f"{failed} agent execution(s) ended in ERROR")

        return DashboardResult(
            dashboard_type=view,
            session_id=session_id,
            metrics=metrics,
            insights=insights,
            real_time_data=False,
        )

    async def _successor_session_ids(self, session_id: str) -> list[str]:
        """Up to 20 sessions linked to ``session_id`` as predecessor, newest first."""
        if not self.database:
            return []
        try:
            return await self.database.list_successor_session_ids(session_id, 20)
        except Exception as e:
            debug_logger.warning(f"Successor lookup skipped for {session_id!r}: {e!r}")
            return []

    def _dashboard_overview_metrics(self, session: Session) -> dict[str, Any]:
        counts = self._derive_execution_counts(session)
        return {
            "project_name": session.project_name,
            "session_status": session.status.value,
            "started": session.started.isoformat(),
            "completed": session.completed.isoformat() if session.completed else None,
            **counts,
            "decisions": len(session.decisions),
            "efficiency_score": session.performance_metrics.efficiency_score,
        }

    def _dashboard_performance_metrics(self, session: Session) -> dict[str, Any]:
        stored = session.performance_metrics
        return {
            **self._derive_execution_counts(session),
            "total_execution_time_ms": stored.total_execution_time_ms,
            "average_execution_time_ms": stored.average_execution_time_ms,
            "efficiency_score": stored.efficiency_score,
            "decisions": len(session.decisions),
        }

    def _dashboard_agents_metrics(self, session: Session) -> dict[str, Any]:
        breakdown: dict[str, int] = {}
        for agent in session.agents_executed:
            breakdown[agent.status.value] = breakdown.get(agent.status.value, 0) + 1
        return {
            "agents_executed": len(session.agents_executed),
            "status_breakdown": breakdown,
            "agents": [
                {
                    "agent_name": agent.agent_name,
                    "agent_type": agent.agent_type,
                    "execution_id": agent.execution_id,
                    "status": agent.status.value,
                    "started": agent.started.isoformat(),
                    "completed": agent.completed.isoformat() if agent.completed else None,
                    "error_count": len(agent.errors),
                }
                for agent in session.agents_executed
            ],
        }

    def _dashboard_decisions_metrics(self, session: Session) -> dict[str, Any]:
        recent = sorted(session.decisions, key=lambda d: d.timestamp, reverse=True)[:10]
        return {
            "decisions": len(session.decisions),
            "recent_decisions": [
                {
                    "decision_id": d.decision_id,
                    "timestamp": d.timestamp.isoformat(),
                    "description": d.description,
                    "summary": d.summary,
                    "impact_level": d.impact_level.value,
                    "supersedes": d.supersedes,
                }
                for d in recent
            ],
        }

    async def _dashboard_health_metrics(self, session_id: str) -> dict[str, Any]:
        health = await self._monitor_health_sync(
            session_id=session_id,
            health_checks=["continuity", "files", "state", "agents"],
            auto_recover=False,
            alert_thresholds=None,
            include_diagnostics=True,
        )
        return {
            "health_score": health.health_score,
            "issues": health.issues,
            "recovery_actions": health.recovery_actions,
        }

    # ===== SESSION HYDRATION =====

    def _decision_from_row(self, row: dict[str, Any], session_id: str) -> Decision:
        """Rebuild a Decision from a persisted row.

        Single conversion site for every path that reads decisions back out of
        the database. Both `artifacts` and `context` need the
        isinstance/json.loads guard because SQLite stores them as TEXT while
        PostgreSQL returns already-parsed JSONB -- without it, SQLite yields
        the individual CHARACTERS of a JSON string where a list was expected.
        """
        artifacts = _unwrap_decision_artifacts(row.get("artifacts"))
        context = _unwrap_decision_context(_json_or_default(row.get("context"), {}))

        return Decision(
            decision_id=row.get("id") or row.get("decision_id") or "",
            timestamp=(safe_parse_datetime(row.get("timestamp")) or datetime.now(UTC)),
            description=row.get("description", ""),
            rationale=row.get("rationale"),
            context=DecisionContext(
                session_id=session_id,
                project_state=context if isinstance(context, dict) else {},
            ),
            impact_level=ImpactLevel(row.get("impact_level", "medium")),
            artifacts=artifacts,
            supersedes=row.get("supersedes"),
            summary=row.get("summary"),
        )

    def _agent_execution_from_row(
        self, row: dict[str, Any], session_id: str, project_path: str
    ) -> AgentExecution:
        """Rebuild an AgentExecution from a persisted row.

        The row and the model do not share a vocabulary: the table stores
        id/started_at/completed_at where the model wants
        execution_id/started/completed, and it has no `context` column at all
        even though AgentContext is required -- so the context is synthesised
        from the owning session. Unlike sessions there is no
        _normalize_agent_execution in BaseDatabaseBackend, so the renames live
        here.

        Nested steps and errors are best-effort: an individual malformed entry
        is skipped rather than failing the whole execution, since a partially
        readable execution is still worth showing in a notebook.
        """
        steps_raw = _json_or_default(row.get("execution_steps"), [])
        perf_raw = _json_or_default(row.get("performance"), {})
        errors_raw = _json_or_default(row.get("errors"), [])

        steps: list[ExecutionStep] = []
        if isinstance(steps_raw, list):
            for step_raw in steps_raw:
                try:
                    steps.append(ExecutionStep(**step_raw))
                except Exception as e:
                    debug_logger.warning(f"Skipping unreadable execution step: {e}")

        errors: list[AgentError] = []
        if isinstance(errors_raw, list):
            for err_raw in errors_raw:
                try:
                    errors.append(AgentError(**err_raw))
                except Exception as e:
                    debug_logger.warning(f"Skipping unreadable agent error: {e}")

        try:
            status = ExecutionStatus(row.get("status") or "running")
        except ValueError:
            status = ExecutionStatus.RUNNING

        return AgentExecution(
            agent_name=row.get("agent_name") or "",
            agent_type=row.get("agent_type") or "",
            execution_id=row.get("id") or row.get("execution_id") or "",
            started=(safe_parse_datetime(row.get("started_at")) or datetime.now(UTC)),
            completed=safe_parse_datetime(row.get("completed_at")),
            last_seen_at=safe_parse_datetime(row.get("last_seen_at")),
            status=status,
            execution_steps=steps,
            context=AgentContext(
                session_id=session_id,
                project_path=project_path,
                working_directory=project_path,
            ),
            performance=(
                AgentPerformance(**perf_raw)
                if isinstance(perf_raw, dict) and perf_raw
                else AgentPerformance()
            ),
            errors=errors,
        )

    async def _load_agent_executions(
        self, session_id: str, project_path: str
    ) -> list[AgentExecution]:
        """Load every agent execution for a session, paging to exhaustion.

        Paging to exhaustion is load-bearing, not thoroughness for its own
        sake -- see AGENT_EXECUTION_PAGE_SIZE above for why a partial load
        would be worse than loading nothing.

        Raises if no database backend is configured, rather than returning
        an empty list: an empty list here would be indistinguishable from
        "this session genuinely has no agent executions," misreporting an
        unavailable backend as a real, empty result.
        """
        if not self.database:
            raise ValueError(f"_load_agent_executions({session_id!r}) requires a database backend")
        executions: list[AgentExecution] = []
        offset = 0
        for _ in range(AGENT_EXECUTION_MAX_PAGES):
            try:
                rows = await self.database.query_agent_executions(
                    session_id=session_id,
                    limit=AGENT_EXECUTION_PAGE_SIZE,
                    offset=offset,
                )
            except Exception as e:
                debug_logger.error(f"Error loading agent executions for {session_id}: {e}")
                break
            if not rows:
                break
            for row in rows:
                try:
                    executions.append(self._agent_execution_from_row(row, session_id, project_path))
                except Exception as e:
                    debug_logger.warning(f"Skipping unreadable agent execution row: {e}")
            if len(rows) < AGENT_EXECUTION_PAGE_SIZE:
                break
            offset += len(rows)
        return executions

    def _recompute_derived_metrics(self, session: Session) -> None:
        """Derive successful_executions, failed_executions, decisions_made,
        commands_executed, average_execution_time_ms, efficiency_score,
        abandoned_executions, and indeterminate_executions from
        session.agents_executed / session.decisions (issue #115).

        These six PerformanceMetrics fields have no reliable per-event
        write site of their own -- an audit found only agents_executed and
        total_execution_time_ms were ever assigned. Recomputing them from
        the lists every time a Session is built, hydrated, or read back is
        self-healing: it produces the same correct numbers whether the
        session was freshly tracked in this process or rebuilt by
        `_hydrate_session` from a database row after a restart, a case
        where an increment-style counter would still read stale or zero.
        DERIVE, DON'T INCREMENT: never add a running counter for any of
        these -- always recompute from the source lists so a rebuilt
        session matches a freshly-tracked one exactly.

        `AgentExecution.status` is typed as ExecutionStatus (a StrEnum), so
        `==` against ExecutionStatus.SUCCESS/.ERROR already matches an
        equal-valued plain string too, whichever form is present.

        NON-SUMMING BY DESIGN: successful_executions + failed_executions
        does NOT necessarily equal agents_executed / len(agents_executed).
        PENDING, RUNNING, and SKIPPED executions land in neither bucket, and
        ABANDONED is deliberately excluded from failed_executions too --
        ExecutionStatus.ABANDONED's own docstring note (issue #70) says
        "never reported agent_stop" is distinct from ERROR ("failed"), and
        get_agent_stats() (persistence layer) already treats them
        identically: its query excludes status='abandoned' outright rather
        than counting it as a failure. This is not a rare edge case in
        production: the startup sweep (http_server.py:199-208) flips every
        stale RUNNING execution to ABANDONED on each restart. A session
        reading "5 successful / 0 failed / 7 agents_executed" has 2
        executions in some state other than SUCCESS or ERROR -- abandoned,
        still running, pending, or skipped -- not 2 that quietly succeeded
        or were never counted; do not read the gap as "nothing failed".

        efficiency_score is the success rate over the SAME terminal-only
        denominator (successful + failed), not over agents_executed, for
        the identical reason: widening it to include PENDING/RUNNING/
        SKIPPED/ABANDONED would silently punish or reward a session for
        states that are not outcomes. It is None (not 0.0) when no
        terminal execution has been recorded yet, so an unmeasured session
        cannot be misread as "0% efficient".

        average_execution_time_ms is the mean WALL-CLOCK duration of
        agent executions, computed from AgentExecution.started/.completed,
        deliberately NOT from summing ExecutionStep.duration_ms.
        duration_ms is populated from hook step_data via
        `.get("duration_ms", 0)` and is 0 for most real steps in
        production, since most hooks never send it; summing it would
        reproduce the exact confident-zero bug issue #115 reports, just
        moved to a different field. It is None when no agent execution
        has completed yet, for the same "unmeasured, not zero" reason as
        efficiency_score. ABANDONED executions are excluded from this
        average (issue #173): the startup sweep (http_server.py:199-208)
        sets an ABANDONED execution's `completed` to the sweep time, not an
        observed end, so including it can inflate the mean by hours from a
        single stale execution. INDETERMINATE stays included -- its
        `completed` comes from a real agent_stop, so its duration is an
        actual measurement, unlike ABANDONED's.

        abandoned_executions and indeterminate_executions (issue #168) do
        NOT change efficiency_score's formula or denominator -- it is still
        successful / (successful + failed), exactly as above. They report
        how many terminal executions that denominator excludes, so a reader
        can tell "could not measure" (a non-zero excluded count alongside a
        None or unexpectedly high score) apart from "nothing ran" (an empty
        session, where both are 0).

        agents_executed is derived here too (issue #229), so hydrate
        corrects a stale stored count from the loaded execution list.
        """
        metrics = session.performance_metrics
        metrics.agents_executed = len(session.agents_executed)
        metrics.successful_executions = sum(
            1
            for agent_exec in session.agents_executed
            if agent_exec.status == ExecutionStatus.SUCCESS
        )
        metrics.failed_executions = sum(
            1
            for agent_exec in session.agents_executed
            if agent_exec.status == ExecutionStatus.ERROR
        )
        metrics.abandoned_executions = sum(
            1
            for agent_exec in session.agents_executed
            if agent_exec.status == ExecutionStatus.ABANDONED
        )
        metrics.indeterminate_executions = sum(
            1
            for agent_exec in session.agents_executed
            if agent_exec.status == ExecutionStatus.INDETERMINATE
        )
        metrics.decisions_made = len(session.decisions)
        metrics.commands_executed = self._count_commands(session)

        # Issue #208: INTERNAL_AGENT_NAMES executions are excluded too; their
        # `completed` is the finalize/sweep time, not a measurement.
        durations_ms = [
            (agent_exec.completed - agent_exec.started).total_seconds() * 1000
            for agent_exec in session.agents_executed
            if agent_exec.completed is not None
            and agent_exec.status != ExecutionStatus.ABANDONED
            and agent_exec.agent_name not in INTERNAL_AGENT_NAMES
        ]
        metrics.average_execution_time_ms = (
            sum(durations_ms) / len(durations_ms) if durations_ms else None
        )

        terminal = metrics.successful_executions + metrics.failed_executions
        metrics.efficiency_score = (
            metrics.successful_executions / terminal * 100.0 if terminal else None
        )

    async def _hydrate_session(self, session_id: str) -> Session | None:
        """Return a Session by ID, loading it from the database when uncached.

        `session_cache` holds only the sessions this PROCESS created or
        adopted, so it starts empty and every session predating the current
        run is absent from it. Gating a read path on cache membership
        therefore made that path work only for the session the caller happened
        to be sitting in, and only until the next restart -- issue #103. The
        rows were always persisted and `_resolve_session_context` already
        resolved to the right ID; only this load was missing.

        Returns None only when the session genuinely does not exist.
        """
        cached = self.session_cache.get(session_id)
        if cached is not None:
            return cached
        if not self.database:
            return None

        try:
            row = await self.database.get_session(session_id)
        except Exception as e:
            debug_logger.error(f"Error loading session {session_id}: {e}")
            return None
        if not row:
            return None

        # get_session() returns rows already put through
        # BaseDatabaseBackend._normalize_session_data(), so JSON columns arrive
        # as dicts on both backends and the key names are backend-independent.
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        health = row.get("health_status")
        metrics = row.get("performance_metrics")

        try:
            session = Session(
                id=row["id"],
                started=(safe_parse_datetime(row.get("started")) or datetime.now(UTC)),
                completed=safe_parse_datetime(row.get("completed")),
                last_seen_at=safe_parse_datetime(row.get("last_seen_at")),
                mode=row.get("mode") or "local",
                project_name=row.get("project_name") or UNBOUND,
                project_path=row.get("project_path") or "",
                session_name=row.get("session_name"),
                status=SessionStatus(row.get("status") or "active"),
                # session_type/environment/user are REQUIRED on
                # SessionMetadata, so a row with an empty metadata blob still
                # needs all three supplied here.
                metadata=SessionMetadata(
                    **{
                        "session_type": "development",
                        "environment": "local",
                        "user": "user",
                        **metadata,
                    }
                ),
                health_status=(
                    HealthStatus(**health)
                    if isinstance(health, dict) and health
                    else HealthStatus()
                ),
                performance_metrics=(
                    PerformanceMetrics(**metrics)
                    if isinstance(metrics, dict) and metrics
                    else PerformanceMetrics()
                ),
            )
        except Exception as e:
            debug_logger.error(f"Error reconstructing session {session_id}: {e}")
            return None

        try:
            for dec_row in await self.database.query_decisions_by_session(session_id):
                try:
                    session.decisions.append(self._decision_from_row(dec_row, session_id))
                except Exception as e:
                    debug_logger.warning(f"Skipping unreadable decision row: {e}")
        except Exception as e:
            debug_logger.error(f"Error loading decisions for {session_id}: {e}")

        # Without this the notebook's "Agents Executed" section is silently
        # omitted for a cold-loaded session, because _generate_agents_section
        # reads session.agents_executed rather than querying the database the
        # way _generate_files_section does.
        session.agents_executed = await self._load_agent_executions(
            session_id, session.project_path
        )

        # Issue #115: the stored performance_metrics blob (or its absence)
        # predates this hydration's agents_executed/decisions load, so
        # derive the three counters fresh from what was just loaded instead
        # of trusting whatever was persisted.
        self._recompute_derived_metrics(session)

        self.session_cache[session_id] = session
        return session

    # ===== SESSION NOTEBOOK =====

    async def session_create_notebook_async(
        self,
        session_id: str | None = None,
        title: str | None = None,
        include_decisions: bool = True,
        include_agents: bool = True,
        include_metrics: bool = True,
        tags: list[str] | None = None,
        save_to_file: bool = True,
        save_to_database: bool = True,
        session_name: str | None = None,
        project_name: str | None = None,
        allow_unbound: bool = False,
        project_path: str | None = None,
        body: str | None = None,
        include_derived_sections: bool | None = None,
        max_decisions: int | None = None,
        since_days: int | None = None,
        exclude_superseded: bool = True,
        insert_only: bool = False,
    ) -> NotebookResult:
        """Async version: Generate notebook with full database queries.

        Args:
            insert_only: Insert the row only if absent; status "exists" (and no
                write) when a row is already there (issue #276).
            project_path: Absolute path scoping resolution by project_name
                (and the project_name derived from it when none is given),
                same semantics as session_log_learning. Ignored when
                session_id is given.
            body: Caller-authored narrative, stored verbatim and never
                regenerated. When supplied, the compiled sections become
                opt-in (see include_derived_sections).
            include_derived_sections: Whether to render the compiled
                sections (agents, decisions, metrics, learnings, files).
                Defaults to True when no body is given (unchanged
                behaviour) and False when a body is given, so an authored
                narrative is the primary artifact rather than a preamble
                to a 68k-character rollup (issue #106).
            max_decisions: Caps the number of decisions included in the
                rollup. None keeps the existing default (100).
            since_days: Restricts decisions and learnings in the rollup to
                the last N days. None keeps the existing unbounded window.
            exclude_superseded: Drops decisions/learnings retired by a
                newer `supersedes` entry from the rollup. Defaults to True
                (unchanged behaviour).
        """
        try:
            nb_warnings: list[dict[str, Any]] = []
            usable_path = usable_project_path(project_path)
            # Resolve session via the flexible resolver
            if session_id is None:
                if not (session_name or project_name) and not allow_unbound and usable_path:
                    derived_name = derive_project_name(usable_path)
                    if derived_name != UNBOUND:
                        project_name = derived_name
                resolved = await self._resolve_session_context(
                    session_id=None,
                    session_name=session_name,
                    project_name=project_name,
                    allow_unbound=allow_unbound,
                    project_path=project_path,
                    require_unique_for="session_create_notebook",
                )
                session_id = resolved.session_id
                nb_warnings = list(resolved.warnings)
            if not session_id:
                return NotebookResult(
                    session_id="unknown",
                    status="error",
                    message="No session found",
                )

            # Load from the database when this process never cached the
            # session (issue #103); None here means it truly does not exist.
            session = await self._hydrate_session(session_id)
            if session is None:
                return NotebookResult(
                    session_id=session_id,
                    status="error",
                    message="No session found",
                )
            if usable_path or project_name:
                # Issue #241: honour the caller's path for an explicit/adopted
                # session too (heal a healable row, warn on a different path
                # or project_name).
                new_name, new_path, path_warnings = await self._reconcile_caller_path(
                    session_id,
                    usable_path,
                    session.project_name,
                    session.project_path,
                    session.metadata,
                    project_name,
                )
                nb_warnings += [w for w in path_warnings if w not in nb_warnings]
                if new_path and new_path != session.project_path:
                    session = session.model_copy(
                        update={
                            "project_path": new_path,
                            "project_name": new_name or session.project_name,
                        }
                    )

            # Merge decisions from database
            if self.database:
                db_decisions = await self.database.query_decisions_by_session(
                    session_id,
                    limit=max_decisions if max_decisions is not None else 100,
                    exclude_superseded=exclude_superseded,
                    since_days=since_days,
                )
                # _hydrate_session loads the full, unfiltered decision
                # history (issue #103), so a cached/hydrated session still
                # carries rows this exclude_superseded query has since
                # dropped. Prune those out here rather than only adding
                # missing ones, or the exclude_superseded flag has no
                # effect on an already-hydrated session (issue #106).
                keep_ids = {
                    (db_dec.get("id") or db_dec.get("decision_id")) for db_dec in db_decisions
                }
                # `session` may be the exact object cached in
                # self.session_cache (see _hydrate_session's cache-hit
                # path), so rebinding .decisions in place would
                # permanently strip superseded decisions from every other
                # caller sharing that cached session (issue #106 follow-up).
                # Shallow-copy first so the rebind below lands on a
                # per-call object instead.
                session = copy.copy(session)
                session.decisions = [d for d in session.decisions if d.decision_id in keep_ids]
                existing_ids = {d.decision_id for d in session.decisions}
                for db_dec in db_decisions:
                    dec_id = db_dec.get("id") or db_dec.get("decision_id")
                    if dec_id and dec_id not in existing_ids:
                        session.decisions.append(self._decision_from_row(db_dec, session_id))

            # Build sections
            end_time = session.completed or datetime.now(UTC)
            duration_minutes = (end_time - session.started).total_seconds() / 60
            if not title:
                title = (
                    f"Session: {session.project_name} - "
                    f"{session.started.strftime('%Y-%m-%d %H:%M')}"
                )

            # Computed ahead of section-building (issue #128): render_sections
            # now also gates whether derived sections are *generated*, not
            # just whether they are rendered into the markdown, so callers
            # below need it before doing any generation work.
            render_sections = (
                include_derived_sections if include_derived_sections is not None else body is None
            )

            sections: list[NotebookSection] = []
            if render_sections:
                sections.append(
                    NotebookSection(
                        heading="Overview",
                        content=self._generate_overview_section(session, duration_minutes),
                        level=2,
                    )
                )

            # File operations from database (async). Gated on render_sections
            # too (issue #128) so a suppressed rollup skips the DB query
            # entirely instead of just discarding its result.
            files_changed: list[str] = []
            if self.database and render_sections:
                files_content, files_changed = await self._generate_files_section_async(session_id)
                if files_content:
                    sections.append(
                        NotebookSection(
                            heading="Work Completed",
                            content=files_content,
                            level=2,
                        )
                    )

            # Agents. agents_used is still populated from the in-memory list
            # (issue #128: cheap, no DB call) even when render_sections is
            # False; only the rendered section is gated.
            agents_used: list[str] = []
            if include_agents and session.agents_executed:
                agents_content, agents_used = self._generate_agents_section(session)
                if render_sections:
                    sections.append(
                        NotebookSection(
                            heading="Agents Executed",
                            content=agents_content,
                            level=2,
                        )
                    )

            # Decisions. Same pattern as Agents above (issue #128).
            decisions_made: list[str] = []
            if include_decisions and session.decisions:
                decisions_content, decisions_made = self._generate_decisions_section(session)
                if render_sections:
                    sections.append(
                        NotebookSection(
                            heading="Decisions Made",
                            content=decisions_content,
                            level=2,
                        )
                    )

            # Metrics
            if include_metrics and render_sections:
                sections.append(
                    NotebookSection(
                        heading="Performance Metrics",
                        content=self._generate_metrics_section(session),
                        level=2,
                    )
                )

            # Learnings from database (async). Gated on render_sections too
            # (issue #128) so query_project_learnings is not issued when the
            # rollup is suppressed.
            if self.database and render_sections:
                learnings_content = await self._generate_learnings_section_async(
                    session.project_path,
                    since_days=since_days,
                    exclude_superseded=exclude_superseded,
                    project_name=session.project_name,
                )
                if learnings_content:
                    sections.append(
                        NotebookSection(
                            heading="Project Learnings",
                            content=learnings_content,
                            level=2,
                        )
                    )

            key_changes = list(set(self._extract_key_changes(session)) | set(files_changed))[:20]
            if tags is None:
                tags = self._auto_generate_tags(session, agents_used, key_changes)

            summary_markdown = self._generate_summary_markdown(
                title,
                sections,
                session,
                duration_minutes,
                body=body,
                render_sections=render_sections,
            )
            notebook = SessionNotebook(
                session_id=session_id,
                title=title,
                created_at=datetime.now(UTC).isoformat(),
                project_name=session.project_name,
                project_path=session.project_path,
                duration_minutes=round(duration_minutes, 2),
                sections=sections,
                summary_markdown=summary_markdown,
                authored_body=body,
                key_changes=key_changes,
                agents_used=agents_used,
                decisions_made=decisions_made,
                tags=tags,
            )

            # File status is always reported explicitly (issue #128) rather
            # than leaving the caller to infer "no file" from a null
            # file_path, which conflated "not requested", "filesystem
            # disabled", and "write failed" into the same signal.
            # The file is written AFTER the database insert so an insert_only
            # conflict leaves an existing notebook file untouched (#276).
            # Save to database
            search_indexed = False
            if save_to_database and self.database:
                summary_row = {
                    "session_id": session_id,
                    "title": title,
                    "summary_markdown": summary_markdown,
                    "authored_body": body,
                    "key_changes": key_changes,
                    "tags": tags,
                    "created_at": datetime.now(UTC),
                }
                if insert_only:
                    # Issue #276: never overwrite a row a racing writer created.
                    if not await self.database.insert_session_summary_if_absent(summary_row):
                        return NotebookResult(
                            session_id=session_id,
                            status="exists",
                            message="Notebook already exists",
                        )
                else:
                    await self.database.save_session_summary(summary_row)
                search_indexed = True

            file_path = None
            if not save_to_file:
                file_status = "skipped: save_to_file=false"
            elif not self.use_filesystem:
                file_status = "skipped: filesystem persistence disabled"
            else:
                try:
                    file_path = self._save_notebook_to_file(session_id, notebook)
                    file_status = "written"
                except OSError as e:
                    debug_logger.debug(f"Notebook file write failed for {session_id}: {e}")
                    file_status = f"failed: {e}"

            return NotebookResult(
                session_id=session_id,
                status="success",
                notebook=notebook,
                markdown_output=summary_markdown,
                file_path=file_path,
                file_status=file_status,
                search_indexed=search_indexed,
                message=f"Notebook created with {len(sections)} sections",
                warnings=nb_warnings,
                project_path_source=path_source(session.project_path, usable_path),
            )
        except SessionContextRequiredError:
            raise
        except Exception as e:
            debug_logger.error(f"Error creating async notebook: {e}")
            return NotebookResult(
                session_id=session_id or "unknown",
                status="error",
                message=str(e),
            )

    def _generate_overview_section(self, session: Session, duration_minutes: float) -> str:
        """Generate the overview section content."""
        return f"""
**Project**: {session.project_name}
**Path**: `{session.project_path}`
**Started**: {session.started.strftime("%Y-%m-%d %H:%M:%S")}
**Duration**: {duration_minutes:.1f} minutes
**Status**: {session.status.value}
**Mode**: {session.mode}

### Session Health
- Overall Score: {session.health_status.overall_score:.0f}%
- Continuity Valid: {"Yes" if session.health_status.continuity_valid else "No"}
- Files Valid: {"Yes" if session.health_status.files_valid else "No"}
""".strip()

    def _generate_agents_section(self, session: Session) -> tuple[str, list[str]]:
        """Generate agents section and return agent names."""
        agents_used = []
        lines = []

        for agent in session.agents_executed:
            agents_used.append(agent.agent_name)
            status_emoji = (
                "✅"
                if agent.status == ExecutionStatus.SUCCESS
                else "⚠️"
                if agent.status == ExecutionStatus.RUNNING
                else "❔"
                if agent.status == ExecutionStatus.INDETERMINATE
                else "❌"
            )
            lines.append(f"- {status_emoji} **{agent.agent_name}** ({agent.agent_type})")

            if agent.execution_steps:
                lines.append(f"  - Steps: {len(agent.execution_steps)}")
                for step in agent.execution_steps[:3]:  # Show first 3 steps
                    lines.append(f"    - {step.operation}: {step.description[:50]}...")

        return "\n".join(lines), agents_used

    def _generate_decisions_section(self, session: Session) -> tuple[str, list[str]]:
        """Generate decisions section and return decision descriptions."""
        decisions_made = []
        lines = []

        for decision in session.decisions:
            decisions_made.append(decision.description)
            impact_emoji = {
                ImpactLevel.LOW: "🟢",
                ImpactLevel.MEDIUM: "🟡",
                ImpactLevel.HIGH: "🟠",
                ImpactLevel.CRITICAL: "🔴",
            }.get(decision.impact_level, "⚪")

            lines.append(f"- {impact_emoji} **{decision.description}**")
            if decision.rationale:
                lines.append(f"  - Rationale: {decision.rationale}")
            if decision.artifacts:
                lines.append(f"  - Artifacts: {', '.join(decision.artifacts[:3])}")

        return "\n".join(lines), decisions_made

    @staticmethod
    def _count_commands(session: Session) -> int | None:
        """Total recorded commands, or None when no step ever carried one.

        None means "never measured" (#161/#201), distinct from a measured 0.
        """
        per_step = [
            len(step.commands_executed)
            for agent in session.agents_executed
            for step in agent.execution_steps
        ]
        total = sum(per_step)
        return total if total else None

    @staticmethod
    def _derive_execution_counts(session: Session) -> dict[str, int | None]:
        """Count executions by outcome from session.agents_executed.

        Shared by the notebook metrics table and the dashboard views so both
        report the same numbers (see _generate_metrics_section for why these
        are derived rather than read from the stored performance blob).
        """
        agents = session.agents_executed

        def by_status(status: ExecutionStatus) -> int:
            return sum(1 for agent in agents if agent.status == status)

        return {
            "agents_executed": len(agents),
            "successful_executions": by_status(ExecutionStatus.SUCCESS),
            "failed_executions": by_status(ExecutionStatus.ERROR),
            "indeterminate_executions": by_status(ExecutionStatus.INDETERMINATE),
            "abandoned_executions": by_status(ExecutionStatus.ABANDONED),
            "commands_executed": SessionIntelligenceEngine._count_commands(session),
        }

    def _generate_metrics_section(self, session: Session) -> str:
        """Generate performance metrics section.

        The count-like rows are DERIVED from the same lists the rest of the
        notebook renders, not read from session.performance_metrics. Reading
        the stored blob made a notebook contradict itself: a cold-loaded
        session showed 26 entries under "Agents Executed" above a metrics
        table reporting 2, because that counter is refreshed only on the live
        track_execution path and had been written mid-session.

        Deriving is display-only and deliberately writes nothing back. The
        stale stored value is a recording-side problem; silently "correcting"
        it from here would persist a number this method is not authoritative
        for, and a notebook render is the wrong place to mutate session state.

        Timing and efficiency stay on the stored blob -- no list carried on
        the session can reproduce them.
        """
        metrics = session.performance_metrics

        counts = self._derive_execution_counts(session)
        successful = counts["successful_executions"]
        failed = counts["failed_executions"]
        indeterminate = counts["indeterminate_executions"]
        abandoned = counts["abandoned_executions"]
        commands = "n/a" if counts["commands_executed"] is None else counts["commands_executed"]

        # Unmeasured ("n/a") is distinct from measured-as-zero -- an
        # unfinalized session has never recorded a wall-clock time, and a
        # session with no terminal executions has never recorded a success
        # rate, so both must render as "n/a" rather than a confident 0.
        total_time_display = (
            "n/a"
            if not metrics.total_execution_time_ms
            else f"{metrics.total_execution_time_ms / 1000:.1f}s"
        )
        efficiency_display = (
            "n/a" if metrics.efficiency_score is None else f"{metrics.efficiency_score:.1f}%"
        )

        return f"""
| Metric | Value |
|--------|-------|
| Total Execution Time | {total_time_display} |
| Agents Executed | {len(session.agents_executed)} |
| Successful Executions | {successful} |
| Failed Executions | {failed} |
| Indeterminate Executions | {indeterminate} |
| Abandoned Executions | {abandoned} |
| Commands Executed | {commands} |
| Decisions Made | {len(session.decisions)} |
| Efficiency Score | {efficiency_display} |
""".strip()

    async def _generate_files_section_async(self, session_id: str) -> tuple[str | None, list[str]]:
        """Async version: Generate files section from database."""
        changed_files: list[str] = []

        if not self.database:
            return None, changed_files

        file_ops = await self.database.query_file_operations_by_session(session_id)
        if not file_ops:
            return None, changed_files

        # Group by operation type
        by_type: dict[str, list[dict]] = {
            "create": [],
            "edit": [],
            "delete": [],
            "read": [],
        }
        for op in file_ops:
            op_type = op.get("operation", "edit").lower()
            if op_type in by_type:
                by_type[op_type].append(op)
            changed_files.append(op.get("file_path", ""))

        lines = [
            "| Operation | File | Lines | Summary |",
            "|-----------|------|-------|---------|",
        ]

        for op_type in ["create", "edit", "delete"]:
            ops = by_type.get(op_type, [])
            for op in ops:
                file_path = op.get("file_path", "")
                lines_info = f"+{op.get('lines_added', 0)}/-{op.get('lines_removed', 0)}"
                summary = (op.get("summary") or "")[:50]
                lines.append(f"| {op_type} | `{file_path}` | {lines_info} | {summary} |")

        if len(lines) == 2:  # Only header
            return None, changed_files

        return "\n".join(lines), changed_files

    async def _generate_learnings_section_async(
        self,
        project_path: str,
        since_days: int | None = None,
        exclude_superseded: bool = True,
        project_name: str | None = None,
    ) -> str | None:
        """Async version: Generate learnings section from database."""
        if not self.database:
            return None

        learnings = await self.database.query_project_learnings(
            project_path,
            limit=10,
            exclude_superseded=exclude_superseded,
            since_days=since_days,
            project_name=project_name,
        )
        if not learnings:
            return None

        lines = ["This project has accumulated the following learnings:\n"]

        for learning in learnings:
            category = learning.get("category", "general")
            content = learning.get("learning_content", "")
            trigger = learning.get("trigger_context", "")
            success_count = learning.get("success_count", 0)

            category_emoji = {
                "error_fix": "🔧",
                "pattern": "📋",
                "preference": "⚙️",
                "workflow": "🔄",
            }.get(category, "💡")

            content_preview = content[:100] + ("..." if len(content) > 100 else "")
            lines.append(f"- {category_emoji} **{category}**: {content_preview}")
            if trigger:
                trigger_preview = trigger[:80] + ("..." if len(trigger) > 80 else "")
                lines.append(f"  - *Trigger*: {trigger_preview}")
            if success_count > 1:
                lines.append(f"  - *Used successfully*: {success_count} times")

        return "\n".join(lines)

    def _extract_key_changes(self, session: Session) -> list[str]:
        """Extract key file changes from agent executions."""
        changes = set()

        for agent in session.agents_executed:
            for step in agent.execution_steps:
                # Extract tools that typically modify files
                for tool in step.tools_used:
                    if any(
                        action in tool.lower() for action in ["write", "edit", "create", "modify"]
                    ):
                        changes.add(tool)

        # Also check decision artifacts
        for decision in session.decisions:
            for artifact in decision.artifacts:
                if artifact.endswith((".py", ".js", ".ts", ".toml", ".yaml", ".yml", ".md")):
                    changes.add(artifact)

        return list(changes)[:20]  # Limit to 20 changes

    def _auto_generate_tags(
        self,
        session: Session,
        agents_used: list[str],
        key_changes: list[str],
    ) -> list[str]:
        """Auto-generate tags based on session content."""
        tags = set()

        # Add project name as tag
        tags.add(session.project_name.lower().replace(" ", "-"))

        # Add agent types as tags
        for agent in agents_used:
            if "test" in agent.lower():
                tags.add("testing")
            if "quality" in agent.lower():
                tags.add("quality")
            if "security" in agent.lower():
                tags.add("security")
            if "deploy" in agent.lower():
                tags.add("deployment")

        # Add file type tags
        extensions = set()
        for change in key_changes:
            if "." in change:
                ext = change.split(".")[-1]
                if ext in ("py", "python"):
                    extensions.add("python")
                elif ext in ("js", "ts", "jsx", "tsx"):
                    extensions.add("javascript")
                elif ext in ("yaml", "yml", "toml"):
                    extensions.add("config")

        tags.update(extensions)

        return list(tags)[:10]  # Limit to 10 tags

    def _generate_summary_markdown(
        self,
        title: str,
        sections: list[NotebookSection],
        session: Session,
        duration_minutes: float,
        body: str | None = None,
        render_sections: bool = True,
    ) -> str:
        """Generate the complete markdown document.

        Args:
            body: Caller-authored narrative, emitted verbatim right after
                the header when supplied.
            render_sections: Whether to render the compiled sections
                (agents, decisions, metrics, learnings, files) below the
                body. See session_create_notebook for the default logic.
        """
        lines = [
            f"# {title}",
            "",
            f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"> Duration: {duration_minutes:.1f} minutes",
            "",
        ]

        if body is not None:
            lines.append(body)
            lines.append("")

        if render_sections:
            for section in sections:
                heading_prefix = "#" * section.level
                lines.append(f"{heading_prefix} {section.heading}")
                lines.append("")
                lines.append(section.content)
                lines.append("")

        # Add footer
        lines.extend(
            [
                "---",
                "",
                f"*Session ID: `{session.id}`*",
                "*Generated by session-intelligence MCP server*",
            ]
        )

        return "\n".join(lines)

    def _save_notebook_to_file(self, session_id: str, notebook: SessionNotebook) -> str:
        """Save notebook markdown to file."""
        session_dir = self.claude_sessions_path / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        # Save markdown file
        notebook_file = session_dir / "session-notebook.md"
        with open(notebook_file, "w") as f:
            f.write(notebook.summary_markdown)

        # Save JSON metadata
        metadata_file = session_dir / "notebook-metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(notebook.model_dump(), f, indent=2, default=str)

        debug_logger.info(f"Saved notebook to: {notebook_file}")
        return str(notebook_file)

    # ===== SESSION SEARCH =====

    async def session_search(
        self,
        query: str,
        search_type: str = "fulltext",
        limit: int = 20,
        project_name: str | None = None,
    ) -> SearchResults:
        """
        Search across sessions, decisions or learnings.

        Args:
            query: websearch syntax on both backends: words are ANDed,
                OR (any case),-word / -"phrase" negates, "quoted phrase"
            search_type: "fulltext", "tag", "file", "learnings" or "decisions"
            limit: Maximum results to return
            project_name: Optional exact project-name filter

        Returns:
            SearchResults with matching sessions
        """
        if not self.database:
            debug_logger.warning("No database configured for session search")
            return SearchResults(query=query, total_results=0, results=[])

        try:
            # Call database search_sessions method
            search_results = await self.database.search_sessions(
                query=query,
                search_type=search_type,
                limit=limit,
                project_name=project_name,
            )

            # Convert database results to SearchResult model instances
            results = []
            for result in search_results:
                # Convert datetime to ISO string if present
                started_at = result.get("started_at")
                if started_at and hasattr(started_at, "isoformat"):
                    started_at = started_at.isoformat()
                elif started_at:
                    started_at = str(started_at)

                # Extract tags if they're in JSON format
                tags = result.get("tags", [])
                if isinstance(tags, str):
                    import json

                    try:
                        tags = json.loads(tags)
                    except (json.JSONDecodeError, TypeError):
                        tags = []

                results.append(
                    SearchResult(
                        session_id=result.get("session_id", ""),
                        learning_id=result.get("learning_id"),
                        title=result.get("title"),
                        snippet=result.get("snippet", ""),
                        relevance=float(result.get("relevance") or 0.0),
                        project_name=result.get("project_name"),
                        project_path=result.get("project_path"),
                        started_at=started_at,
                        tags=tags,
                        summary=(
                            result.get("summary")
                            if search_type in ("decisions", "learnings")
                            else None
                        ),
                    )
                )

            debug_logger.info(f"Session search for '{query}' returned {len(results)} results")
            return SearchResults(query=query, total_results=len(results), results=results)

        except Exception as e:
            debug_logger.error(f"Error in session_search: {e}")
            return SearchResults(query=query, total_results=0, results=[])

    @staticmethod
    def _shape_notebook_body(
        row: dict[str, Any],
        outline: bool,
        section: str | None,
        offset: int,
        max_chars: int | None,
        search: str | None = None,
        include_key_changes: bool = False,
    ) -> None:
        """Apply outline / search / section / window to a notebook row in place (issue #141).

        outline and search take precedence: when either is set, section / offset /
        max_chars are ignored, bodies are dropped and no ``_body_window`` is added.
        """
        if not include_key_changes:
            row["key_changes_count"] = len(row.pop("key_changes", None) or [])
        fields = [f for f in ("authored_body", "summary_markdown") if row.get(f)]
        if outline or search is not None:
            if outline:
                source = fields[0] if fields else None
                row["outline"] = parse_outline(row[source]) if source else []
                row["outline_source"] = source
            if search is not None:
                row["search_matches"] = {}
                for field_name in fields:
                    found, total = find_matches(row[field_name], search)
                    row["search_matches"][field_name] = {
                        "total": total,
                        "returned": len(found),
                        "matches": found,
                    }
            row.pop("authored_body", None)
            row.pop("summary_markdown", None)
            return

        windows: dict[str, dict[str, int | None]] = {}
        errors: list[str] = []
        for field_name in fields:
            text = row[field_name]
            if section is not None:
                text, error = extract_section(text, section)
                if error:
                    errors.append(f"{field_name}: {error}")
            row[field_name], windows[field_name] = apply_window(text, offset, max_chars)
        row["_body_window"] = windows
        if errors:
            row["_section_error"] = "; ".join(errors)

    async def session_query_notebooks(
        self,
        project_path: str | None = None,
        project_name: str | None = None,
        tags: list[str] | None = None,
        limit: int = 20,
        summary_only: bool = True,
        outline: bool = False,
        section: str | None = None,
        offset: int = 0,
        max_chars: int | None = None,
        search: str | None = None,
        include_key_changes: bool = False,
        session_id: str | None = None,
        title: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query session notebooks/summaries with optional filters.

        ``session_id`` returns only that session's notebook (0 or 1 rows) and
        ``title`` filters by case-insensitive literal substring; both are
        AND-combined with project_name/tags (blank title raises ValueError).

        Issue #141 body controls (any of them implies summary_only=False):
        outline replaces bodies with a heading outline; search adds
        ``search_matches`` per body field (case-insensitive literal matches
        with absolute offsets, nearest heading and snippet) over the FULL
        body and drops the bodies; section keeps only the named markdown
        section; offset/max_chars window the body after section selection
        (metadata under ``_body_window``). Precedence: when outline and/or
        search is set, section/offset/max_chars are ignored and no
        ``_body_window`` is added. Invalid offset/max_chars or a blank
        search raise ValueError. In these body modes ``key_changes`` is
        replaced by ``key_changes_count`` unless include_key_changes=True
        (which alone does not enable body mode).

        Args:
            project_path: Project path filter, accepted for convenience and
                resolved to a project_name (issue #62: the old implementation
                compared project_path with raw SQL string equality against
                s.project_path -- a trailing slash, an unresolved symlink, or
                a session created from a subdirectory would silently return
                zero rows instead of erroring). Ignored if project_name is
                also given.
            project_name: Filter by project name. This is what rows are
                actually keyed on elsewhere in this module (see
                session_recall) and is the preferred filter.
            tags: Filter by tags
            limit: Maximum results to return
            summary_only: When True (default), project each row down to
                only session_id, title, tags, created_at, and project_name
                (omitting any of those keys absent from the row). Full rows
                carry summary_markdown + authored_body + key_changes and
                overflow client tool-result caps at the default limit
                (issue #126). Set False to get full rows as before.

        Returns:
            List of session notebook summaries. If project_path is supplied
            but cannot be bound to a usable project_name, returns an empty
            list (with a logged warning) rather than silently falling back
            to an unfiltered query across every project's notebooks.
        """
        validate_window_params(offset, max_chars, search)
        if title is not None and not title.strip():
            raise ValueError("title must be a non-empty, non-whitespace string")
        body_mode = (
            outline
            or search is not None
            or section is not None
            or offset > 0
            or max_chars is not None
        )
        if body_mode:
            summary_only = False

        if not self.database:
            debug_logger.warning("No database configured for session_query_notebooks")
            return []

        effective_project_name = project_name

        # No explicit project_name: try to derive one from project_path.
        # Mirrors the guard in session_log_decision/session_log_learning
        # (see ~line 1302 and ~line 2754): reject a relative project_path
        # because derive_project_name() resolves it against the SERVER's
        # cwd, not the caller's, and discard a derived UNBOUND result
        # rather than using it, to avoid recreating the invisible-rows bug
        # #48 fixed. Unlike those write paths, an unusable project_path
        # here must NOT fall back to an unfiltered query -- that would
        # silently return every project's notebooks for a call the caller
        # explicitly scoped to one project.
        if not effective_project_name and project_path:
            if project_path != UNKNOWN_PROJECT_PATH and Path(project_path).is_absolute():
                derived_name = derive_project_name(project_path)
                if derived_name != UNBOUND:
                    effective_project_name = derived_name
                else:
                    debug_logger.warning(
                        f"session_query_notebooks: project_path "
                        f"{project_path!r} could not be bound to a project "
                        "name; returning no results instead of querying "
                        "unscoped"
                    )
                    return []
            else:
                debug_logger.warning(
                    f"session_query_notebooks: project_path {project_path!r} "
                    "is not usable (relative path or unknown sentinel); "
                    "returning no results instead of querying unscoped"
                )
                return []

        try:
            results = await self.database.query_session_summaries(
                project_name=effective_project_name,
                tags=tags,
                limit=limit,
                session_id=session_id,
                title=title,
            )

            # Convert datetime objects to ISO strings for JSON serialization
            for result in results:
                for key in ["created_at", "updated_at"]:
                    if key in result and hasattr(result[key], "isoformat"):
                        result[key] = result[key].isoformat()

            # Project down to a lightweight summary by default (issue #126):
            # full rows carry summary_markdown + authored_body + key_changes
            # and overflow client tool-result caps at the default limit.
            if summary_only:
                summary_keys = ("session_id", "title", "tags", "created_at", "project_name")
                results = [
                    {key: result[key] for key in summary_keys if key in result}
                    for result in results
                ]
            elif body_mode:
                for result in results:
                    self._shape_notebook_body(
                        result, outline, section, offset, max_chars, search, include_key_changes
                    )

            debug_logger.info(f"session_query_notebooks returned {len(results)} results")
            return results

        except Exception as e:
            debug_logger.error(f"Error in session_query_notebooks: {e}")
            return []

    @staticmethod
    def _validate_notebook_update_mode(
        mode: str, section: str | None, body: str | None
    ) -> str | None:
        """Return an error message for an invalid mode/section/body combination, else None."""
        if mode not in ("replace", "append", "insert_after_section"):
            return f"Invalid mode {mode!r}: use replace, append or insert_after_section"
        if mode == "insert_after_section" and not (section and section.strip()):
            return "mode='insert_after_section' requires a non-blank section"
        if mode != "insert_after_section" and section is not None:
            return "section is only valid with mode='insert_after_section'"
        if mode != "replace" and not body:
            return f"mode={mode!r} requires a non-empty body"
        return None

    @staticmethod
    def _compose_notebook_body(
        existing: str, mode: str, body: str, section: str | None
    ) -> tuple[str, str | None, str | None]:
        """Return (new_body, inserted_after, error) for append / insert_after_section."""
        if mode == "append":
            joined = existing.rstrip("\n") + "\n\n" + body if existing.strip() else body
            return joined, None, None
        new_body, heading, error = insert_after_section(existing, section or "", body)
        return new_body or "", heading, error

    async def _write_notebook_update(
        self,
        session_id: str,
        project_name: str | None,
        mode: str,
        body: str | None,
        title: str | None,
        section: str | None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Write an update to an existing notebook; returns (error_result, inserted_after).

        append / insert_after_section read-modify-write inside one locked
        transaction so concurrent writers cannot lose each other's text (#276);
        replace is a blind write.
        """
        assert self.database is not None
        if mode == "replace":
            if not await self.database.update_session_summary_body(
                session_id, authored_body=body, title=title
            ):
                return await self._notebook_missing_error(session_id, project_name), None
            return None, None

        def compose(existing_body: str | None) -> tuple[str | None, tuple[str | None, str | None]]:
            new_body, heading, error = self._compose_notebook_body(
                existing_body or "", mode, body or "", section
            )
            return (None if error else new_body), (heading, error)

        found, extra = await self.database.modify_session_summary_body(
            session_id, compose, title=title
        )
        if not found:
            return await self._notebook_missing_error(session_id, project_name), None
        heading, error = extra
        if error:
            return {"status": "error", "session_id": session_id, "message": error}, None
        return None, heading

    async def _notebook_missing_error(
        self, session_id: str, project_name: str | None
    ) -> dict[str, Any]:
        """Build the 'no notebook for this session' error, naming candidates (issue #127)."""
        find_hint = (
            "Use session_query_notebooks(project_name=..., title=...) to find the "
            "session_id of the notebook you want."
        )
        message = (
            f"No notebook exists for session {session_id!r}; call session_create_notebook "
            "first, or pass create_if_missing=true with a body (replace or append "
            f"mode only; not insert_after_section). {find_hint}"
        )
        # When project_name was supplied, name up to 5 candidate sessions that
        # DO have notebooks so the caller can retry with an explicit session_id.
        if project_name is not None and self.database is not None:
            candidates = await self.database.query_session_summaries(
                project_name=project_name, limit=5
            )
            candidate_ids = [row["session_id"] for row in candidates if row.get("session_id")]
            if candidate_ids:
                message = (
                    f"No notebook exists for session {session_id!r}; sessions with "
                    f"notebooks for project {project_name!r}: {candidate_ids}. Pass "
                    "one of these explicitly via session_id, call "
                    "session_create_notebook first, or pass create_if_missing=true "
                    "with a body (replace or append mode only; not "
                    f"insert_after_section). {find_hint}"
                )
        return {"status": "error", "session_id": session_id, "message": message}

    @staticmethod
    def _describe_notebook_rows(rows: list[dict[str, Any]]) -> list[str]:
        """Render notebook rows as 'title (session_id, created_at)' strings."""
        described = []
        for row in rows:
            raw = row.get("created_at")
            created = raw.isoformat() if isinstance(raw, datetime) else raw
            described.append(f"{row.get('title')!r} (session_id={row['session_id']}, {created})")
        return described

    async def _select_notebook_by_title(
        self,
        match_title: str,
        session_id: str | None,
        project_name: str | None,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Resolve a notebook by title substring; returns (session_id, error)."""
        assert self.database is not None
        rows = await self.database.query_session_summaries(
            project_name=project_name, title=match_title, limit=6, session_id=session_id
        )
        scope = f"project {project_name!r}" if project_name else "any project"
        if len(rows) == 1:
            return rows[0]["session_id"], None
        if len(rows) > 1:
            return None, {
                "status": "error",
                "code": "ambiguous",
                "message": (
                    f"ambiguous: match_title={match_title!r} matches {len(rows)} or more "
                    f"notebooks in {scope}: {self._describe_notebook_rows(rows[:5])}. "
                    "Pass session_id (or a more specific match_title); nothing was written."
                ),
            }
        if session_id is not None:
            owner = await self.database.get_session_summary(session_id)
            if owner is not None:
                return None, {
                    "status": "error",
                    "code": "conflict",
                    "session_id": session_id,
                    "message": (
                        f"match_title={match_title!r} does not match the notebook of "
                        f"session_id={session_id!r} (title {owner.get('title')!r}); "
                        "drop one selector. Nothing was written."
                    ),
                }
        recent = await self.database.query_session_summaries(project_name=project_name, limit=5)
        return None, {
            "status": "error",
            "code": "not_found",
            "message": (
                f"No notebook title matches {match_title!r} in {scope}. Recent notebooks: "
                f"{self._describe_notebook_rows(recent) or 'none'}. Use "
                "session_query_notebooks(project_name=..., title=...) to find the session_id."
            ),
        }

    async def _resolve_notebook_update_target(
        self,
        session_id: str | None,
        session_name: str | None,
        project_name: str | None,
        match_title: str | None,
        allow_unbound: bool,
    ) -> tuple[str | None, str, dict[str, Any] | None]:
        """Pick the session whose notebook to update WITHOUT creating any session.

        Returns (session_id, resolved_by, error); ``resolved_by`` is one of
        session_id | session_name | match_title | project_name | unbound.
        Never reads the process-wide current-session cache.
        """
        assert self.database is not None
        resolved_by = "session_id" if session_id is not None else "session_name"
        if session_id is None and session_name is not None:
            resolved = await self._resolve_session_context(
                session_name=session_name,
                project_name=project_name,
                create_if_missing=False,
                set_current=False,
            )
            session_id = resolved.session_id
        if match_title is not None:
            sid, error = await self._select_notebook_by_title(match_title, session_id, project_name)
            return sid, resolved_by if session_id is not None else "match_title", error
        if session_id is not None:
            resolved = await self._resolve_session_context(
                session_id=session_id,
                project_name=project_name,
                create_if_missing=False,
                set_current=False,
            )
            return resolved.session_id, resolved_by, None
        if project_name is not None:
            # project_name resolves to the newest session that OWNS a notebook,
            # not merely the newest active session (issue #127 resolution half).
            rows = await self.database.query_session_summaries(project_name=project_name, limit=1)
            if rows:
                return rows[0]["session_id"], "project_name", None
            resolved = await self._resolve_session_context(
                project_name=project_name,
                create_if_missing=False,
                set_current=False,
                require_unique_for="session_update_notebook",
            )
            return resolved.session_id, "project_name", None
        if allow_unbound:
            rows = await self.database.query_session_summaries(project_name=UNBOUND, limit=1)
            if rows:
                return rows[0]["session_id"], "unbound", None
        raise SessionContextRequiredError(
            "session_update_notebook requires at least one of: session_id, session_name, "
            "project_name or match_title. (allow_unbound=True only targets the newest "
            "existing '_unbound_' notebook; it never creates a session.)"
        )

    async def session_update_notebook(
        self,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        body: str | None = None,
        title: str | None = None,
        allow_unbound: bool = False,
        mode: str = "replace",
        section: str | None = None,
        match_title: str | None = None,
        create_if_missing: bool = False,
    ) -> dict[str, Any]:
        """
        Update the caller-authored body and/or title of an existing notebook.

        Never creates a session. ``match_title`` selects the notebook by
        case-insensitive title substring (scoped by project_name when given);
        0 matches or >1 matches error without guessing. ``create_if_missing``
        creates the notebook (replace/append only) when the resolved session
        exists but has none.

        mode: "replace" (default) overwrites the body; "append" adds body
        after the existing one; "insert_after_section" adds body at the end of
        the markdown section named by ``section`` (required for that mode
        only). A missing/ambiguous section errors and writes nothing.

        Args:
            session_id: Explicit session ID whose notebook to update
            session_name: Named session whose notebook to update
            project_name: Project whose NEWEST NOTEBOOK to update (the newest
                session that owns a notebook, not necessarily its newest
                active session); the result carries an implicit_notebook_pick
                warning. Must not be blank.
            body: New caller-authored narrative, stored verbatim
            title: New title for the notebook
            allow_unbound: If True and no other selector is given, target the
                newest existing '_unbound_' notebook (deprecated; never uses
                the engine's ambient session and never creates one)
            match_title: Case-insensitive title substring selecting the notebook
            create_if_missing: Create the notebook (replace/append only, body
                required) when the resolved session has none

        Pass at least one of session_id, session_name, project_name or
        match_title, or set allow_unbound=True to opt into the legacy fallback.

        Returns:
            Dict with status and message
        """
        # Validate every parameter BEFORE touching any session (issue #274).
        mode_error = self._validate_notebook_update_mode(mode, section, body)
        if mode_error:
            return {"status": "error", "message": mode_error}
        if body is None and title is None:
            return {"status": "error", "message": "Nothing to update: pass body and/or title"}
        if match_title is not None and not match_title.strip():
            return {"status": "error", "message": "match_title must not be blank"}
        # A blank scope would reach the SQL layer as "no filter" and could
        # update an unrelated project's notebook.
        for label, value in (("project_name", project_name), ("session_name", session_name)):
            if value is not None and not value.strip():
                return {"status": "error", "message": f"{label} must not be blank"}
        if self.database is None:
            return {"status": "error", "message": "No database configured"}
        try:
            # Target resolution passes set_current=False: updating a notebook must
            # never touch the process-wide _current_session_id (bug class #72/#74/#77).
            session_id, resolved_by, error = await self._resolve_notebook_update_target(
                session_id, session_name, project_name, match_title, allow_unbound
            )
            if error is not None or session_id is None:
                return error or {"status": "error", "message": "No session found"}

            existing = await self.database.get_session_summary(session_id)
            created = False
            if existing is None:
                if not (create_if_missing and mode != "insert_after_section" and body is not None):
                    return await self._notebook_missing_error(session_id, project_name)
                # insert_only: a racing creator must not be overwritten (#276).
                created_result = await self.session_create_notebook_async(
                    session_id=session_id,
                    title=title,
                    body=body,
                    save_to_file=False,
                    insert_only=True,
                )
                if created_result.status == "success":
                    created = True
                elif created_result.status != "exists":
                    return {
                        "status": "error",
                        "session_id": session_id,
                        "message": created_result.message or "Failed to create notebook",
                    }
                existing = await self.database.get_session_summary(session_id) or {}

            inserted_after: str | None = None
            if not created:
                failure, inserted_after = await self._write_notebook_update(
                    session_id, project_name, mode, body, title, section
                )
                if failure is not None:
                    return failure

            updated_fields = [
                name for name, value in (("body", body), ("title", title)) if value is not None
            ]
            debug_logger.info(f"session_update_notebook updated {session_id}: {updated_fields}")
            result: dict[str, Any] = {
                "status": "success",
                "session_id": session_id,
                "title": title if title is not None else existing.get("title"),
                "mode": mode,
                "updated_fields": updated_fields,
                "message": "Notebook created" if created else "Notebook updated successfully",
            }
            if created:
                result["created"] = True
            if inserted_after is not None:
                result["inserted_after"] = inserted_after
            result["resolved_by"] = resolved_by
            if resolved_by == "project_name":
                # Implicit newest-notebook pick: say which one, so a wrong guess is visible.
                result["warnings"] = [
                    {
                        "code": "implicit_notebook_pick",
                        "message": (
                            f"project_name alone picked the newest notebook "
                            f"{result['title']!r} (session_id={session_id!r}). Pass "
                            "match_title or session_id to target a notebook explicitly."
                        ),
                    }
                ]
            return result
        except SessionContextRequiredError:
            raise
        except Exception as e:
            debug_logger.error(f"Error updating notebook: {e}")
            return {
                "status": "error",
                "message": (
                    f"Failed to update notebook: {e}. Use "
                    "session_query_notebooks(project_name=..., title=...) to find the session_id, "
                    "or session_create_notebook to create a notebook."
                ),
            }

    async def session_recall(
        self,
        project_name: str,
        include: list[str] | None = None,
        limit: int = 10,
        days: int = 30,
        project_path: str | None = None,
        exclude_project_paths: list[str] | None = None,
        include_ancestors: bool = True,
    ) -> dict[str, Any]:
        """
        Recall project knowledge across all sessions.

        Returns consolidated decisions, learnings, notebooks, and session history
        for a project, regardless of which session created them. This solves the
        problem of session ID changes on restart causing loss of recall.

        Args:
            project_name: Project to recall knowledge for
            include: Sections to include. Options: sessions, decisions,
                learnings, notebooks (default: all)
            limit: Max items per section
            days: How far back to look
            project_path: Optional absolute path narrowing every section to
                rows recorded under that exact path (e.g. one worktree of a
                project). Exact match against the stored value; a relative
                path is rejected since it can never match.
            exclude_project_paths: Optional absolute paths (max 50); rows
                recorded under any of these exact paths are dropped from every
                section. Rows with no recorded path are kept (issue #244).
            include_ancestors: When the project has ancestors (see
                session_set_project_parent), decisions, learnings and
                notebooks also return ancestor-project entries after the
                project's own, within the per-section limit, tagged
                ``inherited_from``. project_path never filters ancestor rows.

        Returns:
            Consolidated project knowledge dict
        """
        debug_logger.info(f"Recalling project knowledge for: {project_name}")

        problem: str | None = None
        excluded: list[str] = []
        if project_path is not None and usable_project_path(project_path) is None:
            problem = f"project_path {project_path!r} is not an absolute path"
        elif exclude_project_paths and len(exclude_project_paths) > MAX_EXCLUDE_PROJECT_PATHS:
            problem = (
                f"exclude_project_paths has {len(exclude_project_paths)} entries "
                f"(max {MAX_EXCLUDE_PROJECT_PATHS})"
            )
        else:
            for raw in exclude_project_paths or []:
                usable = usable_project_path(raw)
                if usable is None:
                    problem = f"exclude_project_paths entry {raw!r} is not an absolute path"
                    break
                excluded.append(usable)
        if problem is not None:
            return {
                "project_name": project_name,
                "error": f"session_recall: {problem}",
                "sessions": [],
                "decisions": [],
                "learnings": [],
                "notebooks": [],
                "counts": {"sessions": 0, "decisions": 0, "learnings": 0, "notebooks": 0},
            }

        if not self.database:
            debug_logger.warning("No database configured for session_recall")
            return {
                "project_name": project_name,
                "error": "No database configured",
                "sessions": [],
                "decisions": [],
                "learnings": [],
                "notebooks": [],
                "counts": {"sessions": 0, "decisions": 0, "learnings": 0, "notebooks": 0},
            }

        try:
            extra: dict[str, Any] = {"exclude_project_paths": excluded} if excluded else {}
            result = await self.database.recall_project(
                project_name=project_name,
                include=include,
                limit=limit,
                days=days,
                project_path=usable_project_path(project_path),
                **extra,
            )
            if include_ancestors:
                await self._merge_ancestor_recall(
                    result, project_name, include, limit, days, excluded
                )

            debug_logger.info(f"Recall for '{project_name}': {result.get('counts', {})}")
            return result

        except Exception as e:
            debug_logger.error(f"Error in session_recall: {e}")
            return {
                "project_name": project_name,
                "error": str(e),
                "sessions": [],
                "decisions": [],
                "learnings": [],
                "notebooks": [],
                "counts": {"sessions": 0, "decisions": 0, "learnings": 0, "notebooks": 0},
            }

    async def _merge_ancestor_recall(
        self,
        result: dict[str, Any],
        project_name: str,
        include: list[str] | None,
        limit: int,
        days: int,
        excluded: list[str],
    ) -> None:
        """Append ancestor-project entries to ``result`` (issue #244 part 2).

        Own rows stay first; ancestors (nearest first) fill each tier's
        remaining limit and carry ``inherited_from``. The caller's
        project_path is deliberately not applied to ancestor rows. A failure
        here leaves the project's own recall intact.
        """
        tiers = [
            t for t in ("decisions", "learnings", "notebooks") if include is None or t in include
        ]
        db = self.database
        if db is None:
            return
        try:
            ancestors = await db.get_project_ancestors(project_name)
            if not isinstance(ancestors, list) or not ancestors or not tiers:
                return
            extra: dict[str, Any] = {"exclude_project_paths": excluded} if excluded else {}
            for ancestor in ancestors:
                needy = [t for t in tiers if len(result[t]) < limit]
                if not needy:
                    break
                got = await db.recall_project(
                    project_name=ancestor,
                    include=needy,
                    limit=limit,
                    days=days,
                    project_path=None,
                    **extra,
                )
                for tier in needy:
                    room = limit - len(result[tier])
                    result[tier].extend(
                        {**row, "inherited_from": ancestor} for row in got.get(tier, [])[:room]
                    )
            result["ancestors"] = ancestors
            result["counts"] = {k: len(result[k]) for k in result["counts"]}
        except Exception as e:
            debug_logger.warning(f"Ancestor recall skipped for '{project_name}': {e}")

    async def _project_view(self, name: str) -> dict[str, Any]:
        db = self.database
        assert db is not None  # callers check before building the view
        project = await db.get_project(name)
        return {
            "status": "success",
            "project_name": name,
            "parent_project_name": project["parent_name"] if project else None,
            "description": project["description"] if project else None,
            "ancestors": await db.get_project_ancestors(name),
            "children": await db.list_project_children(name),
        }

    async def session_set_project_parent(
        self,
        project_name: str,
        parent_project_name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Set (or clear, with parent_project_name=None) a project's parent (issue #244).

        Rejects empty names, self-parenting and cycles; writes nothing on
        rejection. The parent need not exist yet. Returns project_name,
        parent_project_name, ancestors and children.
        """
        name = project_name.strip() if isinstance(project_name, str) else ""
        if not name:
            return {"status": "error", "message": "project_name is required and must be non-empty"}
        parent: str | None = None
        if parent_project_name is not None:
            parent = parent_project_name.strip() if isinstance(parent_project_name, str) else ""
            if not parent:
                return {
                    "status": "error",
                    "message": "parent_project_name must be non-empty (omit to clear it)",
                }
            if parent == name:
                return {"status": "error", "message": "a project cannot be its own parent"}
        if not self.database:
            return {"status": "error", "message": "No database configured"}
        try:
            # One lock around check + write, so two concurrent calls cannot each
            # pass the ancestor check and then store a cycle between them.
            lock = self.__dict__.setdefault("_project_parent_lock", asyncio.Lock())
            async with lock:
                if parent is not None:
                    chain = await self.database.get_project_ancestors(parent)
                    if name in chain:
                        return {
                            "status": "error",
                            "message": (
                                f"cycle: {name!r} is already an ancestor of {parent!r} "
                                f"({' -> '.join([parent, *chain])})"
                            ),
                        }
                await self.database.set_project_parent(name, parent, description)
            return await self._project_view(name)
        except Exception as e:
            debug_logger.error(f"Error in session_set_project_parent: {e}")
            return {"status": "error", "message": f"Failed to set project parent: {e}"}

    async def session_get_project(self, project_name: str) -> dict[str, Any]:
        """Return a project's parent, description, ancestors and children (issue #244)."""
        name = project_name.strip() if isinstance(project_name, str) else ""
        if not name:
            return {"status": "error", "message": "project_name is required and must be non-empty"}
        if not self.database:
            return {"status": "error", "message": "No database configured"}
        try:
            return await self._project_view(name)
        except Exception as e:
            debug_logger.error(f"Error in session_get_project: {e}")
            return {"status": "error", "message": f"Failed to get project: {e}"}

    @staticmethod
    def _parse_transfer_ts(value: str | None, label: str) -> datetime | None:
        """ISO timestamp -> aware datetime (naive input is taken as UTC)."""
        if value is None:
            return None
        try:
            parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"{label} {value!r} is not an ISO-8601 timestamp") from None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)

    @staticmethod
    def _clean_transfer_ids(value: list[str] | None, label: str) -> list[str] | None:
        if value is None:
            return None
        if not isinstance(value, list) or not all(isinstance(i, str) and i.strip() for i in value):
            raise ValueError(f"{label} must be a list of non-empty strings")
        return list(dict.fromkeys(i.strip() for i in value)) or None

    def _validate_transfer_args(
        self,
        target_project_name: str,
        target_project_path: str | None,
        from_project_name: str | None,
        from_project_path: str | None,
        max_entries: int,
    ) -> tuple[str, str | None, str | None, str | None]:
        """Normalised (target_name, target_path, from_name, from_path); raises ValueError."""
        if not isinstance(target_project_name, str) or not target_project_name.strip():
            raise ValueError("target_project_name is required and must be non-empty")
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or not 1 <= max_entries <= MAX_TRANSFER_ENTRIES
        ):
            raise ValueError(f"max_entries must be an integer 1..{MAX_TRANSFER_ENTRIES}")
        paths: list[str | None] = []
        for label, raw in (
            ("target_project_path", target_project_path),
            ("from_project_path", from_project_path),
        ):
            usable = None if raw is None else usable_project_path(raw)
            if raw is not None and usable is None:
                raise ValueError(f"{label} {raw!r} is not an absolute path")
            paths.append(usable)
        from_name = from_project_name.strip() if from_project_name else None
        if from_project_path is not None and not from_name:
            raise ValueError("from_project_path requires from_project_name")
        return target_project_name.strip(), paths[0], from_name, paths[1]

    async def session_transfer_entries(
        self,
        target_project_name: str,
        target_project_path: str | None = None,
        decision_ids: list[str] | None = None,
        learning_ids: list[str] | None = None,
        notebook_session_ids: list[str] | None = None,
        session_id: str | None = None,
        from_project_name: str | None = None,
        from_project_path: str | None = None,
        since: str | None = None,
        until: str | None = None,
        dry_run: bool = True,
        max_entries: int = DEFAULT_TRANSFER_ENTRIES,
    ) -> dict[str, Any]:
        """Move decisions, learnings and notebooks to another project scope (issue #244).

        Selectors combine (union, deduplicated): decision_ids, learning_ids,
        notebook_session_ids, session_id (re-homes the whole session) and
        from_project_name (+ from_project_path, since, until). dry_run defaults
        to True and writes nothing. Returns dry_run, counts, entries, warnings.
        """
        try:
            target_name, target_path, from_name, from_path = self._validate_transfer_args(
                target_project_name,
                target_project_path,
                from_project_name,
                from_project_path,
                max_entries,
            )
            d_ids = self._clean_transfer_ids(decision_ids, "decision_ids")
            l_ids = self._clean_transfer_ids(learning_ids, "learning_ids")
            n_ids = self._clean_transfer_ids(notebook_session_ids, "notebook_session_ids")
            sid = session_id.strip() if isinstance(session_id, str) and session_id.strip() else None
            since_dt = self._parse_transfer_ts(since, "since")
            until_dt = self._parse_transfer_ts(until, "until")
            if (since_dt or until_dt) and not from_name:
                raise ValueError("since/until require from_project_name")
            if not (d_ids or l_ids or n_ids or sid or from_name):
                raise ValueError(
                    "at least one selector is required: decision_ids, learning_ids, "
                    "notebook_session_ids, session_id or from_project_name"
                )
        except ValueError as e:
            return {"status": "error", "dry_run": dry_run, "message": str(e)}

        if not self.database:
            return {"status": "error", "dry_run": dry_run, "message": "No database configured"}

        try:
            result = await self.database.transfer_entries(
                target_project_name=target_name,
                target_project_path=target_path,
                decision_ids=d_ids,
                learning_ids=l_ids,
                notebook_session_ids=n_ids,
                session_id=sid,
                from_project_name=from_name,
                from_project_path=from_path,
                since=since_dt,
                until=until_dt,
                dry_run=dry_run,
                max_entries=max_entries,
            )
        except ValueError as e:
            return {"status": "error", "dry_run": dry_run, "message": str(e)}
        except Exception as e:
            debug_logger.error(f"Error in session_transfer_entries: {e}")
            return {"status": "error", "dry_run": dry_run, "message": f"Transfer failed: {e}"}

        if not result["dry_run"]:
            # Re-homed sessions: keep cached copies in step with the DB row so
            # a later write cannot persist the stale project scope back.
            for entry in result["entries"]:
                cached = self.session_cache.get(entry["id"]) if entry["kind"] == "session" else None
                if cached is not None:
                    cached.project_name = target_name
                    if target_path:
                        cached.project_path = target_path

        warnings = [f"{kind} not found: {ids}" for kind, ids in result.pop("not_found").items()]
        if not result["entries"]:
            warnings.append("no entries matched the selectors")
        return {"status": "success", **result, "warnings": warnings}

    async def session_get_learning(self, learning_id: str) -> dict[str, Any]:
        """Fetch one project learning by id (Issue #207).

        Returns the session_recall learning shape plus project_path,
        promoted_to_universal, supersedes and superseded_by. A non-empty
        superseded_by means the entry is retired.
        """
        if not learning_id or not learning_id.strip():
            return {"status": "error", "message": "learning_id is required"}
        if not self.database:
            return {"status": "error", "message": "No database configured"}

        try:
            row = await self.database.get_project_learning(learning_id)
        except Exception as e:
            debug_logger.error(f"Error in session_get_learning: {e}")
            return {
                "status": "error",
                "learning_id": learning_id,
                "message": f"Failed to fetch learning: {str(e)}",
            }

        if row is None:
            return {
                "status": "error",
                "learning_id": learning_id,
                "message": f"Learning '{learning_id}' not found",
            }

        # Convert datetimes explicitly so PostgreSQL and SQLite match.
        for key in ("created_at", "last_used", "retired_at"):
            if row.get(key) is not None and hasattr(row[key], "isoformat"):
                row[key] = row[key].isoformat()

        keys = (
            "id",
            "category",
            "trigger_context",
            "learning_content",
            "summary",
            "project_name",
            "project_path",
            "source_session_id",
            "success_count",
            "failure_count",
            "created_at",
            "last_used",
            "promoted_to_universal",
            "supersedes",
            "superseded_by",
            "retired_at",
            "retired_reason",
        )
        return {"status": "success", "learning": {k: row.get(k) for k in keys}}

    async def _retire_row(
        self,
        tool: str,
        id_key: str,
        row_id: str,
        reason: str | None,
        unretire: bool,
        setter_name: str,
    ) -> dict[str, Any]:
        """Shared retire/un-retire flow for learnings and decisions (Issue #150)."""
        if not row_id or not row_id.strip():
            return {"status": "error", "message": f"{id_key} is required"}
        if not self.database:
            return {"status": "error", "message": "No database configured"}
        try:
            found = await getattr(self.database, setter_name)(row_id, not unretire, reason)
        except Exception as e:
            debug_logger.error(f"Error in {tool}: {e}")
            return {"status": "error", id_key: row_id, "message": f"{tool} failed: {e}"}
        if not found:
            return {"status": "error", id_key: row_id, "message": f"'{row_id}' not found"}
        return {
            "status": "success",
            id_key: row_id,
            "retired": not unretire,
            "message": "Entry restored" if unretire else "Entry retired",
        }

    async def _update_row(
        self,
        tool: str,
        id_key: str,
        row_id: str,
        fields: dict[str, Any],
        updater_name: str,
        summary: str | None = None,
    ) -> dict[str, Any]:
        """Shared in-place edit flow for learnings and decisions (Issue #150).

        summary (Issue #86): None leaves it unchanged, a blank string clears it
        to NULL, anything else is normalised (over the limit -> error, no write).
        """
        if not row_id or not row_id.strip():
            return {"status": "error", "message": f"{id_key} is required"}
        if not self.database:
            return {"status": "error", "message": "No database configured"}
        fields = {k: v for k, v in fields.items() if v is not None}
        if summary is not None:
            try:
                fields["summary"] = normalize_summary(summary)
            except ValueError as e:
                return {"status": "error", "message": str(e)}
        if not fields:
            return {"status": "error", "message": "Nothing to update: pass at least one field"}
        for name, value in fields.items():
            if isinstance(value, str) and not value.strip() and name != "trigger_context":
                return {"status": "error", "message": f"{name} must not be empty"}
        try:
            updated = await getattr(self.database, updater_name)(row_id, **fields)
        except Exception as e:
            debug_logger.error(f"Error in {tool}: {e}")
            return {"status": "error", id_key: row_id, "message": f"{tool} failed: {e}"}
        if not updated:
            return {"status": "error", id_key: row_id, "message": f"'{row_id}' not found"}
        return {
            "status": "success",
            id_key: row_id,
            "updated_fields": sorted(fields),
            "message": "Entry updated successfully",
        }

    async def session_retire_learning(
        self, learning_id: str, reason: str | None = None, unretire: bool = False
    ) -> dict[str, Any]:
        """Retire a learning without a successor (or restore it with unretire=True)."""
        return await self._retire_row(
            "session_retire_learning",
            "learning_id",
            learning_id,
            reason,
            unretire,
            "set_learning_retired",
        )

    async def session_retire_decision(
        self, decision_id: str, reason: str | None = None, unretire: bool = False
    ) -> dict[str, Any]:
        """Retire a decision without a successor (or restore it with unretire=True)."""
        return await self._retire_row(
            "session_retire_decision",
            "decision_id",
            decision_id,
            reason,
            unretire,
            "set_decision_retired",
        )

    async def session_update_learning(
        self,
        learning_id: str,
        learning_content: str | None = None,
        trigger_context: str | None = None,
        category: str | None = None,
        summary: str | None = None,
    ) -> dict[str, Any]:
        """Edit a learning in place. Only content fields are editable."""
        if category is not None:
            try:
                category = LearningCategory(category).value
            except ValueError:
                allowed = [c.value for c in LearningCategory]
                return {"status": "error", "message": f"Invalid category; use one of {allowed}"}
        if learning_content is not None:
            _reject_tool_result_envelope(
                "session_update_learning", "learning_content", learning_content
            )
        return await self._update_row(
            "session_update_learning",
            "learning_id",
            learning_id,
            {
                "learning_content": learning_content,
                "trigger_context": trigger_context,
                "category": category,
            },
            "update_project_learning",
            summary=summary,
        )

    async def session_update_decision(
        self,
        decision_id: str,
        decision: str | None = None,
        rationale: str | None = None,
        category: str | None = None,
        impact_level: str | None = None,
        summary: str | None = None,
    ) -> dict[str, Any]:
        """Edit a decision in place. `decision` maps to the stored description."""
        if impact_level is not None:
            try:
                impact_level = ImpactLevel(impact_level).value
            except ValueError:
                allowed = [i.value for i in ImpactLevel]
                return {"status": "error", "message": f"Invalid impact_level; use one of {allowed}"}
        if decision is not None:
            _reject_tool_result_envelope("session_update_decision", "decision", decision)
        result = await self._update_row(
            "session_update_decision",
            "decision_id",
            decision_id,
            {
                "description": decision,
                "rationale": rationale,
                "category": category,
                "impact_level": impact_level,
            },
            "update_decision",
            summary=summary,
        )
        if result.get("status") == "success":
            self._sync_cached_decision(
                decision_id,
                decision,
                rationale,
                impact_level,
                summary_set=summary is not None,
                summary=normalize_summary(summary) if summary is not None else None,
            )
        return result

    def _sync_cached_decision(
        self,
        decision_id: str,
        description: str | None,
        rationale: str | None,
        impact_level: str | None,
        *,
        summary_set: bool = False,
        summary: str | None = None,
    ) -> None:
        """Mirror an in-place decision edit onto the cached Decision.

        The persist sweep re-upserts cached decisions (description, rationale,
        context, supersedes all overwrite on conflict), so a stale cached copy
        would revert the edit. `category` is not a model attribute and is not
        in the upsert's update set, so the sweep cannot clobber it.
        """
        for session_id, session in self.session_cache.items():
            for cached in session.decisions:
                if cached.decision_id != decision_id:
                    continue
                if description is not None:
                    cached.description = description
                if rationale is not None:
                    cached.rationale = rationale
                if impact_level is not None:
                    cached.impact_level = ImpactLevel(impact_level)
                if summary_set:
                    cached.summary = summary
                self.mark_dirty(session_id)
                return

    # ===== KNOWLEDGE SYSTEM =====

    async def session_log_learning(
        self,
        category: str,
        learning_content: str,
        trigger_context: str | None = None,
        project_path: str | None = None,
        session_id: str | None = None,
        session_name: str | None = None,
        project_name: str | None = None,
        supersedes: str | None = None,
        allow_unbound: bool = False,
        summary: str | None = None,
    ) -> LearningResult:
        """
        Log a project-specific learning (pattern, fix, preference).

        Args:
            category: Learning category - error_fix, pattern, preference,
                workflow
            learning_content: The actual knowledge/solution
            trigger_context: When to apply this learning
            project_path: Project scope for the learning row (uses current if
                not specified). Preserved for back-compat; does not control
                session binding.
            session_id: Explicit session to bind learning to.
            session_name: Named session to bind learning to.
            project_name: Project whose most-recent active session to use.
            allow_unbound: If True, fall back to legacy unbound session
                (deprecated).

        Pass at least one of session_id, session_name, or project_name, or
        set allow_unbound=True to opt into the legacy fallback.

        Returns:
            LearningResult with saved learning
        """
        _reject_tool_result_envelope("session_log_learning", "learning_content", learning_content)
        reject_toolu_id_only("session_log_learning", "learning_content", learning_content)
        summary = normalize_summary(summary)  # #86: raises before any write
        import uuid

        learning_id = f"learn_{uuid.uuid4().hex[:12]}"

        # Resolve session context
        # When the caller provides an explicit session identifier, use the
        # resolver to locate/create the session.  When allow_unbound=True with
        # no explicit identifier, skip the resolver and use _current_session_id
        # directly as the FK candidate — the FK validation block below will
        # check whether it actually exists in the DB and null it out if not.
        resolved_ctx: ResolvedSessionContext | None = None
        resolved_session_id: str | None = None

        # No explicit session identifier and not opting into the legacy
        # unbound fallback: try to derive a project_name from project_path
        # before giving up. This is safe here in a way it is NOT for the
        # legacy _get_or_create_current_session_id path (which PR #48
        # deliberately left deriving from the SERVER's own cwd, since that
        # path has no other data to go on) because project_path is data the
        # CALLER supplied about their own cwd. Guard against a relative
        # project_path too: derive_project_name() resolves relative paths
        # against the SERVER's cwd, which under the systemd deployment is
        # this checkout -- deriving from a relative path would misattribute
        # every caller's row to "session-intelligence", the exact bug #48/#49
        # fixed. A derived UNBOUND result is discarded rather than used, to
        # avoid recreating the invisible-rows bug #48 fixed.
        if (
            not (session_id or session_name or project_name)
            and not allow_unbound
            and project_path
            and project_path != UNKNOWN_PROJECT_PATH
            and Path(project_path).is_absolute()
        ):
            derived_name = derive_project_name(project_path)
            if derived_name != UNBOUND:
                project_name = derived_name

        if session_id or session_name or project_name:
            resolved_ctx = await self._resolve_session_context(
                session_id=session_id,
                session_name=session_name,
                project_name=project_name,
                allow_unbound=allow_unbound,
                project_path=project_path,
                require_unique_for="session_log_learning",
                # #23: learnings carry their own project_name, so an explicit
                # one overrides the session's instead of raising (#282).
                enforce_name_match=False,
            )
            resolved_session_id = resolved_ctx.session_id
            # Persist newly-created session to DB if needed
            if resolved_session_id:
                cached = self.session_cache.get(resolved_session_id)
                if cached and self.database:
                    try:
                        # Issue #82: bump before persisting (see session_log_decision).
                        self.mark_dirty(resolved_session_id)  # #190: heartbeat mutates the cache
                        cached.last_seen_at = datetime.now(UTC)
                        await self.database.save_session(cached.model_dump(mode="python"))
                    except Exception:
                        pass  # Best-effort
        elif allow_unbound:
            # Legacy path: no identifier given; use whatever current session
            # exists (may be None). FK validation below handles the validity
            # check without raising.
            resolved_session_id = self._current_session_id
        else:
            raise SessionContextRequiredError(
                "session_log_learning requires at least one of: "
                "session_id, session_name, project_name. "
                "(Pass allow_unbound=True to opt into the legacy '_unbound_' fallback.)"
            )

        # Caller-supplied project_name takes priority; otherwise use the
        # resolved session's project_name.
        effective_project_name: str | None = project_name or (
            resolved_ctx.project_name if resolved_ctx else None
        )

        # project_path: caller-supplied wins only when absolute (issue #153;
        # a relative path resolves against the server's cwd, not the
        # caller's), then resolved session, then the _unknown_ sentinel.
        effective_project = (
            usable_project_path(project_path)
            or (resolved_ctx.project_path if resolved_ctx else None)
            or UNKNOWN_PROJECT_PATH
        )

        source_session = resolved_session_id

        debug_logger.info(f"Logging learning: {category} for {effective_project}")

        # Issue #87: supersedes is intentionally NOT validated against
        # existing IDs (and there is no cycle guard: IDs are generated fresh
        # at insert, so pointers always point backward in time, making
        # cycles structurally impossible). A rejection here would surface as
        # {"status": "error"} wrapped in an HTTP 200 (in-band error), so a
        # false rejection is silent data loss -- see issue #96. A dangling
        # pointer is accepted and simply never retires anything.
        learning = ProjectLearning(
            id=learning_id,
            project_path=effective_project,
            category=LearningCategory(category),
            trigger_context=trigger_context,
            learning_content=learning_content,
            source_session_id=source_session,
            created_at=datetime.now(UTC).isoformat(),
            supersedes=supersedes,
            summary=summary,
        )

        # Persist to database
        status = "pending_save"
        message = f"Learning logged for {category}."
        warnings: list[dict[str, Any]] = list(resolved_ctx.warnings) if resolved_ctx else []
        if self.database:
            warnings += await self._near_duplicate_warnings(
                "learning",
                effective_project_name,
                learning_content,
                supersedes,
                category.value if hasattr(category, "value") else category,
            )
            try:
                # Validate source_session_id exists before FK insert
                sid = None
                if source_session:
                    existing = await self.database.get_session(source_session)
                    sid = source_session if existing else None

                await self.database.save_project_learning(
                    learning_id=learning_id,
                    project_path=effective_project,
                    project_name=effective_project_name,
                    category=(category.value if hasattr(category, "value") else category),
                    learning_content=learning_content,
                    trigger_context=trigger_context,
                    source_session_id=sid,
                    supersedes=supersedes,
                    summary=summary,
                )
                status = "saved"
                message = f"Learning saved to database for {category}."
            except Exception as e:
                debug_logger.error(f"Error saving learning to database: {e}")
                message += f" Database save failed: {e}"

        return LearningResult(
            id=learning_id,
            status=status,
            message=message,
            learning=learning,
            warnings=warnings,
            project_path_source=path_source(effective_project, usable_project_path(project_path)),
        )

    @staticmethod
    def _learning_matches(lr: dict[str, Any], error_text: str) -> bool:
        """Text-match predicate; NULL trigger_context is present-as-None (issue #158)."""
        hay = (lr.get("learning_content") or "") + (lr.get("trigger_context") or "")
        return error_text.lower() in hay.lower()

    @staticmethod
    def _compact_learning(lr: dict[str, Any]) -> dict[str, Any]:
        """Reduce a project_learnings row to the fields find_solution returns."""
        keys = (
            "id",
            "category",
            "learning_content",
            "trigger_context",
            "project_name",
            "project_path",
        )
        item = {k: lr.get(k) for k in keys}
        if lr.get("summary"):
            item["summary"] = lr["summary"]
        return item

    async def session_find_solution(
        self,
        error_text: str,
        error_category: str | None = None,
        include_universal: bool = True,
        project_path: str | None = None,
        project_name: str | None = None,
        include_ancestors: bool = True,
    ) -> SolutionSearchResult:
        """
        Find solutions for an error from project and universal knowledge.

        Args:
            error_text: The error message/pattern to search for
            error_category: Optional category hint (compile, runtime, config,
                dependency)
            include_universal: Whether to include universal solutions
            project_path: Project scope for solutions
            project_name: Project name used to find ancestor projects; derived
                from a usable project_path when omitted (never from the server cwd)
            include_ancestors: Also match learnings from ancestor projects,
                tagged ``inherited_from``. error_solutions are path-keyed with
                no project name, so ancestors do not apply to them.

        Returns:
            SolutionSearchResult with matching solutions
        """
        debug_logger.info(f"Finding solutions for error: {error_text[:100]}...")

        # A caller-supplied scope is honoured only when it is usable here. A relative
        # path resolves against the SERVER's cwd, and the sentinel is the marker for
        # "project unknown" rather than a project -- honouring either would answer a
        # different question than the caller asked (issue #156). Returning nothing
        # beats silently re-scoping: see session_query_notebooks for the same call.
        if project_path is not None and usable_project_path(project_path) is None:
            debug_logger.warning(
                f"session_find_solution: project_path {project_path!r} is not "
                "usable (relative path or unknown sentinel); returning no "
                "results instead of querying unscoped"
            )
            # issue #164: flag degraded so this isn't read as a genuine miss.
            return SolutionSearchResult(
                error_text=error_text,
                total_found=0,
                solutions=[],
                project_specific_count=0,
                universal_count=0,
                degraded=True,
                degraded_reason=(
                    f"unusable project_path {project_path!r} "
                    "(relative or unknown sentinel); not queried"
                ),
            )
        effective_project = project_path or str(self.claude_sessions_path.parent)

        if not self.database:
            return SolutionSearchResult(
                error_text=error_text,
                total_found=0,
                solutions=[],
                project_specific_count=0,
                universal_count=0,
                degraded=True,
                degraded_reason="no database configured",
            )

        try:
            # Query error_solutions table
            raw_solutions = await self.database.find_error_solutions(
                error_text=error_text,
                project_path=effective_project,
                include_universal=include_universal,
            )

            # Convert datetime fields and build ErrorSolution objects
            solutions = []
            skipped_malformed = 0
            for s in raw_solutions:
                for key in ("created_at", "last_used"):
                    if s.get(key) and hasattr(s[key], "isoformat"):
                        s[key] = s[key].isoformat()
                try:
                    solutions.append(ErrorSolution(**s))
                except Exception:
                    skipped_malformed += 1  # Skip malformed records (reported, #164)

            # Also query project_learnings for matching content. This is wrapped in its
            # own try/except (issue #158) so a failure here can't discard the `solutions`
            # list already built above from the unrelated error_solutions query.
            own_name = project_name
            if not own_name and project_path is not None:
                derived = derive_project_name(project_path)
                own_name = derived if derived != UNBOUND else None
            if own_name == UNBOUND:
                own_name = None

            own_learnings: list[dict[str, Any]] = []
            inherited: list[dict[str, Any]] = []
            ancestors: list[str] = []
            reasons = []
            try:
                rows = await self.database.query_project_learnings(
                    project_path=effective_project,
                    category=error_category,
                    exclude_superseded=True,
                    project_name=own_name,
                    text_match=error_text,
                )
                own_learnings = [
                    self._compact_learning(lr)
                    for lr in rows
                    if self._learning_matches(lr, error_text)
                ]
            except Exception as e:
                debug_logger.error(f"Error matching project_learnings: {e}")
                reasons.append(f"project_learnings query failed: {type(e).__name__}: {e}"[:300])

            if include_ancestors and own_name:
                try:
                    found = await self.database.get_project_ancestors(own_name)
                    ancestors = (
                        [a for a in found if isinstance(a, str)] if isinstance(found, list) else []
                    )
                    seen = {lr["id"] for lr in own_learnings}
                    for ancestor in ancestors:
                        arows = await self.database.query_project_learnings(
                            project_path=None,
                            project_name=ancestor,
                            category=error_category,
                            exclude_superseded=True,
                            text_match=error_text,
                        )
                        for lr in arows:
                            if lr.get("id") in seen or not self._learning_matches(lr, error_text):
                                continue
                            seen.add(lr.get("id"))
                            item = self._compact_learning(lr)
                            item["inherited_from"] = ancestor
                            inherited.append(item)
                except Exception as e:
                    debug_logger.error(f"Error resolving ancestor learnings: {e}")
                    reasons.append(f"ancestor lookup failed: {type(e).__name__}: {e}"[:300])

            matching_count = len(own_learnings)
            project_count = sum(1 for s in solutions if s.project_path == effective_project)
            total = len(solutions) + matching_count + len(inherited)

            # issue #164: partial failures keep their results but are flagged.
            if skipped_malformed:
                reasons.append(f"skipped {skipped_malformed} malformed error_solutions record(s)")

            return SolutionSearchResult(
                error_text=error_text,
                total_found=total,
                solutions=solutions,
                learnings=own_learnings + inherited,
                project_specific_count=project_count + matching_count,
                inherited_count=len(inherited),
                ancestors=ancestors,
                universal_count=total - project_count - matching_count - len(inherited),
                degraded=bool(reasons),
                degraded_reason="; ".join(reasons) or None,
            )
        except Exception as e:
            debug_logger.error(f"Error finding solutions: {e}")
            # issue #164: stay degraded rather than raising, but flag it so callers
            # can tell a failed search from one that genuinely matched nothing.
            return SolutionSearchResult(
                error_text=error_text,
                total_found=0,
                solutions=[],
                project_specific_count=0,
                universal_count=0,
                degraded=True,
                degraded_reason=f"{type(e).__name__}: {e}"[:300],
            )

    async def session_update_solution_outcome(
        self,
        solution_id: str,
        success: bool,
    ) -> SolutionResult:
        """
        Update success/failure count for a solution.

        Args:
            solution_id: ID of the solution to update
            success: Whether the solution worked

        Returns:
            SolutionResult with updated status
        """
        debug_logger.info(
            f"Updating solution outcome: {solution_id} -> {'success' if success else 'failure'}"
        )

        status = "pending_update"
        message = "Solution outcome recorded."
        if self.database:
            try:
                await self.database.update_solution_outcome(
                    solution_id=solution_id,
                    success=success,
                )
                status = "updated"
                message = f"Solution outcome updated: {'success' if success else 'failure'}."
            except Exception as e:
                debug_logger.error(f"Error updating solution outcome: {e}")
                message += f" Database update failed: {e}"

        return SolutionResult(
            id=solution_id,
            status=status,
            message=message,
        )

    # ===== AGENT SYSTEM METHODS =====
    # These methods manage cross-session agent identity, decisions,
    # learnings, and notebooks. Agents persist globally (not session-scoped)
    # to accumulate knowledge over time.

    async def agent_register(
        self,
        agent_name: str,
        agent_type: str,
        display_name: str | None = None,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
        capabilities: list[str] | None = None,
    ) -> AgentRegistrationResult:
        """
        Register or update an agent in the global agent registry.

        Creates a new agent if one doesn't exist with this name, otherwise
        updates the existing agent's metadata and marks it as active.

        Args:
            agent_name: Unique agent name (e.g., "focused-quality-resolver")
            agent_type: Agent type category (e.g., "meta", "domain",
                "specialized")
            display_name: Human-readable display name
            description: Agent description and purpose
            metadata: Additional metadata dict
            capabilities: List of agent capabilities

        Returns:
            AgentRegistrationResult with status 'created', 'updated', or
                'error'
        """
        # Raises AgentNotFoundError in strict mode; None in lenient/off
        validated = self._agent_validator.validate(agent_name)
        if validated is not None:
            # Frontmatter is canonical; caller args are advisory hints
            if agent_type and agent_type != validated.agent_type:
                debug_logger.warning(
                    f"agent_register: caller passed agent_type={agent_type!r} but "
                    f"{agent_name!r} lives in {validated.agent_type!r} dir; using filesystem value"
                )
            agent_type = validated.agent_type
            if not description:
                description = validated.description
            if not display_name:
                display_name = validated.raw_frontmatter.get("display_name") or agent_name

        if not self.database:
            debug_logger.warning("agent_register called without database")
            return AgentRegistrationResult(
                agent_id="",
                name=agent_name,
                status="error",
                message=("Database not available for agent registration"),
            )

        try:
            # Check if agent already exists by name
            existing_agent = await self.database.get_agent_by_name(agent_name)

            now = datetime.now(UTC)

            if existing_agent:
                # Update existing agent
                agent_id = existing_agent["id"]
                agent_data = {
                    "id": agent_id,
                    "name": agent_name,
                    "agent_type": agent_type,
                    "display_name": (display_name or existing_agent.get("display_name")),
                    "description": (description or existing_agent.get("description")),
                    "metadata": (metadata or existing_agent.get("metadata", {})),
                    "capabilities": (capabilities or existing_agent.get("capabilities", [])),
                    "first_seen_at": (existing_agent.get("first_seen_at", now)),
                    "last_active_at": now,
                    "total_executions": (existing_agent.get("total_executions", 0)),
                    "total_decisions": (existing_agent.get("total_decisions", 0)),
                    "total_learnings": (existing_agent.get("total_learnings", 0)),
                    "total_notebooks": (existing_agent.get("total_notebooks", 0)),
                    "is_active": True,
                }
                await self.database.save_agent(agent_data)
                debug_logger.info(f"Updated existing agent: {agent_name} ({agent_id})")
                return AgentRegistrationResult(
                    agent_id=agent_id,
                    name=agent_name,
                    status="updated",
                    message=f"Agent '{agent_name}' updated successfully",
                )
            else:
                # Create new agent
                agent_id = str(uuid.uuid4())
                agent_data = {
                    "id": agent_id,
                    "name": agent_name,
                    "agent_type": agent_type,
                    "display_name": display_name,
                    "description": description,
                    "metadata": metadata or {},
                    "capabilities": capabilities or [],
                    "first_seen_at": now,
                    "last_active_at": now,
                    "total_executions": 0,
                    "total_decisions": 0,
                    "total_learnings": 0,
                    "total_notebooks": 0,
                    "is_active": True,
                }
                await self.database.save_agent(agent_data)
                debug_logger.info(f"Created new agent: {agent_name} ({agent_id})")
                return AgentRegistrationResult(
                    agent_id=agent_id,
                    name=agent_name,
                    status="created",
                    message=f"Agent '{agent_name}' created successfully",
                )

        except Exception as e:
            debug_logger.error(f"Error registering agent {agent_name}: {e}")
            return AgentRegistrationResult(
                agent_id="",
                name=agent_name,
                status="error",
                message=f"Failed to register agent: {str(e)}",
            )

    async def agent_get_info(self, agent_name: str) -> Agent | None:
        """
        Get agent information by name or UUID.

        Automatically detects whether the identifier is a UUID or a name
        and queries accordingly.

        Args:
            agent_name: Agent name (e.g., "focused-quality-resolver") or
                UUID

        Returns:
            Agent model if found, None otherwise
        """
        if not self.database:
            debug_logger.warning("agent_get_info called without database")
            return None

        try:
            # Detect if identifier is a UUID (contains hyphens and matches
            # UUID format)
            is_uuid = False
            try:
                uuid.UUID(agent_name)
                is_uuid = True
            except ValueError:
                is_uuid = False

            if is_uuid:
                agent_data = await self.database.get_agent(agent_name)
            else:
                agent_data = await self.database.get_agent_by_name(agent_name)

            if not agent_data:
                debug_logger.info(f"Agent not found: {agent_name}")
                return None

            # Convert timestamps to ISO strings if they're datetime objects
            first_seen = agent_data.get("first_seen_at")
            if first_seen and hasattr(first_seen, "isoformat"):
                first_seen = first_seen.isoformat()

            last_active = agent_data.get("last_active_at")
            if last_active and hasattr(last_active, "isoformat"):
                last_active = last_active.isoformat()

            # Ensure metadata and capabilities are correct types
            metadata = agent_data.get("metadata", {})
            if isinstance(metadata, str):
                import json

                metadata = json.loads(metadata)

            capabilities = agent_data.get("capabilities", [])
            if isinstance(capabilities, str):
                import json

                capabilities = json.loads(capabilities)

            # Convert to Agent model
            return Agent(
                id=agent_data["id"],
                name=agent_data["name"],
                agent_type=agent_data["agent_type"],
                display_name=agent_data.get("display_name"),
                description=agent_data.get("description"),
                metadata=metadata,
                capabilities=capabilities,
                first_seen_at=first_seen,
                last_active_at=last_active,
                total_executions=agent_data.get("total_executions", 0),
                total_decisions=agent_data.get("total_decisions", 0),
                total_learnings=agent_data.get("total_learnings", 0),
                total_notebooks=agent_data.get("total_notebooks", 0),
                is_active=agent_data.get("is_active", True),
            )

        except Exception as e:
            debug_logger.error(f"Error getting agent {agent_name}: {e}")
            return None

    async def agent_log_decision(
        self,
        agent_name: str,
        decision_type: str,
        context: str,
        decision: str,
        reasoning: str | None = None,
        alternatives: list[str] | None = None,
        confidence: float = 0.8,
        tags: list[str] | None = None,
    ) -> AgentDecisionResult:
        """
        Log a decision made by an agent.

        Creates a decision record associated with the agent and updates
        the agent's total_decisions counter.

        Args:
            agent_name: Name of the agent making the decision
            decision_type: Category of decision (e.g., "architecture",
                "implementation", "pattern")
            context: The situation/context that led to this decision
            decision: The actual decision made
            reasoning: Explanation of why this decision was made
            alternatives: Alternative options that were considered
            confidence: Confidence level (0.0-1.0)
            tags: Tags for categorization and search

        Returns:
            AgentDecisionResult with decision_id and status
        """
        _reject_tool_result_envelope("agent_log_decision", "decision", decision)
        self._agent_validator.validate(agent_name)  # raises AgentNotFoundError in strict mode

        if not self.database:
            debug_logger.warning("agent_log_decision called without database")
            return AgentDecisionResult(
                decision_id="",
                agent_id="",
                status="error",
                message="Database not available for logging decision",
            )

        try:
            # Look up agent by name
            agent_data = await self.database.get_agent_by_name(agent_name)
            if not agent_data:
                return AgentDecisionResult(
                    decision_id="",
                    agent_id="",
                    status="error",
                    message=(f"Agent '{agent_name}' not found. Register the agent first."),
                )

            agent_id = agent_data["id"]
            decision_id = str(uuid.uuid4())
            now = datetime.now(UTC)

            # Build decision data for database
            decision_data = {
                "id": decision_id,
                "agent_id": agent_id,
                "timestamp": now,
                "description": decision,
                "rationale": reasoning,
                "category": decision_type,
                "impact_level": "medium",  # Default
                "context": {
                    "situation": context,
                    "alternatives": alternatives or [],
                },
                "artifacts": tags or [],
                "source_session_id": self._current_session_id,
                "source_project_path": (
                    str(self.claude_sessions_path.parent) if self.use_filesystem else None
                ),
            }

            await self.database.save_agent_decision(decision_data)

            # Update agent stats
            await self.database.update_agent_stats(agent_id, "decisions")

            debug_logger.info(f"Logged decision {decision_id} for agent {agent_name}")
            return AgentDecisionResult(
                decision_id=decision_id,
                agent_id=agent_id,
                status="success",
                message=(f"Decision logged successfully for agent '{agent_name}'"),
            )

        except Exception as e:
            debug_logger.error(f"Error logging decision for {agent_name}: {e}")
            return AgentDecisionResult(
                decision_id="",
                agent_id="",
                status="error",
                message=f"Failed to log decision: {str(e)}",
            )

    async def agent_query_decisions(
        self,
        agent_name: str,
        decision_type: str | None = None,
        tags: list[str] | None = None,
        limit: int = 20,
    ) -> list[AgentDecision]:
        """
        Query decisions made by an agent.

        Args:
            agent_name: Name of the agent to query
            decision_type: Filter by decision type/category
            tags: Filter by tags (not yet implemented in DB layer)
            limit: Maximum number of results

        Returns:
            List of AgentDecision models
        """
        if not self.database:
            debug_logger.warning("agent_query_decisions called without database")
            return []

        try:
            # Look up agent by name
            agent_data = await self.database.get_agent_by_name(agent_name)
            if not agent_data:
                debug_logger.info(f"Agent '{agent_name}' not found for decision query")
                return []

            agent_id = agent_data["id"]

            # Query decisions
            decision_rows = await self.database.query_agent_decisions(
                agent_id=agent_id,
                category=decision_type,
                limit=limit,
            )

            # Convert to AgentDecision models
            decisions = []
            for row in decision_rows:
                # Parse context - may be JSON string from PostgreSQL
                context_raw = row.get("context", {})
                if isinstance(context_raw, str):
                    try:
                        context_data = json.loads(context_raw)
                    except (json.JSONDecodeError, TypeError):
                        context_data = {"situation": context_raw}
                else:
                    context_data = context_raw if isinstance(context_raw, dict) else {}

                # Parse artifacts - may be JSON string from PostgreSQL
                artifacts_raw = row.get("artifacts", [])
                if isinstance(artifacts_raw, str):
                    try:
                        artifacts = json.loads(artifacts_raw)
                    except (json.JSONDecodeError, TypeError):
                        artifacts = []
                else:
                    artifacts = artifacts_raw if isinstance(artifacts_raw, list) else []

                # Convert datetime to ISO string if needed
                created_at = row.get("timestamp")
                if hasattr(created_at, "isoformat"):
                    created_at = created_at.isoformat()
                updated_at = row.get("outcome_updated_at")
                if hasattr(updated_at, "isoformat"):
                    updated_at = updated_at.isoformat()

                decisions.append(
                    AgentDecision(
                        id=row["id"],
                        agent_id=row["agent_id"],
                        decision_type=row.get("category", "unknown"),
                        context=(
                            context_data.get("situation", "")
                            if isinstance(context_data, dict)
                            else str(context_data)
                        ),
                        decision=row.get("description", ""),
                        reasoning=row.get("rationale"),
                        alternatives=(
                            context_data.get("alternatives", [])
                            if isinstance(context_data, dict)
                            else []
                        ),
                        confidence=0.8,  # Default, not in current schema
                        outcome=row.get("outcome"),
                        outcome_success=None,  # Would parse outcome
                        tags=artifacts,
                        created_at=created_at,
                        updated_at=updated_at,
                    )
                )

            return decisions

        except Exception as e:
            debug_logger.error(f"Error querying decisions for {agent_name}: {e}")
            return []

    async def agent_update_decision_outcome(
        self,
        decision_id: str,
        outcome: str,
        success: bool,
    ) -> dict[str, Any]:
        """
        Update the outcome of a decision.

        Args:
            decision_id: ID of the decision to update
            outcome: Description of the outcome
            success: Whether the decision led to a successful outcome

        Returns:
            Dict with status and message
        """
        if not self.database:
            debug_logger.warning("agent_update_decision_outcome called without database")
            return {"status": "error", "message": "Database not available"}

        try:
            notes = f"Success: {success}"
            await self.database.update_agent_decision_outcome(decision_id, outcome, notes)
            debug_logger.info(f"Updated decision outcome: {decision_id}")
            return {
                "status": "success",
                "decision_id": decision_id,
                "outcome": outcome,
                "success": success,
            }

        except Exception as e:
            debug_logger.error(f"Error updating decision outcome {decision_id}: {e}")
            return {"status": "error", "message": str(e)}

    async def agent_log_learning(
        self,
        agent_name: str,
        learning_type: str,
        title: str,
        content: str,
        source_context: str | None = None,
        applicability: list[str] | None = None,
        confidence: float = 0.8,
        tags: list[str] | None = None,
    ) -> AgentLearningResult:
        """
        Log a learning/knowledge item for an agent.

        Creates a learning record that captures patterns, techniques,
        anti-patterns, or preferences discovered by the agent.

        Args:
            agent_name: Name of the agent
            learning_type: Type of learning (e.g., "pattern", "anti-pattern",
                "technique", "preference")
            title: Short title for the learning
            content: Detailed content of the learning
            source_context: Context where this learning was discovered
            applicability: List of contexts where this learning applies
            confidence: Confidence level (0.0-1.0)
            tags: Tags for categorization and search

        Returns:
            AgentLearningResult with learning_id and status
        """
        _reject_tool_result_envelope("agent_log_learning", "content", content)
        self._agent_validator.validate(agent_name)  # raises AgentNotFoundError in strict mode

        if not self.database:
            debug_logger.warning("agent_log_learning called without database")
            return AgentLearningResult(
                learning_id="",
                agent_id="",
                status="error",
                message="Database not available for logging learning",
            )

        try:
            # Look up agent by name
            agent_data = await self.database.get_agent_by_name(agent_name)
            if not agent_data:
                return AgentLearningResult(
                    learning_id="",
                    agent_id="",
                    status="error",
                    message=(f"Agent '{agent_name}' not found. Register the agent first."),
                )

            agent_id = agent_data["id"]
            learning_id = str(uuid.uuid4())
            now = datetime.now(UTC)

            # Build learning data for database
            learning_data = {
                "id": learning_id,
                "agent_id": agent_id,
                "category": learning_type,
                "trigger_context": source_context,
                "learning_content": f"# {title}\n\n{content}",
                "applies_to": {
                    "contexts": applicability or [],
                    "tags": tags or [],
                    "confidence": confidence,
                },
                "success_count": 1,
                "failure_count": 0,
                "source_session_id": self._current_session_id,
                "source_project_path": (
                    str(self.claude_sessions_path.parent) if self.use_filesystem else None
                ),
                "created_at": now,
                "updated_at": now,
            }

            await self.database.save_agent_learning(learning_data)

            # Update agent stats
            await self.database.update_agent_stats(agent_id, "learnings")

            debug_logger.info(f"Logged learning {learning_id} for agent {agent_name}")
            return AgentLearningResult(
                learning_id=learning_id,
                agent_id=agent_id,
                status="success",
                message=(f"Learning logged successfully for agent '{agent_name}'"),
            )

        except Exception as e:
            debug_logger.error(f"Error logging learning for {agent_name}: {e}")
            return AgentLearningResult(
                learning_id="",
                agent_id="",
                status="error",
                message=f"Failed to log learning: {str(e)}",
            )

    async def agent_query_learnings(
        self,
        agent_name: str,
        learning_type: str | None = None,
        tags: list[str] | None = None,
        limit: int = 20,
    ) -> list[AgentLearning]:
        """
        Query learnings for an agent.

        Args:
            agent_name: Name of the agent to query
            learning_type: Filter by learning type/category
            tags: Filter by tags (not yet implemented in DB layer)
            limit: Maximum number of results

        Returns:
            List of AgentLearning models
        """
        if not self.database:
            debug_logger.warning("agent_query_learnings called without database")
            return []

        try:
            # Look up agent by name
            agent_data = await self.database.get_agent_by_name(agent_name)
            if not agent_data:
                debug_logger.info(f"Agent '{agent_name}' not found for learning query")
                return []

            agent_id = agent_data["id"]

            # Query learnings
            learning_rows = await self.database.query_agent_learnings(
                agent_id=agent_id,
                category=learning_type,
                limit=limit,
            )

            # Convert to AgentLearning models
            learnings = []
            for row in learning_rows:
                # Parse applies_to - may be JSON string from PostgreSQL
                applies_to_raw = row.get("applies_to", {})
                if isinstance(applies_to_raw, str):
                    try:
                        applies_to = json.loads(applies_to_raw)
                    except (json.JSONDecodeError, TypeError):
                        applies_to = {}
                else:
                    applies_to = applies_to_raw if isinstance(applies_to_raw, dict) else {}

                content = row.get("learning_content", "")

                # Parse title from content if it starts with "# "
                title = "Untitled"
                if content.startswith("# "):
                    lines = content.split("\n", 1)
                    title = lines[0][2:].strip()
                    content = lines[1].strip() if len(lines) > 1 else ""

                # Calculate success rate
                success_count = row.get("success_count", 1)
                failure_count = row.get("failure_count", 0)
                total = success_count + failure_count
                success_rate = success_count / total if total > 0 else 0.0

                # Convert datetime to ISO string if needed
                created_at = row.get("created_at")
                if hasattr(created_at, "isoformat"):
                    created_at = created_at.isoformat()
                updated_at = row.get("updated_at")
                if hasattr(updated_at, "isoformat"):
                    updated_at = updated_at.isoformat()

                learnings.append(
                    AgentLearning(
                        id=row["id"],
                        agent_id=row["agent_id"],
                        learning_type=row.get("category", "unknown"),
                        title=title,
                        content=content,
                        source_context=row.get("trigger_context"),
                        applicability=(
                            applies_to.get("contexts", []) if isinstance(applies_to, dict) else []
                        ),
                        confidence=(
                            applies_to.get("confidence", 0.8)
                            if isinstance(applies_to, dict)
                            else 0.8
                        ),
                        times_applied=success_count + failure_count,
                        success_rate=success_rate,
                        tags=(applies_to.get("tags", []) if isinstance(applies_to, dict) else []),
                        created_at=created_at,
                        updated_at=updated_at,
                    )
                )

            return learnings

        except Exception as e:
            debug_logger.error(f"Error querying learnings for {agent_name}: {e}")
            return []

    async def agent_update_learning_outcome(
        self,
        learning_id: str,
        times_applied_increment: int = 1,
        new_success_rate: float | None = None,
    ) -> dict[str, Any]:
        """
        Update the application stats for a learning.

        Args:
            learning_id: ID of the learning to update
            times_applied_increment: How many times to increment application
                count (default 1)
            new_success_rate: If provided, indicates success (True) or failure
                (False) via the sign - positive for success, use simpler bool

        Returns:
            Dict with status and message
        """
        if not self.database:
            debug_logger.warning("agent_update_learning_outcome called without database")
            return {"status": "error", "message": "Database not available"}

        try:
            # Determine success based on new_success_rate
            # If new_success_rate is provided and > 0.5, consider success
            success = new_success_rate is None or (
                new_success_rate is not None and new_success_rate > 0.5
            )

            # Apply updates for each increment
            for _ in range(times_applied_increment):
                await self.database.update_agent_learning_outcome(learning_id, success)

            debug_logger.info(
                f"Updated learning outcome: {learning_id}, increments: {times_applied_increment}"
            )
            return {
                "status": "success",
                "learning_id": learning_id,
                "times_applied_increment": times_applied_increment,
                "success": success,
            }

        except Exception as e:
            debug_logger.error(f"Error updating learning outcome {learning_id}: {e}")
            return {"status": "error", "message": str(e)}

    async def agent_create_notebook(
        self,
        agent_name: str,
        title: str,
        content: str,
        summary: str | None = None,
        notebook_type: str = "execution",
        context: dict[str, Any] | None = None,
        decisions_referenced: list[str] | None = None,
        learnings_referenced: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> AgentNotebookResult:
        """
        Create a notebook for an agent.

        Notebooks are narrative documents that capture agent execution
        summaries, research findings, or accumulated learnings.

        Args:
            agent_name: Name of the agent
            title: Notebook title
            content: Markdown content of the notebook
            summary: Short summary of the notebook
            notebook_type: Type of notebook (e.g., "execution", "research",
                "learning")
            context: Additional context dict
            decisions_referenced: List of decision IDs referenced
            learnings_referenced: List of learning IDs referenced
            tags: Tags for categorization and search

        Returns:
            AgentNotebookResult with notebook_id and status
        """
        _reject_tool_result_envelope("agent_create_notebook", "content", content)
        self._agent_validator.validate(agent_name)  # raises AgentNotFoundError in strict mode

        if not self.database:
            debug_logger.warning("agent_create_notebook called without database")
            return AgentNotebookResult(
                notebook_id="",
                agent_id="",
                title=title,
                status="error",
                message=("Database not available for creating notebook"),
            )

        try:
            # Look up agent by name
            agent_data = await self.database.get_agent_by_name(agent_name)
            if not agent_data:
                return AgentNotebookResult(
                    notebook_id="",
                    agent_id="",
                    title=title,
                    status="error",
                    message=(f"Agent '{agent_name}' not found. Register the agent first."),
                )

            agent_id = agent_data["id"]
            notebook_id = str(uuid.uuid4())
            now = datetime.now(UTC)

            # Build notebook data for database
            notebook_data = {
                "id": notebook_id,
                "agent_id": agent_id,
                "title": title,
                "summary_markdown": content,
                "notebook_type": notebook_type,
                "tags": tags or [],
                "key_insights": [],  # Could extract from content
                "related_sessions": (
                    [self._current_session_id] if self._current_session_id else []
                ),
                "decisions_referenced": decisions_referenced or [],
                "learnings_referenced": learnings_referenced or [],
                "created_at": now,
                "updated_at": now,
            }

            await self.database.save_agent_notebook(notebook_data)

            # Update agent stats
            await self.database.update_agent_stats(agent_id, "notebooks")

            debug_logger.info(f"Created notebook {notebook_id} for agent {agent_name}")
            return AgentNotebookResult(
                notebook_id=notebook_id,
                agent_id=agent_id,
                title=title,
                status="success",
                message=(f"Notebook '{title}' created successfully for agent '{agent_name}'"),
            )

        except Exception as e:
            debug_logger.error(f"Error creating notebook for {agent_name}: {e}")
            return AgentNotebookResult(
                notebook_id="",
                agent_id="",
                title=title,
                status="error",
                message=f"Failed to create notebook: {str(e)}",
            )

    async def agent_query_notebooks(
        self,
        agent_name: str,
        notebook_type: str | None = None,
        tags: list[str] | None = None,
        limit: int = 10,
    ) -> list[AgentNotebook]:
        """
        Query notebooks for an agent.

        Args:
            agent_name: Name of the agent to query
            notebook_type: Filter by notebook type
            tags: Filter by tags (not yet implemented in DB layer)
            limit: Maximum number of results

        Returns:
            List of AgentNotebook models
        """
        if not self.database:
            debug_logger.warning("agent_query_notebooks called without database")
            return []

        try:
            # Look up agent by name
            agent_data = await self.database.get_agent_by_name(agent_name)
            if not agent_data:
                debug_logger.info(f"Agent '{agent_name}' not found for notebook query")
                return []

            agent_id = agent_data["id"]

            # Query notebooks
            notebook_rows = await self.database.query_agent_notebooks(
                agent_id=agent_id,
                notebook_type=notebook_type,
                limit=limit,
            )

            # Convert to AgentNotebook models
            notebooks = []
            for row in notebook_rows:
                notebooks.append(
                    AgentNotebook(
                        id=row["id"],
                        agent_id=row["agent_id"],
                        title=row.get("title", "Untitled"),
                        summary=None,  # Not stored separately
                        content=row.get("summary_markdown", ""),
                        notebook_type=row.get("notebook_type", "execution"),
                        context={},
                        decisions_referenced=[],  # Not in current schema
                        learnings_referenced=[],  # Not in current schema
                        tags=(row.get("tags", []) if isinstance(row.get("tags"), list) else []),
                        created_at=row.get("created_at"),
                        updated_at=row.get("updated_at"),
                    )
                )

            return notebooks

        except Exception as e:
            debug_logger.error(f"Error querying notebooks for {agent_name}: {e}")
            return []

    async def agent_search_all(
        self,
        agent_name: str,
        query: str,
        limit: int = 20,
    ) -> dict[str, Any]:
        """
        Search across decisions, learnings, and notebooks for an agent.

        Performs a simple text search across all agent content types.

        Args:
            agent_name: Name of the agent to search
            query: Search query string
            limit: Maximum results per content type

        Returns:
            Dict with 'decisions', 'learnings', and 'notebooks' lists
        """
        if not self.database:
            debug_logger.warning("agent_search_all called without database")
            return {
                "decisions": [],
                "learnings": [],
                "notebooks": [],
                "error": "Database not available",
            }

        try:
            # Look up agent by name
            agent_data = await self.database.get_agent_by_name(agent_name)
            if not agent_data:
                return {
                    "decisions": [],
                    "learnings": [],
                    "notebooks": [],
                    "error": f"Agent '{agent_name}' not found",
                }

            agent_id = agent_data["id"]
            query_lower = query.lower()

            # Query all content types and filter by search query
            # Note: This is simple in-memory filter; production uses FTS

            # Search decisions
            all_decisions = await self.database.query_agent_decisions(agent_id=agent_id, limit=100)
            matching_decisions = []
            for decision in all_decisions:
                desc = (decision.get("description") or "").lower()
                rationale = (decision.get("rationale") or "").lower()
                if query_lower in desc or query_lower in rationale:
                    matching_decisions.append(decision)
                    if len(matching_decisions) >= limit:
                        break

            # Search learnings
            all_learnings = await self.database.query_agent_learnings(agent_id=agent_id, limit=100)
            matching_learnings = []
            for learning in all_learnings:
                content = (learning.get("learning_content") or "").lower()
                trigger = (learning.get("trigger_context") or "").lower()
                if query_lower in content or query_lower in trigger:
                    matching_learnings.append(learning)
                    if len(matching_learnings) >= limit:
                        break

            # Search notebooks
            all_notebooks = await self.database.query_agent_notebooks(agent_id=agent_id, limit=100)
            matching_notebooks = []
            for notebook in all_notebooks:
                title = (notebook.get("title") or "").lower()
                content = (notebook.get("summary_markdown") or "").lower()
                if query_lower in title or query_lower in content:
                    matching_notebooks.append(notebook)
                    if len(matching_notebooks) >= limit:
                        break

            debug_logger.info(
                f"Search for '{query}' in agent {agent_name}: "
                f"{len(matching_decisions)} decisions, "
                f"{len(matching_learnings)} learnings, "
                f"{len(matching_notebooks)} notebooks"
            )

            return {
                "agent_name": agent_name,
                "agent_id": agent_id,
                "query": query,
                "decisions": matching_decisions,
                "learnings": matching_learnings,
                "notebooks": matching_notebooks,
                "total_matches": (
                    len(matching_decisions) + len(matching_learnings) + len(matching_notebooks)
                ),
            }

        except Exception as e:
            debug_logger.error(f"Error searching agent {agent_name}: {e}")
            return {
                "decisions": [],
                "learnings": [],
                "notebooks": [],
                "error": str(e),
            }

    async def session_agent_stats(
        self,
        time_window_hours: int = 168,
    ) -> dict[str, Any]:
        """
        Return per-agent-type usage statistics over a configurable time window.

        Args:
            time_window_hours: Lookback window in hours (default 168 = 7 days)

        Returns:
            Dict with window_hours, total_sessions_scanned, and agent_stats list
        """
        if not self.database:
            debug_logger.warning("session_agent_stats called without database")
            return {
                "window_hours": time_window_hours,
                "total_sessions_scanned": 0,
                "agent_stats": [],
                "error": "Database not available",
            }

        try:
            stats_result = await self.database.get_agent_stats(time_window_hours)

            # get_agent_stats returns {"total_sessions_scanned": int, "agents": list}.
            # total_sessions_scanned is now reported independently of whether any
            # agent_execution rows exist in the window (previously it was embedded
            # as a per-row sentinel and silently collapsed to 0 whenever the
            # agents list was empty).
            total_sessions = stats_result.get("total_sessions_scanned", 0)
            raw = stats_result.get("agents", [])

            # Compute success_rate for each agent-type entry. Issue #171:
            # get_agent_stats() already excludes 'indeterminate' executions
            # from invocations/successes/failures (mirroring 'abandoned'), so
            # success_rate here is naturally over the same reduced
            # denominator; the indeterminate count is passed through
            # unchanged so a reader can see how many were excluded. When
            # invocations is 0 (e.g. every execution in the window was
            # indeterminate), success_rate falls back to 0.0 -- the
            # pre-existing zero-guard, unchanged by this issue.
            agent_stats = []
            for entry in raw:
                invocations = entry["invocations"]
                successes = entry["successes"]
                stat = {
                    "agent_type": entry["agent_type"],
                    "invocations": invocations,
                    "successes": successes,
                    "failures": entry["failures"],
                    "indeterminate": entry.get("indeterminate", 0),
                    "in_progress": entry.get("in_progress", 0),
                    "success_rate": round(successes / invocations, 2) if invocations else 0.0,
                    "avg_duration_ms": entry["avg_duration_ms"],
                    "last_used": entry["last_used"],
                }
                agent_stats.append(stat)

            debug_logger.info(
                f"session_agent_stats: window={time_window_hours}h, "
                f"sessions={total_sessions}, agent_types={len(agent_stats)}"
            )

            return {
                "window_hours": time_window_hours,
                "total_sessions_scanned": total_sessions,
                "agent_stats": agent_stats,
            }

        except Exception as e:
            debug_logger.error(f"Error in session_agent_stats: {e}")
            return {
                "window_hours": time_window_hours,
                "total_sessions_scanned": 0,
                "agent_stats": [],
                "error": str(e),
            }
