"""
HTTP Server for Session-Intelligence MCP.

Provides both MCP protocol and direct REST API access for LLMs/scripts.

## REST API (Non-MCP, direct curl/HTTP access)

- GET /health                          - Server health and connection status
- GET /api/sessions                    - List sessions (?limit=N for pagination)
- GET /api/sessions/{session_id}       - Get specific session details
- POST /tools/agent_query_learnings    - Query agent learnings with text search
- POST /tools/query_project_learnings  - Query project learnings with text search
- POST /tools/session_find_solution    - Cross-agent solution search
- POST /tools/session_log_learning     - Log learning directly to database

## MCP Protocol (JSON-RPC 2.0)

- POST /mcp                            - MCP JSON-RPC requests (requires MCP-Session-Id)
- GET /mcp                             - SSE stream for server-to-client notifications

## Quick curl examples

    # Health check
    curl http://127.0.0.1:4002/health

    # List recent sessions
    curl http://127.0.0.1:4002/api/sessions?limit=10

    # Query agent learnings
    curl -X POST http://127.0.0.1:4002/tools/agent_query_learnings \\
      -H "Content-Type: application/json" \\
      -d '{"agent_name": "my-agent", "query": "patterns", "limit": 5}'
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from core.session_engine import (
    InvalidEntryContentError,
    SessionIntelligenceEngine,
    reject_toolu_id_only,
    usable_project_path,
)
from lean_mcp_interface import LeanMCPInterface
from models.session_models import normalize_summary
from persistence import DatabaseConfig, create_database, sanitize_dsn
from transport.mcp_session_manager import MCPSessionManager
from transport.mcp_session_pruner import MCPSessionPruner
from transport.persist_sweep import PendingBatch, collect_session, write_pending
from transport.persist_tracker import PersistDigestTracker
from transport.security import (
    LocalhostOnlyMiddleware,
    SecurityConfig,
    get_origin_validation_middleware,
    validate_api_key,
)
from transport.session_reaper import SessionReaper
from transport.stall_monitor import StallMonitor
from utils.token_limiter import apply_token_limits


class DataclassJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles dataclasses and common non-serializable types."""

    def default(self, obj: Any) -> Any:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return dataclasses.asdict(obj)
        if hasattr(obj, "model_dump"):  # Pydantic v2
            return obj.model_dump()
        if hasattr(obj, "dict"):  # Pydantic v1
            return obj.dict()
        if isinstance(obj, datetime):
            return obj.isoformat()
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        return super().default(obj)


logger = logging.getLogger(__name__)


def _now() -> float:
    """Monotonic clock for the persist sweep's periodic full walk (patchable in tests)."""
    return time.monotonic()


def _full_walk_interval_s() -> float:
    """SESSION_PERSIST_FULL_WALK_INTERVAL_S (default 60): max age of the last full walk."""
    try:
        return float(os.environ.get("SESSION_PERSIST_FULL_WALK_INTERVAL_S", "60"))
    except ValueError:
        return 60.0


class NotificationManager:
    """Manages server-to-client notifications via SSE."""

    def __init__(self) -> None:
        self._subscribers: dict[str, asyncio.Queue[dict[str, Any]]] = {}

    async def subscribe(
        self, mcp_session_id: str, idle_timeout: float = 300.0
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Subscribe to notifications for an MCP session."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[mcp_session_id] = queue

        try:
            while True:
                try:
                    notification = await asyncio.wait_for(queue.get(), timeout=idle_timeout)
                    yield notification
                except TimeoutError:
                    break
        finally:
            self._subscribers.pop(mcp_session_id, None)

    async def notify(self, mcp_session_id: str, event_type: str, data: dict[str, Any]) -> None:
        """Send notification to a specific MCP session."""
        if mcp_session_id in self._subscribers:
            await self._subscribers[mcp_session_id].put(
                {
                    "type": event_type,
                    "data": data,
                    "timestamp": datetime.now().isoformat(),
                }
            )

    async def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        """Broadcast notification to all connected sessions."""
        notification = {
            "type": event_type,
            "data": data,
            "timestamp": datetime.now().isoformat(),
        }
        for queue in list(self._subscribers.values()):
            await queue.put(notification)

    def get_subscriber_count(self) -> int:
        """Get count of active subscribers."""
        return len(self._subscribers)


class HTTPSessionIntelligenceServer:
    """HTTP server for Session Intelligence MCP with cross-session state sharing."""

    MCP_PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4002,
        repository_path: str = ".",
        db_config: DatabaseConfig | None = None,
        security_config: SecurityConfig | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.repository_path = repository_path
        self.security_config = security_config or SecurityConfig()

        # Database configuration - PostgreSQL only
        # Default location: ~/.claude/session-intelligence/ (global, cross-project)
        self.db_config = db_config or DatabaseConfig.load()

        # PostgreSQL DSN for logging (sanitized)
        self.db_path = (
            self.db_config.postgresql_dsn or "postgresql://localhost/session_intelligence"
        )

        self.database: Any | None = None
        self.session_engine: SessionIntelligenceEngine | None = None
        self.lean_interface: LeanMCPInterface | None = None
        self.mcp_session_manager: MCPSessionManager | None = None
        self.mcp_session_pruner: MCPSessionPruner | None = None
        self.session_reaper: SessionReaper | None = None
        self.notification_manager: NotificationManager | None = None

        # Change detection for _persist_sessions_to_database (issue #67): skips
        # re-upserting cache entries whose payload has not changed since the
        # last successful write.
        self.persist_tracker = PersistDigestTracker()

        # Issue #174: stall evidence (loop lag, sync tools, slow requests/DB, pool).
        # PostgreSQL exposes an asyncpg pool as ``_pool``; other backends yield None.
        self.stall_monitor = StallMonitor(
            pool_getter=lambda: getattr(self.database, "_pool", None),
            extra_stats=self._stall_extra_stats,
        )

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncGenerator[None, None]:
        """Application lifespan manager."""
        logger.info(f"Starting HTTP server on {self.host}:{self.port}")
        logger.info("Database backend: postgresql")
        logger.info(f"Database: {sanitize_dsn(self.db_path)}")

        # Create and initialize database using factory
        self.database = create_database(config=self.db_config)
        await self.database.initialize()

        self.session_engine = SessionIntelligenceEngine(
            repository_path=self.repository_path,
            use_filesystem=False,  # HTTP transport uses database, not local filesystem
            database=self.database,  # Pass database for persistence
        )

        # Issue #69: sweep stale 'active' sessions to 'abandoned' once per process
        # start, BEFORE checking for a resumable session below. Without this,
        # get_active_session_for_project's staleness guard only hides old rows
        # from reads -- they never leave status='active' in the DB.
        reaped_count = await self.database.reap_abandoned_sessions()
        if reaped_count:
            logger.info(f"Reaped {reaped_count} abandoned session(s) (status: active -> abandoned)")

        # Issue #70: sweep stale 'running' agent_executions to 'abandoned', same
        # rationale as reap_abandoned_sessions above -- catches executions whose
        # stop event never arrived (crash, restart, killed agent) and that
        # reconcile-on-finalize (session_engine._finalize_session) could not
        # reach because their session was never explicitly finalized either.
        reaped_executions_count = await self.database.reap_stale_executions()
        if reaped_executions_count:
            logger.info(
                f"Reaped {reaped_executions_count} stale agent execution(s) "
                "(status: running -> abandoned)"
            )

        # Session continuity: Check for active session for this project
        active_session = await self.database.get_active_session_for_project(self.repository_path)
        if active_session:
            logger.info(
                f"Resuming active session: {active_session['id']} for {self.repository_path}"
            )
            # Load session into engine cache for continuity
            from models.session_models import Session

            try:
                session = Session.model_validate(active_session)
                self.session_engine.session_cache[session.id] = session
                self.session_engine._current_session_id = session.id
            except Exception as e:
                logger.warning(f"Could not restore session from database: {e}")
        else:
            logger.info(
                f"No active session found for {self.repository_path}, will create new on demand"
            )

        self.lean_interface = LeanMCPInterface(self.session_engine)
        self.mcp_session_manager = MCPSessionManager(
            self.database, db_timer=self.stall_monitor.timed_db
        )
        self.notification_manager = NotificationManager()

        # Issue #174: mcp_sessions grows by one row per hook initialize; prune
        # once now (startup) and then periodically. Never raises.
        self.mcp_session_pruner = MCPSessionPruner(self.database, self.mcp_session_manager)
        await self.mcp_session_pruner.prune_once()

        app.state.database = self.database
        app.state.session_engine = self.session_engine
        app.state.lean_interface = self.lean_interface
        app.state.mcp_session_manager = self.mcp_session_manager
        app.state.notification_manager = self.notification_manager

        self.stall_monitor.start()
        self.mcp_session_pruner.start()
        # Issue #283: repeat the startup session sweep for the server's lifetime.
        self.session_reaper = SessionReaper(self.database)
        self.session_reaper.start()
        logger.info("Session Intelligence HTTP server ready")

        yield

        logger.info("Shutting down HTTP server")
        await self.session_reaper.stop()
        await self.mcp_session_pruner.stop()
        await self.stall_monitor.stop()
        await self._persist_full_walk_at_shutdown(app)
        await self.mcp_session_manager.drain_pending_saves(timeout=5.0)
        await self.database.close()

    async def _persist_full_walk_at_shutdown(self, app: FastAPI, timeout: float = 10.0) -> None:
        """Backstop: flush any unmarked mutation before the DB closes (issue #190)."""
        request = SimpleNamespace(app=app)
        try:
            await asyncio.wait_for(
                self._persist_sessions_to_database(
                    request,  # type: ignore[arg-type]
                    tool="shutdown",
                    mode="full_shutdown",
                ),
                timeout=timeout,
            )
        except TimeoutError:
            logger.warning(f"Shutdown full-walk persist timed out after {timeout}s")
        except Exception:
            logger.warning("Shutdown full-walk persist failed", exc_info=True)

    def create_app(self) -> FastAPI:
        """Create the FastAPI application with MCP endpoints."""
        app = FastAPI(
            title="Session Intelligence MCP Server",
            description="""HTTP transport for Session Intelligence MCP with REST API access.

## REST API (curl/HTTP access without MCP protocol)

LLMs and scripts can access these endpoints directly:

- `GET /health` - Server health check
- `GET /api/sessions` - List sessions (add `?limit=N`)
- `GET /api/sessions/{id}` - Get session by ID
- `POST /tools/agent_query_learnings` - Query agent learnings with text search
- `POST /tools/query_project_learnings` - Query project learnings with text search
- `POST /tools/session_find_solution` - Cross-agent solution search
- `POST /tools/session_log_learning` - Log learning directly (no MCP session needed)

## MCP Protocol (JSON-RPC 2.0)

- `POST /mcp` - MCP JSON-RPC requests (requires MCP-Session-Id header)
- `GET /mcp` - SSE stream for notifications

## Example curl commands

```bash
# Health check
curl http://127.0.0.1:4002/health

# List sessions
curl http://127.0.0.1:4002/api/sessions?limit=10

# Query learnings
curl -X POST http://127.0.0.1:4002/tools/agent_query_learnings \\
  -H "Content-Type: application/json" \\
  -d '{"agent_name": "my-agent", "query": "error handling", "limit": 5}'
```
""",
            version="1.0.0",
            lifespan=self.lifespan,
        )

        if self.security_config.localhost_only:
            app.add_middleware(LocalhostOnlyMiddleware)

        app.add_middleware(get_origin_validation_middleware(self.security_config.allowed_origins))

        app.add_middleware(
            CORSMiddleware,
            allow_origins=self.security_config.allowed_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["MCP-Session-Id", "MCP-Protocol-Version"],
        )

        self._add_mcp_endpoints(app)
        self._add_health_endpoint(app)
        self._add_session_endpoints(app)
        self._add_tools_endpoints(app)

        return app

    def _add_mcp_endpoints(self, app: FastAPI) -> None:
        """Add MCP protocol endpoints."""

        @app.post("/mcp")
        async def handle_mcp_post(
            request: Request,
            mcp_session_id: str | None = Header(None, alias="MCP-Session-Id"),
            x_api_key: str | None = Header(None, alias="X-API-Key"),
        ) -> JSONResponse:
            """Track the request as in-flight (issue #174), then handle it."""
            kind, tool = await self._describe_mcp_request(request)
            with self.stall_monitor.track_request(kind, tool):
                return await process_mcp_post(request, mcp_session_id, x_api_key)

        async def process_mcp_post(
            request: Request,
            mcp_session_id: str | None,
            x_api_key: str | None,
        ) -> JSONResponse:
            """Handle MCP JSON-RPC 2.0 requests."""
            if self.security_config.require_api_key and self.security_config.api_key:
                validate_api_key(x_api_key, self.security_config.api_key)

            try:
                body = await request.json()
            except json.JSONDecodeError:
                return JSONResponse(
                    status_code=400,
                    content={
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    },
                )

            method = body.get("method")
            params = body.get("params", {})
            req_id = body.get("id")

            mcp_manager = request.app.state.mcp_session_manager
            lean_interface = request.app.state.lean_interface

            if method == "initialize":
                # DB write is backgrounded (and timed) inside the manager (issue #174).
                new_session_id = await mcp_manager.create_mcp_session(
                    client_info=params.get("clientInfo")
                )
                response = JSONResponse(
                    content={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": self.MCP_PROTOCOL_VERSION,
                            "capabilities": {
                                "resources": {"subscribe": True, "listChanged": True},
                                "tools": {"listChanged": True},
                                "prompts": {"listChanged": True},
                            },
                            "serverInfo": {"name": "session-intelligence", "version": "1.0.0"},
                        },
                    }
                )
                response.headers["MCP-Session-Id"] = new_session_id
                response.headers["MCP-Protocol-Version"] = self.MCP_PROTOCOL_VERSION
                return response

            if not mcp_session_id:
                return JSONResponse(
                    status_code=400,
                    content={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32600, "message": "Missing MCP-Session-Id"},
                    },
                )

            if not await mcp_manager.get_or_adopt_session(mcp_session_id):
                return JSONResponse(
                    status_code=404,
                    content={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32600, "message": "Session not found"},
                    },
                )

            await mcp_manager.update_activity(mcp_session_id)

            try:
                result = await self._handle_mcp_method(
                    method, params, mcp_session_id, lean_interface, request
                )
                return JSONResponse(content={"jsonrpc": "2.0", "id": req_id, "result": result})
            except Exception as e:
                logger.exception(f"Error handling MCP method {method}")
                return JSONResponse(
                    status_code=500,
                    content={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32603, "message": str(e)},
                    },
                )

        @app.get("/mcp")
        async def handle_mcp_sse(
            request: Request,
            mcp_session_id: str | None = Header(None, alias="MCP-Session-Id"),
        ) -> StreamingResponse:
            """Server-Sent Events stream for notifications."""
            if not mcp_session_id:
                raise HTTPException(status_code=400, detail="Missing MCP-Session-Id")

            mcp_manager = request.app.state.mcp_session_manager
            notification_manager = request.app.state.notification_manager

            if not await mcp_manager.get_or_adopt_session(mcp_session_id):
                raise HTTPException(status_code=404, detail="Session not found")

            async def event_generator() -> AsyncGenerator[str, None]:
                try:
                    async for notification in notification_manager.subscribe(mcp_session_id):
                        event_id = str(uuid.uuid4())[:8]
                        data = json.dumps(notification)
                        yield f"id: {event_id}\ndata: {data}\n\n"
                except asyncio.CancelledError:
                    pass

            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )

    async def _handle_mcp_method(
        self,
        method: str,
        params: dict[str, Any],
        mcp_session_id: str,
        lean_interface: LeanMCPInterface,
        request: Request,
    ) -> dict[str, Any]:
        """Handle individual MCP methods."""
        if method == "resources/templates/list":
            return {
                "resourceTemplates": [
                    {
                        "uriTemplate": "notes://session/{date}",
                        "name": "session-notes",
                        "description": "Session notes by date",
                    },
                    {
                        "uriTemplate": "decisions://category/{category}",
                        "name": "decisions",
                        "description": "Decisions by category",
                    },
                    {
                        "uriTemplate": "metrics://branch/{branch}",
                        "name": "metrics",
                        "description": "Metrics by branch",
                    },
                    {
                        "uriTemplate": "context://session/{session_id}",
                        "name": "context",
                        "description": "Session context",
                    },
                ]
            }

        if method == "resources/list":
            return {"resources": []}

        if method == "resources/read":
            return await self._handle_resource_read(params, request)

        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": "discover_tools",
                        "description": (
                            "Discover session lifecycle, decision logging, agent tracking, "
                            "and learning tools (28 total). "
                            "USE WHEN: starting sessions, logging decisions, searching learnings"
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {"pattern": {"type": "string", "default": ""}},
                        },
                    },
                    {
                        "name": "get_tool_spec",
                        "description": (
                            "Get parameter schema for session/agent/learning tools. "
                            "USE WHEN: need exact parameters, debugging validation errors"
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {"tool_name": {"type": "string"}},
                            "required": ["tool_name"],
                        },
                    },
                    {
                        "name": "execute_tool",
                        "description": (
                            "Execute session management, agent tracking, or knowledge operations. "
                            "Returns domain-specific results for sessions, agents, and learnings"
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "tool_name": {"type": "string"},
                                "parameters": {"type": "object"},
                            },
                            "required": ["tool_name", "parameters"],
                        },
                    },
                    {
                        "name": "server_info",
                        "description": (
                            "Identify this server, its version, and where to find repository, "
                            "documentation, and support links. "
                            "USE WHEN: identifying this server, finding where to file bugs or "
                            "feature requests."
                        ),
                        "inputSchema": {
                            "type": "object",
                            "properties": {},
                        },
                    },
                ]
            }

        if method == "tools/call":
            return await self._handle_tool_call(params, mcp_session_id, lean_interface, request)

        if method == "notifications/initialized":
            return {}

        if method == "prompts/list":
            return {"prompts": []}

        if method == "prompts/get":
            return {"prompt": None}

        raise ValueError(f"Unknown method: {method}")

    async def _handle_resource_read(
        self, params: dict[str, Any], request: Request
    ) -> dict[str, Any]:
        """Handle resources/read request."""
        uri = params.get("uri", "")
        database = request.app.state.database

        if uri.startswith("notes://session/"):
            date = uri.replace("notes://session/", "")
            notes = await database.query_notes_by_date(date)
            return {
                "contents": [
                    {"uri": uri, "mimeType": "application/json", "text": json.dumps(notes)}
                ]
            }

        if uri.startswith("decisions://category/"):
            category = uri.replace("decisions://category/", "")
            decisions = await database.query_decisions_by_category(category)
            return {
                "contents": [
                    {"uri": uri, "mimeType": "application/json", "text": json.dumps(decisions)}
                ]
            }

        if uri.startswith("metrics://branch/"):
            branch = uri.replace("metrics://branch/", "")
            metrics = await database.query_metrics_by_branch(branch)
            return {
                "contents": [
                    {"uri": uri, "mimeType": "application/json", "text": json.dumps(metrics)}
                ]
            }

        if uri.startswith("context://session/"):
            session_id = uri.replace("context://session/", "")
            session = await database.get_session(session_id)
            return {
                "contents": [
                    {"uri": uri, "mimeType": "application/json", "text": json.dumps(session or {})}
                ]
            }

        return {"contents": []}

    @staticmethod
    async def _describe_mcp_request(request: Request) -> tuple[str, str | None]:
        """Return (kind, target tool) for in-flight tracking; never raises."""
        try:
            body = await request.json()
        except Exception:
            return "invalid", None
        if isinstance(body, list):
            return "batch", None
        if not isinstance(body, dict):
            return "invalid", None
        method = body.get("method")
        kind = method if isinstance(method, str) else "unknown"
        params = body.get("params")
        if kind != "tools/call" or not isinstance(params, dict):
            return kind, None
        name = params.get("name")
        arguments = params.get("arguments")
        if name == "execute_tool" and isinstance(arguments, dict):
            target = arguments.get("tool_name")
            if isinstance(target, str):
                return kind, target
        return kind, name if isinstance(name, str) else None

    def _stall_extra_stats(self) -> dict[str, Any]:
        """Extra stall_diagnostics keys: cache size and persist-sweep counters (#190)."""
        engine = getattr(self, "session_engine", None)
        return {
            "session_cache_size": len(engine.session_cache) if engine is not None else 0,
            "persist": dict(self._persist_counters()),
        }

    def _persist_counters(self) -> dict[str, Any]:
        """Persist-sweep counters (lazily created; exposed in stall_diagnostics)."""
        counters = self.__dict__.get("persist_metrics")
        if counters is None:
            counters = self.persist_metrics = {
                "calls": 0,
                "dirty_walks": 0,
                "skipped_clean": 0,
                "full_walk_first": 0,
                "full_walk_fallbacks": 0,
                "full_walk_periodic": 0,
                "full_walk_shutdown": 0,
                "last_full_walk": _now(),
                "full_walk_fallbacks_by_tool": {},
                "batch_failures": 0,
                "full_walk_done": False,
            }
        return counters

    def _choose_persist_mode(self, dirty: dict[str, int], tool: str | None) -> str:
        """Pick dirty / skip / full_first / full_periodic; bump its counter."""
        counters = self._persist_counters()
        if not counters["full_walk_done"]:
            counters["full_walk_first"] += 1
            return "full_first"
        # Backstop for mutations that bypass mark_dirty while another session is dirty.
        interval = _full_walk_interval_s()
        if _now() - counters["last_full_walk"] > interval:
            counters["full_walk_periodic"] += 1
            return "full_periodic"
        if not dirty:
            # #190: every cache mutation marks its session dirty, so an empty set
            # means nothing changed. The periodic walk above is the backstop for a
            # missed mark_dirty; full_walk_fallbacks stays 0 (kept for consumers).
            counters["skipped_clean"] += 1
            return "skip"
        counters["dirty_walks"] += 1
        return "dirty"

    async def _persist_sessions_to_database(
        self,
        request: Request,
        tool: str | None = None,
        stats: dict[str, Any] | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Persist changed sessions from engine cache to database.

        Saves session-level data AND related records (decisions, agent_executions).

        Only entities whose payload differs from the last successful write are
        sent to the database (issue #67). Without this, every session-modifying
        tool call re-upserted the entire cache, producing millions of no-op
        UPDATEs on ``agent_executions`` and keeping autovacuum continuously busy.

        Issue #190: normally only the sessions the engine marked dirty are
        walked; a sweep that finds nothing marked is skipped outright. The first
        sweep after startup and the periodic sweep walk the whole cache instead
        (backstop against a missed ``mark_dirty``); the digest filter applies in
        every walking mode. Changed
        entities are written in one transaction (see ``persist_sweep``).

        Returns (and fills ``stats`` if given) with the mode, counts and the
        walk/digest vs write timings, for the slow_db event.
        """
        database = request.app.state.database
        session_engine = request.app.state.session_engine
        tracker = self.persist_tracker
        cache = session_engine.session_cache
        stats = stats if stats is not None else {}
        self._persist_counters()["calls"] += 1

        dirty_fn = getattr(session_engine, "dirty_snapshot", None)
        dirty: dict[str, int] = dirty_fn() if callable(dirty_fn) else {}
        if mode is None:
            mode = self._choose_persist_mode(dirty, tool)
        else:  # forced full walk (shutdown)
            self._persist_counters()["full_walk_shutdown"] += 1

        if mode == "skip":  # nothing dirty: no walk, no digests, no writes (#190)
            tracker.retain(cache.keys())  # still bound the tracker to the live cache
            stats.update(
                persist_mode=mode,
                dirty_sessions=0,
                sessions_walked=0,
                entities_digested=0,
                entities_written=0,
                batch_fallback=False,
                walk_digest_ms=0.0,
                write_ms=0.0,
            )
            return stats

        started = time.perf_counter()
        if mode == "dirty":
            targets = [(sid, cache[sid]) for sid in dirty if sid in cache]
        else:
            targets = list(cache.items())  # snapshot: tools may mutate the cache while we await
        batch = PendingBatch()
        for session_id, session in targets:
            collect_session(tracker, session_id, session, batch)
        collected = time.perf_counter()

        outcome = await write_pending(database, tracker, batch)
        finished = time.perf_counter()

        failed = batch.failed_sessions | outcome.failed_sessions
        clear_fn = getattr(session_engine, "clear_dirty", None)
        if callable(clear_fn):
            for session_id, version in dirty.items():
                if session_id not in failed:
                    clear_fn(session_id, version)
        mark_fn = getattr(session_engine, "mark_dirty", None)
        if callable(mark_fn):
            for session_id in failed - dirty.keys():
                mark_fn(session_id)  # keep a failed write retryable in dirty mode
        if mode != "dirty":
            self._persist_counters()["full_walk_done"] = True
            self._persist_counters()["last_full_walk"] = _now()
        if outcome.batch_failed:
            self._persist_counters()["batch_failures"] += 1

        # Digests only shadow the cache; drop entries for sessions that have left
        # it so the tracker cannot grow without bound.
        tracker.retain(cache.keys())

        stats.update(
            persist_mode=mode,
            dirty_sessions=len(dirty),
            sessions_walked=len(targets),
            entities_digested=batch.digested,
            entities_written=outcome.written,
            batch_fallback=outcome.batch_failed,
            walk_digest_ms=round((collected - started) * 1000.0, 1),
            write_ms=round((finished - collected) * 1000.0, 1),
        )
        logger.debug(f"Persist pass: {stats}")
        return stats

    async def _ensure_sessions_loaded_from_database(self, request: Request) -> None:
        """Load active sessions from database into engine cache if cache is empty.

        This ensures session-modifying tools (like session_log_decision) can find
        sessions even across HTTP requests where the engine cache was cleared.
        """
        session_engine = request.app.state.session_engine
        database = request.app.state.database

        # If cache already has sessions, no need to load
        if session_engine.session_cache:
            logger.debug(
                f"Session cache has {len(session_engine.session_cache)} sessions, skipping DB load"
            )
            return

        # Get project path from engine
        project_path = str(session_engine.claude_sessions_path.parent)
        logger.debug(f"Loading active sessions for project: {project_path}")

        try:
            # Query for active sessions in this project
            session_data = await database.get_active_session_for_project(project_path)
            if not session_data:
                logger.debug("No active sessions found in database")
                return

            # Reconstruction lives on the engine (_hydrate_session) so this
            # transport and the notebook read paths cannot drift apart. The
            # copy that used to live here rebuilt Decision.artifacts without
            # the isinstance/json.loads guard and so silently mangled them on
            # SQLite, where the column is TEXT (issue #103).
            session_id = session_data["id"]
            session = await session_engine._hydrate_session(session_id)
            if session is None:
                logger.warning(f"Could not reconstruct session {session_id} from database")
                return

            session_engine._current_session_id = session_id
            logger.info(
                f"Loaded session {session_id} from database with {len(session.decisions)} decisions"
            )

        except Exception as e:
            logger.error(f"Failed to load sessions from database: {e}")

    async def _handle_tool_call(
        self,
        params: dict[str, Any],
        mcp_session_id: str,
        lean_interface: LeanMCPInterface,
        request: Request,
    ) -> dict[str, Any]:
        """Handle tools/call request."""
        tool_name = params.get("name")
        arguments = params.get("arguments", {})
        tool_registry = lean_interface.tool_registry

        if tool_name == "discover_tools":
            pattern = arguments.get("pattern", "")
            tools = [
                {"name": n, "description": i["description"]}
                for n, i in tool_registry.items()
                if not pattern or pattern.lower() in n.lower()
            ]
            result = {
                "available_tools": tools,
                "total_tools": len(tool_registry),
                "filtered_count": len(tools),
            }

        elif tool_name == "get_tool_spec":
            target = arguments.get("tool_name")
            if target not in tool_registry:
                result = {
                    "error": f"Tool '{target}' not found",
                    "available_tools": list(tool_registry.keys()),
                }
            else:
                info = tool_registry[target]
                result = {
                    "name": target,
                    "description": info["description"],
                    "schema": info["schema"],
                    "examples": info.get("examples", []),
                }

        elif tool_name == "execute_tool":
            target = arguments.get("tool_name")
            tool_params = arguments.get("parameters", {})
            # Coerce JSON string parameters to dict (MCP proxies may serialize objects as strings)
            if isinstance(tool_params, str):
                try:
                    tool_params = json.loads(tool_params)
                except (json.JSONDecodeError, TypeError):
                    result = {"error": f"Invalid parameters JSON string for tool '{target}'"}
                    tool_params = None
            if tool_params is not None and not isinstance(tool_params, dict):
                tp = type(tool_params).__name__
                result = {"error": f"parameters must be a mapping, got {tp}"}
                tool_params = None
            alias_warnings: list[str] = []
            if tool_params is not None:
                # Issue #257: deprecated parameter aliases, resolved before validation.
                resolve = lean_interface.resolve_deprecated_aliases
                tool_params, alias_warnings, alias_error = resolve(target, tool_params)
                if alias_error is not None:
                    result = alias_error
                    tool_params = None
            if tool_params is None:
                pass  # result already set above
            elif target not in tool_registry:
                result = {
                    "error": f"Tool '{target}' not found",
                    "available_tools": list(tool_registry.keys()),
                }
            elif (
                validation_error := lean_interface.validate_tool_parameters(target, tool_params)
            ) is not None:
                result = (
                    {**validation_error, "warnings": alias_warnings}
                    if alias_warnings
                    else validation_error
                )
            else:
                # Tools that read/write session state - need DB sync
                session_modifying_tools = {
                    "session_manage_lifecycle",
                    "session_track_execution",
                    "session_log_decision",
                    "session_coordinate_agents",
                    "session_log_learning",
                    "session_find_solution",
                    "session_update_solution_outcome",
                    "session_track_file_operation",
                    # session_monitor_health now resolves session_name/project_name
                    # scope through the database (issue #77), so it needs the same
                    # pre-call DB sync as the other scope-resolving tools.
                    "session_monitor_health",
                    # #147: session_get_dashboard resolves scope the same way.
                    "session_get_dashboard",
                    "session_get_steps",
                }

                try:
                    import inspect

                    # Pre-load sessions from database before session-modifying tools
                    # This ensures decisions/executions can find their session even after
                    # the engine cache is cleared between HTTP requests
                    if target in session_modifying_tools:
                        async with self.stall_monitor.timed_db("ensure_sessions_loaded"):
                            await self._ensure_sessions_loaded_from_database(request)

                    tool_func = tool_registry[target]["implementation"]
                    # Handle async tool implementations
                    if inspect.iscoroutinefunction(tool_func):
                        tool_result = await tool_func(**tool_params)
                    else:
                        # Runs on the event loop: its duration is loop-blocked time.
                        with self.stall_monitor.time_sync_tool(target):
                            tool_result = tool_func(**tool_params)

                    # issue #160: the engine (tool_func above) already owns persistence
                    # and project_path scoping for session_log_learning,
                    # session_find_solution, session_update_solution_outcome and
                    # session_track_file_operation. Re-deriving results here via direct
                    # database calls bypassed engine-side guards (e.g. #156's
                    # usable_project_path scoping) and double-wrote
                    # session_update_solution_outcome. Removed so HTTP matches the
                    # stdio/lean transport, which has no such special-casing.
                    limited = apply_token_limits(tool_result, target)
                    # issue #127: reflect an inner failure status (dict or Pydantic
                    # model like NotebookResult) in the outer envelope instead of
                    # always reporting "success" when the tool itself signaled an
                    # error. Mirrors lean_mcp_interface.py's execute_tool (~line
                    # 2158-2167) so the two envelope sites stay in sync. Read from
                    # tool_result (pre-token-limiting) rather than `limited`: when
                    # truncation kicks in, apply_token_limits' error path returns a
                    # brand-new dict with no "status" key at all, which would mask a
                    # genuine inner error as "success".
                    if isinstance(tool_result, dict):
                        inner_status = tool_result.get("status")
                    else:
                        inner_status = getattr(tool_result, "status", None)
                    envelope_status = "error" if inner_status == "error" else "success"
                    result = {"tool": target, "status": envelope_status, "result": limited}
                    if alias_warnings:
                        result["warnings"] = alias_warnings

                    # Persist session changes to database after session-modifying operations
                    if target in session_modifying_tools:
                        persist_stats: dict[str, Any] = {}
                        async with self.stall_monitor.timed_db(
                            "persist_sessions", extra=persist_stats
                        ):
                            await self._persist_sessions_to_database(
                                request, tool=target, stats=persist_stats
                            )

                except Exception as e:
                    logger.exception(f"Error executing tool {target}")
                    result = {"tool": target, "status": "error", "error": str(e)}
                    if alias_warnings:
                        result["warnings"] = alias_warnings

        elif tool_name == "server_info":
            result = lean_interface.build_server_info(transport="HTTP (SSE)")
            events = arguments.get("events", 50)
            if not isinstance(events, int) or isinstance(events, bool):
                events = 50
            result["stall_diagnostics"] = self.stall_monitor.snapshot(events=events)

        else:
            result = {"error": f"Unknown tool: {tool_name}"}

        return {"content": [{"type": "text", "text": json.dumps(result, cls=DataclassJSONEncoder)}]}

    def _add_health_endpoint(self, app: FastAPI) -> None:
        """Add health check endpoint."""

        @app.get("/health/stalls")
        async def health_stalls(events: int = 50) -> dict[str, Any]:
            return self.stall_monitor.snapshot(events=events)

        @app.get("/health")
        async def health_check(request: Request) -> dict[str, Any]:
            db = request.app.state.database
            mcp_manager = request.app.state.mcp_session_manager
            notif_manager = request.app.state.notification_manager
            return {
                "status": "healthy",
                "database": "connected" if db and db.is_connected else "disconnected",
                "mcp_protocol_version": self.MCP_PROTOCOL_VERSION,
                "active_mcp_sessions": mcp_manager.get_active_session_count() if mcp_manager else 0,
                "sse_subscribers": notif_manager.get_subscriber_count() if notif_manager else 0,
                "timestamp": datetime.now().isoformat(),
            }

    def _add_session_endpoints(self, app: FastAPI) -> None:
        """Add REST endpoints for session queries."""

        @app.get("/api/sessions")
        async def list_sessions(
            request: Request,
            limit: int = 50,
            x_api_key: str | None = Header(None, alias="X-API-Key"),
        ) -> dict[str, Any]:
            if self.security_config.require_api_key and self.security_config.api_key:
                validate_api_key(x_api_key, self.security_config.api_key)
            sessions = await request.app.state.database.query_sessions(limit=limit)
            return {"sessions": sessions, "count": len(sessions)}

        @app.get("/api/sessions/{session_id}")
        async def get_session(
            request: Request,
            session_id: str,
            x_api_key: str | None = Header(None, alias="X-API-Key"),
        ) -> dict[str, Any]:
            if self.security_config.require_api_key and self.security_config.api_key:
                validate_api_key(x_api_key, self.security_config.api_key)
            session = await request.app.state.database.get_session(session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")
            return session

    def _add_tools_endpoints(self, app: FastAPI) -> None:
        """Add REST API endpoints for tool-like queries."""

        async def _dispatch_board_tool(
            request: Request, tool_name: str, params: dict[str, Any]
        ) -> JSONResponse:
            """Run a board tool through the registry and return its dict unwrapped."""
            import inspect

            tool_func = request.app.state.lean_interface.tool_registry[tool_name]["implementation"]
            result = tool_func(**params)
            if inspect.isawaitable(result):
                result = await result
            return JSONResponse(status_code=200, content=jsonable_encoder(result))

        async def _optional_json_body(request: Request) -> dict[str, Any]:
            raw = await request.body()
            if not raw.strip():
                return {}
            body = json.loads(raw)
            return body if isinstance(body, dict) else {}

        def _check_api_key(x_api_key: str | None) -> None:
            if self.security_config.require_api_key and self.security_config.api_key:
                validate_api_key(x_api_key, self.security_config.api_key)

        @app.post("/tools/board_digest")
        async def board_digest(
            request: Request,
            x_api_key: str | None = Header(None, alias="X-API-Key"),
        ) -> JSONResponse:
            """Plain-text board digest for a session (cheap REST access for hooks)."""
            _check_api_key(x_api_key)
            try:
                body = await _optional_json_body(request)
            except ValueError:
                body = {}
            session_uuid = body.get("session_uuid")
            if not session_uuid or not isinstance(session_uuid, str):
                return JSONResponse(
                    status_code=400, content={"status": "error", "error": "invalid_params"}
                )
            args: dict[str, Any] = {"session_uuid": session_uuid}
            if isinstance(body.get("secret"), str):
                args["secret"] = body["secret"]
            return await _dispatch_board_tool(request, "board_digest", args)

        @app.post("/tools/board_status")
        async def board_status(
            request: Request,
            x_api_key: str | None = Header(None, alias="X-API-Key"),
        ) -> JSONResponse:
            """Board status summary (cheap REST access for hooks)."""
            _check_api_key(x_api_key)
            return await _dispatch_board_tool(request, "board_status", {})

        @app.post("/tools/agent_query_learnings")
        async def agent_query_learnings(request: Request) -> JSONResponse:
            """Query learnings for a specific agent with text search and filtering."""
            body = await request.json()
            agent_name = body.get("agent_name")
            query = body.get("query")  # text search
            category = body.get("category")
            limit = body.get("limit", 5)
            min_success_rate = body.get("min_success_rate", 0.0)

            session_engine = request.app.state.session_engine

            # Get raw learnings
            learnings = await session_engine.agent_query_learnings(
                agent_name=agent_name,
                learning_type=category,
                limit=100,  # get more, filter below
            )

            # Apply text search filter
            if query:
                query_lower = query.lower()
                learnings = [
                    ln
                    for ln in learnings
                    if query_lower in ln.content.lower()
                    or query_lower in (ln.source_context or "").lower()
                ]

            # Apply min_success_rate filter
            learnings = [ln for ln in learnings if ln.success_rate >= min_success_rate]

            # Apply limit
            learnings = learnings[:limit]

            # Format response
            return JSONResponse(
                status_code=200,
                content=jsonable_encoder(
                    {
                        "status": "success",
                        "learnings": [
                            {
                                "id": ln.id,
                                "category": ln.learning_type,
                                "learning_content": ln.content,
                                "trigger_context": ln.source_context,
                                "success_count": int(ln.times_applied * ln.success_rate),
                                "failure_count": int(ln.times_applied * (1 - ln.success_rate)),
                                "success_rate": ln.success_rate,
                                "last_used": ln.updated_at,
                            }
                            for ln in learnings
                        ],
                        "total_matches": len(learnings),
                    }
                ),
            )

        @app.post("/tools/session_find_solution")
        async def session_find_solution(request: Request) -> JSONResponse:
            """Cross-agent solution search, scoped to project or universal."""
            body = await request.json()
            error_context = body.get("error_context", "")
            project_path = body.get("project_path")
            include_universal = body.get("include_universal", True)
            limit = body.get("limit", 3)

            database = request.app.state.database

            solutions = []

            # Query project learnings
            # issue #160: a caller-supplied project_path is honoured only when it is
            # usable here (same guard the engine applies in session_find_solution,
            # #156). A relative path resolves against the SERVER's cwd and the
            # "_unknown_" sentinel is not a real project, so either would silently
            # re-scope the query; return no results instead of falling back to an
            # unscoped search.
            if project_path and usable_project_path(project_path) is None:
                logger.warning(
                    f"/tools/session_find_solution: project_path {project_path!r} is "
                    "not usable (relative path or unknown sentinel); returning no "
                    "results instead of querying unscoped"
                )
            elif project_path:
                project_learnings = await database.query_project_learnings(
                    project_path=project_path,
                    limit=50,
                    exclude_superseded=True,
                )
                # Text search filter
                query_lower = error_context.lower()
                for ln in project_learnings:
                    content = (ln.get("learning_content") or "").lower()
                    trigger = (ln.get("trigger_context") or "").lower()
                    if query_lower in content or query_lower in trigger:
                        solutions.append(
                            {
                                "id": ln["id"],
                                "source": "project",
                                "learning_content": ln["learning_content"],
                                "summary": ln.get("summary"),
                                "trigger_context": ln.get("trigger_context"),
                                "success_count": ln.get("success_count", 1),
                            }
                        )

            # Query universal learnings (from all projects with high success rate)
            # Note: Currently returns empty as there's no universal learnings table.
            # Future: Add promoted_to_universal column to project_learnings table.
            if include_universal:
                # Placeholder: universal learnings not yet implemented
                pass

            # Sort by success_count descending, limit
            solutions.sort(key=lambda x: x["success_count"], reverse=True)
            solutions = solutions[:limit]

            return JSONResponse(
                status_code=200,
                content=jsonable_encoder({"status": "success", "solutions": solutions}),
            )

        @app.post("/tools/session_log_learning")
        async def session_log_learning(request: Request) -> JSONResponse:
            """Log a learning directly to database without MCP session requirement.

            Accepts:
                category: Learning category (pattern, anti-pattern, technique, etc.)
                learning_content: The learning content to store
                trigger_context: Optional context that triggered this learning
                project_path: Project path to scope the learning to

            Returns:
                status: success/error
                learning_id: Generated UUID for the learning
                message: Confirmation message

            Status codes:
                200 on save, 400 on malformed/incomplete body, 500 when the
                write fails. This endpoint previously returned 200 for every
                outcome (errors were serialized as plain dicts), which caused
                callers -- notably the hooks in ~/.claude/hooks/ -- to treat
                rejected writes as successes and silently lose data. Any new
                failure path added here MUST carry a non-2xx status.
            """
            body = await request.json()
            category = body.get("category")
            learning_content = body.get("learning_content")
            trigger_context = body.get("trigger_context")
            project_path = body.get("project_path")

            # Validate required fields
            if not category:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": "category is required"},
                )
            if not learning_content:
                return JSONResponse(
                    status_code=400,
                    content={
                        "status": "error",
                        "message": "learning_content is required",
                    },
                )
            if not project_path:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": "project_path is required"},
                )
            # #220: this route bypasses the engine, so apply its tool_use-id guard here.
            try:
                reject_toolu_id_only("log_learning", "learning_content", learning_content)
            except InvalidEntryContentError as e:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": str(e)},
                )

            # #86: optional summary, rejected (400) when over the limit.
            try:
                summary = normalize_summary(body.get("summary"))
            except ValueError as e:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": str(e)},
                )

            database = request.app.state.database

            # Generate learning ID
            learning_id = f"learning-{uuid.uuid4().hex[:8]}"

            try:
                await database.save_project_learning(
                    learning_id=learning_id,
                    project_path=project_path,
                    category=category,
                    learning_content=learning_content,
                    trigger_context=trigger_context,
                    source_session_id=None,  # No MCP session required
                    summary=summary,
                )

                return JSONResponse(
                    status_code=200,
                    content={
                        "status": "success",
                        "learning_id": learning_id,
                        "message": f"Learning saved to project {project_path}",
                    },
                )
            except Exception as e:
                logger.exception(f"Failed to save learning: {e}")
                return JSONResponse(
                    status_code=500,
                    content={"status": "error", "message": str(e)},
                )

        @app.post("/tools/query_project_learnings")
        async def query_project_learnings(request: Request) -> JSONResponse:
            """Query project learnings from database.

            Accepts:
                project_path: Project path to query learnings for (required)
                category: Optional category filter
                query: Optional text search in learning_content
                limit: Max results (default 20)

            Returns:
                status: success/error
                learnings: List of matching learnings
            """
            body = await request.json()
            project_path = body.get("project_path")
            category = body.get("category")
            query = body.get("query")
            limit = body.get("limit", 20)

            if not project_path:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": "project_path is required"},
                )

            database = request.app.state.database

            try:
                learnings = await database.query_project_learnings(
                    project_path=project_path,
                    category=category,
                    limit=limit,
                    exclude_superseded=True,
                )

                # Apply text search filter if provided
                if query:
                    query_lower = query.lower()
                    learnings = [
                        ln
                        for ln in learnings
                        if query_lower in (ln.get("learning_content") or "").lower()
                        or query_lower in (ln.get("trigger_context") or "").lower()
                    ]

                return JSONResponse(
                    status_code=200,
                    content=jsonable_encoder(
                        {
                            "status": "success",
                            "learnings": learnings,
                            "count": len(learnings),
                        }
                    ),
                )
            except Exception as e:
                logger.exception(f"Failed to query learnings: {e}")
                return JSONResponse(
                    status_code=500,
                    content={"status": "error", "message": str(e)},
                )

    async def run(self) -> None:
        """Run the HTTP server."""
        app = self.create_app()
        config = uvicorn.Config(
            app=app, host=self.host, port=self.port, log_level="info", access_log=True
        )
        server = uvicorn.Server(config)
        await server.serve()
