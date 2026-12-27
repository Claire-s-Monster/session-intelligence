"""
Regression tests for issue #257: agent_register accepts `name` as a deprecated
alias for `agent_name`.

Bug: stale agent prompts call agent_register with {"name": ...}; strict
     parameter validation (issue #61) rejected them as "unexpected parameter".
Fix: LeanMCPInterface.resolve_deprecated_aliases() renames `name` ->
     `agent_name` for agent_register only, before strict validation, and
     returns a deprecation warning that the transports put in the envelope's
     `warnings` list. Conflicting values are refused; other tools still reject
     an unknown `name`.
"""

import json

import httpx
import pytest

from core.session_engine import SessionIntelligenceEngine
from lean_mcp_interface import LeanMCPInterface
from persistence import DatabaseConfig
from persistence.sqlite import SQLiteBackend
from tests._fastmcp_tools import get_tool_fn
from transport.http_server import HTTPSessionIntelligenceServer, NotificationManager
from transport.mcp_session_manager import MCPSessionManager
from transport.security import SecurityConfig


@pytest.fixture
async def engine(tmp_path, monkeypatch):
    """Same pattern as test_issue_109_agent_envelope_guard.py's `engine`."""
    monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")

    db = SQLiteBackend(str(tmp_path / "test.db"))
    await db.initialize()
    eng = SessionIntelligenceEngine(
        repository_path=str(tmp_path),
        use_filesystem=False,
        database=db,
    )
    try:
        yield eng
    finally:
        await db.close()


@pytest.fixture
def failing_register(engine, monkeypatch):
    """Patch before LeanMCPInterface is built: the registry binds the method at construction."""

    async def _boom(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine, "agent_register", _boom)


@pytest.fixture
def lean(engine):
    return LeanMCPInterface(engine)


@pytest.fixture
async def http_client(engine, lean, tmp_path):
    """Real HTTP transport over ASGI (pattern from test_issue_61_transport_validation_parity)."""
    sc = SecurityConfig(localhost_only=False, allowed_origins=["*"], require_api_key=False)
    server = HTTPSessionIntelligenceServer(
        host="127.0.0.1",
        port=4099,
        repository_path=str(tmp_path),
        db_config=DatabaseConfig(),
        security_config=sc,
    )
    fastapi_app = server.create_app()
    fastapi_app.state.database = engine.database
    fastapi_app.state.session_engine = engine
    fastapi_app.state.lean_interface = lean
    fastapi_app.state.mcp_session_manager = MCPSessionManager(engine.database)
    fastapi_app.state.notification_manager = NotificationManager()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=fastapi_app), base_url="http://testserver"
    ) as client:
        yield client


async def _lean_call(lean, tool_name, params):
    """Real lean `execute_tool` meta-tool registered on the FastMCP app."""
    execute = get_tool_fn(lean.app, "execute_tool")
    return await execute(tool_name, params)


async def _http_call(client, tool_name, params):
    """Real HTTP /mcp tools/call -> execute_tool."""
    init = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"clientInfo": {"name": "pytest", "version": "0.0.1"}},
        },
    )
    resp = await client.post(
        "/mcp",
        headers={"MCP-Session-Id": init.headers["MCP-Session-Id"]},
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "execute_tool",
                "arguments": {"tool_name": tool_name, "parameters": params},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    return json.loads(resp.json()["result"]["content"][0]["text"])


def _inner_status(envelope):
    result = envelope["result"]
    return result["status"] if isinstance(result, dict) else result.status


@pytest.fixture(params=["lean", "http"])
def call(request, lean, http_client):
    """Dispatch through each real transport: call(tool_name, params) -> envelope."""
    if request.param == "lean":
        return lambda tool, params: _lean_call(lean, tool, params)
    return lambda tool, params: _http_call(http_client, tool, params)


@pytest.mark.regression
class TestAgentRegisterNameAliasOverTransports:
    async def test_name_only_succeeds_with_one_warning(self, call, engine):
        envelope = await call("agent_register", {"name": "alias-agent", "agent_type": "domain"})

        assert envelope["status"] == "success"
        assert _inner_status(envelope) == "created"
        assert len(envelope["warnings"]) == 1
        assert "agent_name" in envelope["warnings"][0]
        assert "deprecated" in envelope["warnings"][0]
        assert await engine.agent_get_info("alias-agent") is not None

    async def test_canonical_call_has_no_warnings_key(self, call):
        envelope = await call(
            "agent_register", {"agent_name": "canon-agent", "agent_type": "domain"}
        )

        assert _inner_status(envelope) == "created"
        assert "warnings" not in envelope

    async def test_conflicting_name_and_agent_name_rejected(self, call, engine):
        envelope = await call(
            "agent_register",
            {"name": "agent-one", "agent_name": "agent-two", "agent_type": "domain"},
        )

        assert envelope["status"] == "error"
        assert "conflict" in envelope["error"]
        assert "result" not in envelope
        assert await engine.agent_get_info("agent-one") is None
        assert await engine.agent_get_info("agent-two") is None

    async def test_conflicting_values_of_different_types_rejected(self, call):
        envelope = await call(
            "agent_register",
            {"name": True, "agent_name": 1, "agent_type": "domain"},
        )

        assert envelope["status"] == "error"
        assert "conflict" in envelope["error"]

    async def test_validation_error_after_alias_still_carries_warnings(self, call, engine):
        envelope = await call("agent_register", {"name": "no-type-agent"})

        assert envelope["status"] == "error"
        assert "missing required parameter(s): ['agent_type']" in envelope["error"]
        assert len(envelope["warnings"]) == 1
        assert "agent_name" in envelope["warnings"][0]
        assert await engine.agent_get_info("no-type-agent") is None

    async def test_execution_error_after_alias_still_carries_warnings(self, failing_register, call):
        envelope = await call("agent_register", {"name": "boom-agent", "agent_type": "domain"})

        assert envelope["status"] == "error"
        assert "boom" in envelope["error"]
        assert len(envelope["warnings"]) == 1
        assert "agent_name" in envelope["warnings"][0]


@pytest.mark.regression
class TestAgentRegisterNameAlias:
    async def test_name_equal_to_agent_name_is_dropped_with_warning(self, lean, engine):
        resolved, warnings, error = lean.resolve_deprecated_aliases(
            "agent_register",
            {"name": "same-agent", "agent_name": "same-agent", "agent_type": "domain"},
        )

        assert error is None
        assert "name" not in resolved
        assert resolved["agent_name"] == "same-agent"
        assert len(warnings) == 1

    async def test_neither_given_still_reports_missing_agent_name(self, lean):
        resolved, warnings, error = lean.resolve_deprecated_aliases(
            "agent_register", {"agent_type": "domain"}
        )

        assert error is None
        assert warnings == []
        validation = lean.validate_tool_parameters("agent_register", resolved)
        assert "missing required parameter(s): ['agent_name']" in validation["error"]

    async def test_input_mapping_is_not_mutated(self, lean):
        params = {"name": "x", "agent_type": "domain"}
        lean.resolve_deprecated_aliases("agent_register", params)
        assert params == {"name": "x", "agent_type": "domain"}


@pytest.mark.regression
class TestNameAliasIsScopedToAgentRegister:
    def test_other_tool_still_rejects_unknown_name(self, lean):
        params = {"name": "x", "agent_name": "some-agent"}
        resolved, warnings, error = lean.resolve_deprecated_aliases("agent_get_info", params)

        assert resolved == params
        assert warnings == []
        assert error is None

        validation = lean.validate_tool_parameters("agent_get_info", resolved)
        assert validation is not None
        assert validation["status"] == "error"
        assert "unexpected parameter(s): ['name']" in validation["error"]
