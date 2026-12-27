"""board_* tools through BOTH meta-tool paths: stdio (LeanMCPInterface) and HTTP.

The HTTP transport reimplements the execute_tool envelope and dispatch, so every
behavioural test here runs once per transport and per backend.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import pytest

from core.session_engine import SessionIntelligenceEngine
from lean_mcp_interface import LeanMCPInterface
from persistence import DatabaseConfig
from tests._fastmcp_tools import get_tool_fn
from tests.board.conftest import make_caller
from transport.http_server import HTTPSessionIntelligenceServer, NotificationManager
from transport.mcp_session_manager import MCPSessionManager
from transport.security import SecurityConfig

BOARD_TOOLS = {
    "board_register",
    "board_open",
    "board_invite",
    "board_join",
    "board_leave",
    "board_remove_member",
    "board_post",
    "board_mark_pushed",
    "board_owed",
    "board_read",
    "board_resolve_needs_user",
    "board_digest",
    "board_status",
    "board_list",
    "board_transfer_owner",
    "board_close",
}


@pytest.fixture
async def stack(db, tmp_path):
    engine = SessionIntelligenceEngine(
        repository_path=str(tmp_path), use_filesystem=False, database=db
    )
    lean = LeanMCPInterface(engine)
    server = HTTPSessionIntelligenceServer(
        host="127.0.0.1",
        port=4098,
        repository_path=str(tmp_path),
        db_config=DatabaseConfig(),
        security_config=SecurityConfig(
            localhost_only=False, allowed_origins=["*"], require_api_key=False
        ),
    )
    app = server.create_app()
    app.state.database = db
    app.state.session_engine = engine
    app.state.lean_interface = lean
    app.state.mcp_session_manager = MCPSessionManager(db)
    app.state.notification_manager = NotificationManager()
    return lean, app


@pytest.fixture(params=["stdio", "http"])
async def call(request, stack):
    """call(tool, params) -> decoded execute_tool envelope on the chosen transport."""
    lean, app = stack
    if request.param == "stdio":
        execute = get_tool_fn(lean.app, "execute_tool")

        async def stdio_call(tool: str, params: dict[str, Any]) -> dict[str, Any]:
            return await execute(tool, params)

        yield stdio_call
        return

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        init = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "pytest", "version": "0"}},
            },
        )
        session_id = init.headers["MCP-Session-Id"]

        async def http_call(tool: str, params: dict[str, Any]) -> dict[str, Any]:
            resp = await client.post(
                "/mcp",
                headers={"MCP-Session-Id": session_id},
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "execute_tool",
                        "arguments": {"tool_name": tool, "parameters": params},
                    },
                },
            )
            assert resp.status_code == 200, resp.text
            return json.loads(resp.json()["result"]["content"][0]["text"])

        yield http_call


async def test_all_board_tools_are_registered_once(stack):
    lean, _app = stack
    registered = {n for n in lean.tool_registry if n.startswith("board_")}
    assert registered == BOARD_TOOLS
    for name in BOARD_TOOLS:
        info = lean.tool_registry[name]
        assert info["schema"]["type"] == "object"
        assert info["examples"]
        assert info["description"]


async def test_discovery_lists_board_tools_on_both_transports(stack):
    lean, app = stack
    stdio = get_tool_fn(lean.app, "discover_tools")("board_")
    assert {t["name"] for t in stdio["available_tools"]} == BOARD_TOOLS
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        init = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {}}},
        )
        resp = await client.post(
            "/mcp",
            headers={"MCP-Session-Id": init.headers["MCP-Session-Id"]},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "discover_tools", "arguments": {"pattern": "board_"}},
            },
        )
    http = json.loads(resp.json()["result"]["content"][0]["text"])
    assert {t["name"] for t in http["available_tools"]} == BOARD_TOOLS


async def test_full_flow_over_transport(call):
    owner = make_caller("owner")
    peer = make_caller("peer")
    slug = f"flow-{uuid.uuid4().hex[:8]}"

    reg = await call("board_register", {"caller": peer})
    assert reg["status"] == "success"
    peer = {**peer, "secret": reg["result"]["secret"]}
    opened = await call(
        "board_open",
        {
            "caller": owner,
            "slug": slug,
            "title": "Flow",
            "contract": "EventBus.publish takes Envelope",
            "invitees": [{"name": "peer"}],
            "mode": "now",
        },
    )
    assert opened["status"] == "success", opened
    pushes = opened["result"]["push_to"]
    assert [p["address"]["name"] for p in pushes] == ["peer"]
    marked = await call(
        "board_mark_pushed",
        {
            "caller": owner,
            "seq": opened["result"]["seq"],
            "sent": [pushes[0]["member_id"]],
            "failed": [],
        },
    )
    assert marked["result"]["sent"] == 1

    digest = await call(
        "board_digest", {"session_uuid": peer["session_uuid"], "secret": peer["secret"]}
    )
    assert digest["status"] == "success"
    assert f"- invite: {slug} from owner (now) -> /board join {slug}" in digest["result"]["digest"]

    joined = await call("board_join", {"caller": peer, "slug": slug})
    assert [p["kind"] for p in joined["result"]["posts"]] == ["invite"]

    posted = await call(
        "board_post",
        {
            "caller": peer,
            "slug": slug,
            "kind": "blocked",
            "summary": "Envelope has no version field",
            "refs": [{"type": "pr", "value": "42"}],
            "idempotency_key": "k1",
        },
    )
    assert posted["status"] == "success", posted
    assert posted["result"]["push_to"][0]["line"] == (
        f"[board {slug}] blocked: Envelope has no version field"
    )
    replay = await call(
        "board_post",
        {
            "caller": peer,
            "slug": slug,
            "kind": "blocked",
            "summary": "Envelope has no version field",
            "idempotency_key": "k1",
        },
    )
    assert replay["result"]["seq"] == posted["result"]["seq"]
    assert replay["result"]["replayed"] is True

    unread = await call("board_digest", {"session_uuid": owner["session_uuid"]})
    assert (
        f'1 unread, last blocked "Envelope has no version field" -> /board read {slug}'
        in (unread["result"]["digest"])
    )
    read = await call("board_read", {"caller": owner, "slug": slug})
    assert read["result"]["posts"][-1]["refs"] == [{"type": "pr", "value": "42"}]
    assert (await call("board_digest", {"session_uuid": owner["session_uuid"]}))["result"][
        "digest"
    ] == ""

    status = await call("board_status", {})
    assert status["status"] == "success"
    assert slug in [b["slug"] for b in status["result"]["boards"]]
    listing = await call("board_list", {"caller": owner})
    assert slug in [b["slug"] for b in listing["result"]["boards"]]
    owed = await call("board_owed", {"caller": peer})
    assert owed["result"]["owed"] == []
    closed = await call("board_close", {"caller": owner, "slug": slug, "summary": "agreed"})
    assert closed["status"] == "success"


async def test_inner_errors_surface_as_error_envelopes_with_code(call):
    owner = make_caller("owner")
    slug = f"err-{uuid.uuid4().hex[:8]}"
    await call(
        "board_open",
        {"caller": owner, "slug": slug, "title": "t", "contract": "c", "invitees": []},
    )
    taken = await call("board_open", {"caller": owner, "slug": slug, "title": "t", "contract": "c"})
    assert taken["status"] == "error"
    assert taken["result"]["code"] == "slug_taken"

    outsider = await call(
        "board_post",
        {"caller": make_caller("out"), "slug": slug, "kind": "update", "summary": "s"},
    )
    assert outsider["status"] == "error"
    assert outsider["result"]["code"] == "not_member"

    long = await call(
        "board_post",
        {"caller": owner, "slug": slug, "kind": "update", "summary": "s" * 101},
    )
    assert long["status"] == "error"
    assert long["result"]["code"] == "over_length"

    missing = await call("board_read", {"caller": owner, "slug": "nope"})
    assert missing["result"]["code"] == "unknown_board"
    leave = await call("board_leave", {"caller": owner, "slug": slug})
    assert leave["result"]["code"] == "owner_must_transfer"


@pytest.fixture
async def rest(stack):
    _lean, app = stack
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        yield client


async def test_rest_board_digest_empty_and_non_empty(rest, stack):
    owner = make_caller("owner")
    peer = make_caller("peer")
    slug = f"rest-{uuid.uuid4().hex[:8]}"

    empty = await rest.post("/tools/board_digest", json={"session_uuid": peer["session_uuid"]})
    assert empty.status_code == 200
    assert empty.json() == {"status": "success", "digest": ""}

    assert (await rest.post("/tools/board_status")).json()["status"] == "success"

    lean, _app = stack
    registered = await lean.tool_registry["board_register"]["implementation"](caller=peer)
    opened = await lean.tool_registry["board_open"]["implementation"](
        caller=owner,
        slug=slug,
        title="t",
        contract="c",
        invitees=[{"name": "peer"}],
        mode="now",
    )
    assert opened["status"] == "success", opened

    denied = await rest.post("/tools/board_digest", json={"session_uuid": peer["session_uuid"]})
    assert denied.json()["code"] == "invalid_secret"
    full = await rest.post(
        "/tools/board_digest",
        json={"session_uuid": peer["session_uuid"], "secret": registered["secret"]},
    )
    assert full.status_code == 200
    body = full.json()
    assert body["status"] == "success"
    assert f"/board join {slug}" in body["digest"]

    status = await rest.post("/tools/board_status", json={})
    assert status.status_code == 200
    assert slug in [b["slug"] for b in status.json()["boards"]]


async def test_rest_board_digest_requires_session_uuid(rest):
    for payload in ({}, {"session_uuid": ""}):
        resp = await rest.post("/tools/board_digest", json=payload)
        assert resp.status_code == 400
        assert resp.json() == {"status": "error", "error": "invalid_params"}
    resp = await rest.post("/tools/board_digest")
    assert resp.status_code == 400


async def test_schema_validation_applies_to_board_tools(call):
    bad = await call(
        "board_post", {"caller": make_caller("a"), "slug": "s", "kind": "update", "bogus": 1}
    )
    assert bad["status"] == "error"
    assert "unexpected parameter(s): ['bogus']" in bad["error"]
    assert "missing required parameter(s): ['summary']" in bad["error"]
