"""Issue #274: session_update_notebook selector, validation order and no-create.

Runs against SQLite and (when available) PostgreSQL.
asyncio_mode = "auto" -- no @pytest.mark.asyncio decorators needed.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from core.session_engine import SessionIntelligenceEngine
from lean_mcp_interface import LeanMCPInterface
from persistence.sqlite import SQLiteBackend
from tests.persistence.conftest import POSTGRES_AVAILABLE

BODY = "# Top\nintro\n## Alpha\nalpha text\n## Beta\nbeta text\n"


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgresql",
            marks=[
                pytest.mark.postgresql,
                pytest.mark.skipif(not POSTGRES_AVAILABLE, reason="PostgreSQL not available"),
            ],
        ),
    ]
)
async def db(request, tmp_path):
    if request.param == "sqlite":
        backend = SQLiteBackend(str(tmp_path / "issue274.db"))
    else:
        from persistence.postgresql import PostgreSQLBackend

        backend = PostgreSQLBackend(dsn=os.environ["POSTGRES_DSN"])
    await backend.initialize()
    yield backend
    await backend.close()


@pytest.fixture
async def engine(tmp_path, db):
    return SessionIntelligenceEngine(
        repository_path=str(tmp_path), use_filesystem=False, database=db
    )


@pytest.fixture
def tag() -> str:
    """Unique token so rows never collide on a shared PostgreSQL database."""
    return uuid.uuid4().hex[:8]


async def _seed_session(db, sid, project):
    await db.save_session(
        {
            "id": sid,
            "started": datetime.now(UTC).isoformat(),
            "project_path": f"/tmp/{project}",
            "project_name": project,
            "mode": "local",
            "status": "active",
            "metadata": {},
            "performance_metrics": {},
            "health_status": {},
        }
    )


async def _seed(db, sid, title, project, body=BODY, age_minutes=0):
    await _seed_session(db, sid, project)
    await db.save_session_summary(
        {
            "session_id": sid,
            "title": title,
            "summary_markdown": "# Derived",
            "authored_body": body,
            "key_changes": [],
            "tags": [],
            "created_at": datetime.now(UTC) - timedelta(minutes=age_minutes),
        }
    )


async def _session_count(db) -> int:
    return len(await db.query_sessions(limit=1_000_000))


async def _body(db, sid):
    return (await db.get_session_summary(sid))["authored_body"]


# --- match_title -----------------------------------------------------------


async def test_match_title_single_match_updates(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"a-{tag}", f"Alpha Plan {tag}", proj)
    await _seed(db, f"b-{tag}", f"Beta Notes {tag}", proj)
    result = await engine.session_update_notebook(
        match_title=f"ALPHA plan {tag}", project_name=proj, body="NEW"
    )
    assert result["status"] == "success", result
    assert result["session_id"] == f"a-{tag}"
    assert result["title"] == f"Alpha Plan {tag}"
    assert result["mode"] == "replace"
    assert await _body(db, f"a-{tag}") == "NEW"
    assert await _body(db, f"b-{tag}") == BODY


async def test_match_title_zero_matches_lists_recent_titles(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"a-{tag}", f"Alpha {tag}", proj)
    before = await _session_count(db)
    result = await engine.session_update_notebook(
        match_title="zzz-nothing", project_name=proj, body="X"
    )
    assert result["status"] == "error"
    assert result["code"] == "not_found"
    assert f"Alpha {tag}" in result["message"]
    assert f"a-{tag}" in result["message"]
    assert "session_query_notebooks" in result["message"]
    assert await _body(db, f"a-{tag}") == BODY
    assert await _session_count(db) == before


async def test_match_title_many_is_ambiguous_and_writes_nothing(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"a-{tag}", f"Weekly sync one {tag}", proj)
    await _seed(db, f"b-{tag}", f"Weekly sync two {tag}", proj)
    result = await engine.session_update_notebook(
        match_title="weekly sync", project_name=proj, body="X"
    )
    assert result["status"] == "error"
    assert result["code"] == "ambiguous"
    assert "ambiguous" in result["message"]
    assert f"a-{tag}" in result["message"]
    assert f"b-{tag}" in result["message"]
    assert await _body(db, f"a-{tag}") == BODY
    assert await _body(db, f"b-{tag}") == BODY


async def test_match_title_conflicts_with_session_id(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"a-{tag}", f"Alpha {tag}", proj)
    await _seed(db, f"b-{tag}", f"Beta {tag}", proj)
    result = await engine.session_update_notebook(
        session_id=f"a-{tag}", match_title=f"Beta {tag}", body="X"
    )
    assert result["status"] == "error"
    assert result["code"] == "conflict"
    assert await _body(db, f"a-{tag}") == BODY
    assert await _body(db, f"b-{tag}") == BODY


async def test_match_title_agreeing_with_session_id_succeeds(engine, db, tag):
    await _seed(db, f"a-{tag}", f"Alpha {tag}", f"p-{tag}")
    result = await engine.session_update_notebook(
        session_id=f"a-{tag}", match_title="alpha", body="X"
    )
    assert result["status"] == "success", result
    assert "foreign_session" not in result


async def test_blank_match_title_rejected(engine, db, tag):
    await _seed(db, f"a-{tag}", "T", f"p-{tag}")
    result = await engine.session_update_notebook(match_title="  ", body="X")
    assert result["status"] == "error"
    assert await _body(db, f"a-{tag}") == BODY


# --- no session creation ----------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"session_id": "ghost-id"},
        {"session_name": "ghost-name"},
        {"project_name": "ghost-project"},
        {"session_name": "ghost-name", "project_name": "ghost-project"},
    ],
)
async def test_unknown_target_errors_and_creates_no_session(engine, db, kwargs):
    before = await _session_count(db)
    result = await engine.session_update_notebook(body="X", **kwargs)
    assert result["status"] == "error"
    assert "session_query_notebooks" in result["message"]
    assert await _session_count(db) == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"project_name": "ghost-project"},  # nothing to update
        {"project_name": "ghost-project", "body": "X", "mode": "bogus"},
        {"project_name": "ghost-project", "body": "X", "mode": "insert_after_section"},
        {"project_name": "ghost-project", "mode": "append", "title": "T"},
        {"project_name": "ghost-project", "body": "X", "section": "Alpha"},
    ],
)
async def test_bad_params_error_before_resolution_and_create_no_session(engine, db, kwargs):
    before = await _session_count(db)
    result = await engine.session_update_notebook(**kwargs)
    assert result["status"] == "error"
    assert await _session_count(db) == before


async def test_missing_context_error_names_update_tool(engine):
    from core.session_engine import SessionContextRequiredError

    with pytest.raises(SessionContextRequiredError, match="session_update_notebook"):
        await engine.session_update_notebook(body="X")


async def test_no_notebook_error_suggests_query(engine, db, tag):
    await _seed_session(db, f"s-{tag}", f"p-{tag}")
    before = await _session_count(db)
    result = await engine.session_update_notebook(session_id=f"s-{tag}", body="X")
    assert result["status"] == "error"
    assert "session_query_notebooks" in result["message"]
    assert "create_if_missing" in result["message"]
    assert await _session_count(db) == before


# --- result shape / foreign_session ----------------------------------------


async def test_project_name_only_reports_newest_notebook(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"old-{tag}", f"Old {tag}", proj, age_minutes=30)
    await _seed(db, f"new-{tag}", f"New {tag}", proj, age_minutes=0)
    result = await engine.session_update_notebook(project_name=proj, body="X")
    assert result["status"] == "success", result
    assert result["session_id"] == f"new-{tag}"
    assert result["title"] == f"New {tag}"


async def test_resolved_by_project_name_warns_with_chosen_notebook(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"n-{tag}", f"Nb {tag}", proj)
    result = await engine.session_update_notebook(project_name=proj, body="X")
    assert result["resolved_by"] == "project_name"
    message = result["warnings"][0]["message"]
    assert f"Nb {tag}" in message
    assert f"n-{tag}" in message
    assert "match_title" in message
    assert "session_id" in message


async def test_resolved_by_session_id_has_no_warning(engine, db, tag):
    await _seed(db, f"n-{tag}", f"Nb {tag}", f"p-{tag}")
    result = await engine.session_update_notebook(session_id=f"n-{tag}", body="X", title="Renamed")
    assert result["status"] == "success"
    assert result["title"] == "Renamed"
    assert result["resolved_by"] == "session_id"
    assert "warnings" not in result


async def test_resolved_by_session_id_with_agreeing_match_title(engine, db, tag):
    await _seed(db, f"n-{tag}", f"Nb {tag}", f"p-{tag}")
    result = await engine.session_update_notebook(session_id=f"n-{tag}", match_title="nb", body="X")
    assert result["resolved_by"] == "session_id"


async def test_resolved_by_match_title_has_no_warning(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"n-{tag}", f"Nb {tag}", proj)
    result = await engine.session_update_notebook(match_title=f"nb {tag}", body="X")
    assert result["resolved_by"] == "match_title"
    assert "warnings" not in result


async def test_resolved_by_session_name_has_no_warning(engine, db, tag):
    proj = f"p-{tag}"
    await _seed(db, f"n-{tag}", f"Nb {tag}", proj)
    await db.save_session(
        {
            **(await db.get_session(f"n-{tag}")),
            "metadata": {"session_name": f"name-{tag}"},
            "session_name": f"name-{tag}",
        }
    )
    result = await engine.session_update_notebook(
        session_name=f"name-{tag}", project_name=proj, body="X"
    )
    assert result["status"] == "success", result
    assert result["resolved_by"] == "session_name"
    assert "warnings" not in result


async def test_resolved_by_unbound(engine, db, tag):
    await _seed(db, f"n-{tag}", f"Nb {tag}", "_unbound_")
    result = await engine.session_update_notebook(allow_unbound=True, body="X")
    assert result["status"] == "success", result
    assert result["resolved_by"] == "unbound"
    assert "warnings" not in result


# --- create_if_missing ------------------------------------------------------


@pytest.mark.parametrize("mode", ["replace", "append"])
async def test_create_if_missing_creates_notebook(engine, db, tag, mode):
    await _seed_session(db, f"s-{tag}", f"p-{tag}")
    result = await engine.session_update_notebook(
        session_id=f"s-{tag}", body="FRESH", mode=mode, title=f"Made {tag}", create_if_missing=True
    )
    assert result["status"] == "success", result
    assert result["created"] is True
    assert result["title"] == f"Made {tag}"
    row = await db.get_session_summary(f"s-{tag}")
    assert row["authored_body"] == "FRESH"
    assert row["title"] == f"Made {tag}"


async def test_create_if_missing_insert_after_section_still_errors(engine, db, tag):
    await _seed_session(db, f"s-{tag}", f"p-{tag}")
    result = await engine.session_update_notebook(
        session_id=f"s-{tag}",
        body="X",
        mode="insert_after_section",
        section="Alpha",
        create_if_missing=True,
    )
    assert result["status"] == "error"
    assert await db.get_session_summary(f"s-{tag}") is None


async def test_create_if_missing_unknown_session_still_creates_nothing(engine, db):
    before = await _session_count(db)
    result = await engine.session_update_notebook(
        session_id="ghost-id", body="X", create_if_missing=True
    )
    assert result["status"] == "error"
    assert await _session_count(db) == before


async def test_create_if_missing_allows_empty_replace_body(engine, db, tag):
    await _seed_session(db, f"s-{tag}", f"p-{tag}")
    result = await engine.session_update_notebook(
        session_id=f"s-{tag}", body="", create_if_missing=True
    )
    assert result["status"] == "success", result
    assert result["created"] is True
    assert (await db.get_session_summary(f"s-{tag}"))["authored_body"] == ""


async def test_missing_notebook_hint_names_supported_modes(engine, db, tag):
    await _seed_session(db, f"s-{tag}", f"p-{tag}")
    result = await engine.session_update_notebook(
        session_id=f"s-{tag}", body="X", mode="insert_after_section", section="A"
    )
    assert result["status"] == "error"
    assert "replace or append" in result["message"]


# --- scope / ambient-state hygiene (PR #275 review) ---------------------------


@pytest.mark.parametrize("field", ["project_name", "session_name"])
@pytest.mark.parametrize("blank", ["", "   "])
async def test_blank_scope_is_rejected_and_writes_nothing(engine, db, tag, field, blank):
    await _seed(db, f"a-{tag}", f"Alpha {tag}", f"p-{tag}")
    result = await engine.session_update_notebook(**{field: blank}, session_id=None, body="NEW")
    assert result["status"] == "error"
    assert "must not be blank" in result["message"]
    assert await _body(db, f"a-{tag}") == BODY


async def test_update_never_changes_ambient_current_session(engine, db, tag):
    await _seed(db, f"a-{tag}", f"Alpha {tag}", f"p-{tag}")
    await _seed(db, f"b-{tag}", f"Beta {tag}", f"p-{tag}")
    engine._current_session_id = f"b-{tag}"
    for selector in (
        {"session_id": f"a-{tag}"},
        {"project_name": f"p-{tag}"},
        {"match_title": f"Alpha {tag}"},
    ):
        result = await engine.session_update_notebook(body="NEW", **selector)
        assert result["status"] == "success", result
        assert engine._current_session_id == f"b-{tag}", selector


async def test_resolver_set_current_false_never_assigns_ambient(engine, db, tag):
    await _seed(db, f"a-{tag}", f"Alpha {tag}", f"p-{tag}")
    engine._current_session_id = "sentinel"
    for kwargs in ({"session_id": f"a-{tag}"}, {"project_name": f"p-{tag}"}):
        await engine._resolve_session_context(create_if_missing=False, set_current=False, **kwargs)
        assert engine._current_session_id == "sentinel", kwargs
    # Default behaviour for other callers is unchanged.
    await engine._resolve_session_context(session_id=f"a-{tag}")
    assert engine._current_session_id == f"a-{tag}"


# --- schema -----------------------------------------------------------------


def test_schema_declares_selector_and_create_flag(engine):
    props = LeanMCPInterface(engine).tool_registry["session_update_notebook"]["schema"][
        "properties"
    ]
    assert props["match_title"]["type"] == "string"
    assert props["create_if_missing"]["type"] == "boolean"
    assert props["title"]["type"] == "string"
