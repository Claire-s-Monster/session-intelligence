"""Regression tests: lifecycle results report the project's parent from the projects table."""

from __future__ import annotations

import pytest

from core.session_engine import SessionIntelligenceEngine
from persistence.sqlite import SQLiteBackend

SID = "native-uuid-parent-lookup"


@pytest.fixture
async def engine(tmp_path):
    eng = SessionIntelligenceEngine(repository_path=str(tmp_path))
    eng.database = SQLiteBackend(str(tmp_path / "test.db"))
    await eng.database.initialize()
    yield eng
    await eng.database.close()


async def _create(engine, tmp_path, project, **kwargs):
    path = tmp_path / project
    path.mkdir(exist_ok=True)
    created = await engine.session_manage_lifecycle(
        "create", project_name=project, project_path=str(path), session_id=SID, **kwargs
    )
    assert created.status == "success"
    return created


@pytest.mark.regression
class TestLifecycleParentProject:
    async def test_validate_returns_parent(self, engine, tmp_path):
        await _create(engine, tmp_path, "kid-lp")
        await engine.session_set_project_parent("kid-lp", "dad-lp")
        result = await engine.session_manage_lifecycle("validate", session_id=SID)
        assert result.status == "success"
        assert result.parent_project_name == "dad-lp"

    async def test_finalize_returns_parent(self, engine, tmp_path):
        await _create(engine, tmp_path, "kid-lp")
        await engine.session_set_project_parent("kid-lp", "dad-lp")
        result = await engine.session_manage_lifecycle("finalize", session_id=SID)
        assert result.status == "success"
        assert result.parent_project_name == "dad-lp"

    async def test_adopt_without_explicit_parent_returns_parent(self, engine, tmp_path):
        await _create(engine, tmp_path, "kid-lp")
        await engine.session_set_project_parent("kid-lp", "dad-lp")
        adopted = await engine.session_manage_lifecycle("create", session_id=SID)
        assert adopted.parent_project_name == "dad-lp"

    async def test_project_without_parent_is_null(self, engine, tmp_path):
        await _create(engine, tmp_path, "solo-lp")
        for op in ("validate", "finalize"):
            result = await engine.session_manage_lifecycle(op, session_id=SID)
            assert result.parent_project_name is None

    async def test_create_with_explicit_parent_still_returns_it(self, engine, tmp_path):
        created = await _create(engine, tmp_path, "kid-lp", parent_project_name="dad-lp")
        assert created.parent_project_name == "dad-lp"

    async def test_resume_filesystem_fallback_returns_parent(self, engine, tmp_path):
        await _create(engine, tmp_path, "kid-lp")
        await engine.session_set_project_parent("kid-lp", "dad-lp")
        result = await engine.session_manage_lifecycle("resume", session_id=SID)
        assert result.status == "success"
        assert result.parent_project_name == "dad-lp"

    async def test_filesystem_fallback_result_uses_cached_session(self, engine, tmp_path):
        from models.session_models import SessionResult

        await _create(engine, tmp_path, "kid-lp")
        await engine.session_set_project_parent("kid-lp", "dad-lp")
        bare = SessionResult(session_id=SID, operation="resume", status="success", message="x")
        assert bare.session_data is None
        await engine._fill_parent_project(bare)
        assert bare.parent_project_name == "dad-lp"

    async def test_lookup_failure_log_escapes_newlines(self, engine, tmp_path, caplog):
        from models.session_models import SessionResult

        async def boom(_name):
            raise RuntimeError("db\ndown")

        engine.database.get_project = boom
        res = SessionResult(
            session_id="s",
            operation="validate",
            status="success",
            message="x",
            session_data={"project_name": "evil\nFAKE LOG LINE"},
        )
        with caplog.at_level("WARNING"):
            await engine._fill_parent_project(res)
        assert res.parent_project_name is None
        assert all("\n" not in r.getMessage() for r in caplog.records)

    async def test_postgres_backend_populated_project_row(self, tmp_path):
        """PostgreSQLBackend.get_project (fake pool, populated row) feeds the lookup."""
        from models.session_models import SessionResult
        from persistence.postgresql import PostgreSQLBackend

        seen = {}

        class _Conn:
            async def fetchrow(self, sql, *args):
                seen["args"] = args
                return {
                    "name": args[0],
                    "parent_name": "dad-lp",
                    "description": None,
                    "created_at": None,
                    "updated_at": None,
                }

        class _Acq:
            async def __aenter__(self):
                return _Conn()

            async def __aexit__(self, *a):
                return False

        class _Pool:
            def acquire(self):
                return _Acq()

        backend = PostgreSQLBackend(dsn="postgresql://localhost/fake_lifecycle_parent")
        backend._pool = _Pool()  # type: ignore[assignment]
        eng = SessionIntelligenceEngine(repository_path=str(tmp_path))
        eng.database = backend
        res = SessionResult(
            session_id="s",
            operation="validate",
            status="success",
            message="x",
            session_data={"project_name": "kid-lp"},
        )
        await eng._fill_parent_project(res)
        assert seen["args"] == ("kid-lp",)
        assert res.parent_project_name == "dad-lp"

    async def test_lookup_failure_does_not_fail_lifecycle(self, engine, tmp_path):
        await _create(engine, tmp_path, "kid-lp")

        async def boom(_name):
            raise RuntimeError("db down")

        engine.database.get_project = boom
        result = await engine.session_manage_lifecycle("validate", session_id=SID)
        assert result.status == "success"
        assert result.parent_project_name is None
