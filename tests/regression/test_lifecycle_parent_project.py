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

    async def test_lookup_failure_does_not_fail_lifecycle(self, engine, tmp_path):
        await _create(engine, tmp_path, "kid-lp")

        async def boom(_name):
            raise RuntimeError("db down")

        engine.database.get_project = boom
        result = await engine.session_manage_lifecycle("validate", session_id=SID)
        assert result.status == "success"
        assert result.parent_project_name is None
