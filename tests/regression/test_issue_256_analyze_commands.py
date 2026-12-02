"""
Regression tests for issue #256: session_analyze_commands was a placeholder
that always returned an empty result.

Verifies command pattern, inefficiency, suggestion and metric analysis over
the commands recorded by session_track_execution.

https://github.com/Claire-s-Monster/session-intelligence/issues/256
"""

import pytest

from core.session_engine import SessionIntelligenceEngine
from persistence.sqlite import SQLiteBackend

SESSION_ID = "9a1f0c52-6b7e-4d2a-8c33-5e0d1f7a2b64"


@pytest.fixture
async def engine(tmp_path, monkeypatch):
    """SessionIntelligenceEngine wired to a fresh in-process SQLite backend."""
    monkeypatch.setenv("SESSION_INTELLIGENCE_AGENT_VALIDATION", "off")

    db = SQLiteBackend(db_path=str(tmp_path / "issue256-commands.db"))
    await db.initialize()

    eng = SessionIntelligenceEngine(
        repository_path=str(tmp_path),
        use_filesystem=False,
        database=db,
    )
    yield eng
    await db.close()


async def _track(engine, command: str, agent_name: str = "agent-a") -> None:
    await engine.session_track_execution(
        session_id=SESSION_ID,
        agent_name=agent_name,
        step_data={"phase": "tool_use", "command": command, "agent_type": "focused"},
    )


async def _seed(engine, commands: list[str]) -> None:
    for command in commands:
        await _track(engine, command)


@pytest.mark.regression
async def test_empty_session_returns_empty_result(engine):
    # Create the session with an execution that records no command text.
    await engine.session_track_execution(
        session_id=SESSION_ID,
        agent_name="agent-a",
        step_data={"phase": "start", "agent_type": "focused"},
    )
    session = await engine._hydrate_session(SESSION_ID)
    assert session is not None  # the session exists; it just has no commands

    result = await engine.session_analyze_commands(session_id=SESSION_ID)
    assert result.session_id == SESSION_ID
    assert result.patterns == []
    assert result.inefficiencies == []
    assert result.suggestions == []
    assert result.metrics == {}
    assert result.analysis_period == "current"


@pytest.mark.regression
async def test_no_session_id_and_no_current_session_is_graceful(engine):
    result = await engine.session_analyze_commands()
    assert result.patterns == []
    assert result.metrics == {}


@pytest.mark.regression
async def test_unknown_session_id_is_graceful(engine):
    result = await engine.session_analyze_commands(session_id="does-not-exist")
    assert result.session_id == "does-not-exist"
    assert result.patterns == []
    assert result.inefficiencies == []
    assert result.suggestions == []
    assert result.metrics == {}


@pytest.mark.regression
async def test_repeated_commands_yield_findings_and_metrics(engine):
    await _seed(engine, ["pytest tests/"] * 4 + ["git status"])

    result = await engine.session_analyze_commands(session_id=SESSION_ID)

    assert "pytest x4" in result.patterns
    assert any("pytest tests/" in i and "4 times" in i for i in result.inefficiencies)
    assert result.suggestions
    assert any("targeted test subset" in s.alternative_command for s in result.suggestions)
    assert result.metrics["total_commands"] == 5.0
    assert result.metrics["unique_commands"] == 2.0
    assert result.metrics["repeat_ratio"] == pytest.approx(0.6)
    assert "commands_per_step" in result.metrics
    assert " to " in result.analysis_period


@pytest.mark.regression
async def test_command_types_filter(engine):
    await _seed(engine, ["pytest tests/"] * 3 + ["git status"] * 2)

    result = await engine.session_analyze_commands(session_id=SESSION_ID, command_types=["git"])

    assert result.metrics["total_commands"] == 2.0
    assert result.patterns == ["git x2", "git status x2"]
    assert any("'git status' run 2 times consecutively" in i for i in result.inefficiencies)
    assert not any("pytest" in i for i in result.inefficiencies)


@pytest.mark.regression
async def test_command_types_git_matches_git_mcp_calls(engine):
    await _seed(engine, ["git_status", "git_log", "pytest tests/"])

    result = await engine.session_analyze_commands(session_id=SESSION_ID, command_types=["git"])

    assert result.metrics["total_commands"] == 2.0


@pytest.mark.regression
async def test_detect_inefficiencies_false_suppresses_section(engine):
    await _seed(engine, ["pytest tests/"] * 4)

    result = await engine.session_analyze_commands(
        session_id=SESSION_ID, detect_inefficiencies=False
    )

    assert result.inefficiencies == []
    assert result.suggestions
    assert result.patterns


@pytest.mark.regression
async def test_suggest_alternatives_false_suppresses_section(engine):
    await _seed(engine, ["pytest tests/"] * 4)

    result = await engine.session_analyze_commands(
        session_id=SESSION_ID, suggest_alternatives=False
    )

    assert result.suggestions == []
    assert result.inefficiencies
    assert result.patterns


@pytest.mark.regression
async def test_default_fields_produce_no_failure_or_timing_findings(engine):
    await _seed(engine, ["ls", "pwd", "ls"])

    result = await engine.session_analyze_commands(session_id=SESSION_ID)

    assert "failure_rate" not in result.metrics
    assert "avg_duration_ms" not in result.metrics
    assert not any("failing" in i or "ms" in i for i in result.inefficiencies)


@pytest.mark.regression
async def test_current_session_used_when_session_id_omitted(engine):
    await _seed(engine, ["pytest tests/"] * 3)
    assert engine._current_session_id == SESSION_ID

    result = await engine.session_analyze_commands()

    assert result.session_id == SESSION_ID
    assert result.metrics["total_commands"] == 3.0
