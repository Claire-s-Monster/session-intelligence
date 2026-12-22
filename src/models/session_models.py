"""
Session Intelligence Data Models.

Comprehensive data models for session lifecycle management, execution tracking,
decision logging, analytics, and intelligence operations based on the PRD requirements.
"""

import json
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, computed_field

# Sentinel for "the caller did not tell us where they were working".
# Canonical home (issue #154): this module cannot import from
# core.session_engine (session_engine imports models.session_models), so the
# definition lives here and core.session_engine re-exports it by importing
# from this module, keeping `from core.session_engine import
# UNKNOWN_PROJECT_PATH` working for existing importers.
UNKNOWN_PROJECT_PATH = "_unknown_"

# Issue #241: tag the hook stamps on sessions it auto-creates. Rows created by
# the hook before the fix carry the SERVER's cwd as project_path.
HOOK_BOUND_TAG = "hook-bound"


def server_cwd() -> str:
    """The server process's own cwd -- never a caller fact."""
    return str(Path.cwd().resolve())


def session_tags(metadata: Any) -> list[str]:
    """Tags from a session ``metadata`` dict, JSON string or SessionMetadata."""
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return []
    tags = metadata.get("tags") if isinstance(metadata, dict) else getattr(metadata, "tags", None)
    return list(tags) if isinstance(tags, list) else []


def is_server_cwd_stamped(project_path: str | None, metadata: Any) -> bool:
    """True for a hook-bound session whose path is the server's own cwd (#241)."""
    if not project_path or project_path.rstrip("/") != server_cwd():
        return False
    return HOOK_BOUND_TAG in session_tags(metadata)


def is_healable_path(project_path: str | None, metadata: Any) -> bool:
    """A session path that may be replaced by a caller's real path (#241):
    NULL/''/'_unknown_', or a hook-bound row stamped with the server cwd."""
    if not project_path or project_path == UNKNOWN_PROJECT_PATH:
        return True
    return is_server_cwd_stamped(project_path, metadata)


# Issue #86: max length of the optional one-line `summary` on decisions and
# learnings. MUST match ENTRY_CLIP in the SessionStart hook.
SUMMARY_MAX_CHARS = 100


def normalize_summary(summary: str | None) -> str | None:
    """Strip a summary; empty -> None; reject (never truncate) if too long."""
    if summary is None:
        return None
    stripped = summary.strip()
    if not stripped:
        return None
    if len(stripped) > SUMMARY_MAX_CHARS:
        raise ValueError(
            f"summary must be at most {SUMMARY_MAX_CHARS} characters "
            f"(got {len(stripped)}); shorten it or omit it"
        )
    return stripped


# Issue #108: internal hook-driven pseudo-agents that never report a real
# `agent_type`. Canonical home (issue #208): shared by core.session_engine and
# the persistence layer (persistence cannot import core), and re-exported from
# core.session_engine for existing importers. They are hook-side record-keeping
# containers that never receive agent_stop, so a RUNNING one is closed as
# INDETERMINATE rather than ABANDONED and kept out of duration averages.
INTERNAL_AGENT_NAMES = frozenset({"task-manager", "bash-executor"})


def display_agent_key(agent_type: str | None, agent_name: str | None) -> str:
    """Grouping/display key for an agent run.

    agent_name is per-run (hook agent id) and must stay so for start/stop
    pairing; stats and listings group by the real agent type instead.
    """
    if agent_name in INTERNAL_AGENT_NAMES:
        return str(agent_name)
    if agent_type and agent_type not in {"unknown", "internal"}:
        return agent_type
    return agent_name or "unknown"


# ===== ENUMS =====


class SessionStatus(StrEnum):
    """Session status enumeration."""

    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    RECOVERED = "recovered"
    ABANDONED = "abandoned"  # Issue #69: reaped for staleness, never explicitly finalized


class ExecutionStatus(StrEnum):
    """Execution step status enumeration."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    ERROR = "error"
    SKIPPED = "skipped"
    ABANDONED = "abandoned"  # Issue #70: never reported agent_stop; distinct from ERROR
    INDETERMINATE = "indeterminate"  # Issue #138: agent_stop reported no parseable outcome


# Issue #255: statuses that count as a finished invocation in get_agent_stats
# (both backends). Includes the legacy 'completed'/'failed' spellings the stats
# aggregation has always accepted. 'indeterminate' and 'abandoned' are
# terminal but excluded separately; 'pending'/'running' (and anything else
# unrecognised) are in progress and reported via "in_progress".
TERMINAL_EXECUTION_STATUSES = frozenset(
    {
        ExecutionStatus.SUCCESS.value,
        ExecutionStatus.ERROR.value,
        ExecutionStatus.SKIPPED.value,
        "completed",
        "failed",
    }
)


class ImpactLevel(StrEnum):
    """Decision impact level enumeration."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PatternType(StrEnum):
    """Pattern analysis type enumeration."""

    EXECUTION = "execution"
    ERROR = "error"
    PERFORMANCE = "performance"
    WORKFLOW = "workflow"


class WorkflowType(StrEnum):
    """Workflow type enumeration."""

    TDD = "tdd"
    ATOMIC = "atomic"
    QUALITY = "quality"
    PRIME = "prime"
    CUSTOM = "custom"


class DashboardType(StrEnum):
    """Dashboard view type enumeration."""

    OVERVIEW = "overview"
    PERFORMANCE = "performance"
    AGENTS = "agents"
    DECISIONS = "decisions"
    HEALTH = "health"


class AnalysisScope(StrEnum):
    """Pattern analysis scope enumeration."""

    CURRENT = "current"
    RECENT = "recent"
    HISTORICAL = "historical"
    ALL = "all"


class ExecutionMode(StrEnum):
    """Agent execution mode enumeration."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    ADAPTIVE = "adaptive"


class OptimizationLevel(StrEnum):
    """Optimization level enumeration."""

    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"


# ===== CORE SESSION MODELS =====


class SessionMetadata(BaseModel):
    """Session metadata and configuration."""

    session_type: str
    environment: str
    user: str
    git_branch: str | None = None
    git_commit: str | None = None
    parent_session: str | None = None
    recovery_from: str | None = None
    tags: list[str] = Field(default_factory=list)
    custom_attributes: dict[str, Any] = Field(default_factory=dict)


class PerformanceMetrics(BaseModel):
    """Session performance metrics."""

    total_execution_time_ms: int = 0
    agents_executed: int = 0
    successful_executions: int = 0
    failed_executions: int = 0
    # Terminal outcomes excluded from efficiency_score's denominator (issue
    # #168): ABANDONED and INDETERMINATE executions are neither a success
    # nor a failure, so they are reported here so a reader can see how many
    # terminal executions the score's denominator leaves out. Derived in
    # _recompute_derived_metrics, never incremented directly.
    abandoned_executions: int = 0
    indeterminate_executions: int = 0
    # None means "never measured" (no completed agent executions to derive
    # from); 0.0 means "measured as zero". Derived in
    # _recompute_derived_metrics, never incremented directly.
    average_execution_time_ms: float | None = None
    commands_executed: int | None = None  # None = never measured (#201)
    decisions_made: int = 0
    # None means "never measured" (no terminal successful/failed executions
    # recorded yet); 0.0 means "measured as zero percent". Derived in
    # _recompute_derived_metrics, never incremented directly.
    efficiency_score: float | None = None


class HealthStatus(BaseModel):
    """Session health status."""

    overall_score: float = Field(default=100.0, ge=0.0, le=100.0)
    continuity_valid: bool = True
    files_valid: bool = True
    state_consistent: bool = True
    agents_healthy: bool = True
    last_health_check: datetime | None = None
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CommandExecution(BaseModel):
    """Command execution details."""

    command: str
    started: datetime
    completed: datetime | None = None
    duration_ms: int = 0
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    success: bool = True


class FileOperation(BaseModel):
    """File operation tracking for session notebooks."""

    session_id: str
    timestamp: datetime
    operation: str  # create, edit, delete, read
    file_path: str
    lines_added: int = 0
    lines_removed: int = 0
    summary: str | None = None
    tool_name: str | None = None


class Pattern(BaseModel):
    """Detected execution pattern."""

    pattern_id: str
    pattern_type: PatternType
    description: str
    frequency: int = 1
    confidence: float = Field(ge=0.0, le=1.0)
    impact: str = "neutral"  # positive, neutral, negative


class Optimization(BaseModel):
    """Available optimization suggestion."""

    optimization_id: str
    description: str
    potential_impact: str
    effort_level: str = "medium"  # low, medium, high
    confidence: float = Field(ge=0.0, le=1.0)
    implementation_hints: list[str] = Field(default_factory=list)


class ExecutionStep(BaseModel):
    """Detailed execution step tracking."""

    step_id: str
    step_number: int
    agent: str
    operation: str
    description: str
    tools_used: list[str] = Field(default_factory=list)
    commands_executed: list[CommandExecution] = Field(default_factory=list)
    started: datetime
    completed: datetime | None = None
    duration_ms: int = 0
    status: ExecutionStatus = ExecutionStatus.PENDING
    result: str | None = None
    error: str | None = None
    patterns_detected: list[Pattern] = Field(default_factory=list)
    optimizations_available: list[Optimization] = Field(default_factory=list)


# ===== AGENT AND WORKFLOW MODELS =====


class AgentContext(BaseModel):
    """Agent execution context."""

    session_id: str
    project_path: str
    working_directory: str
    environment_variables: dict[str, str] = Field(default_factory=dict)
    configuration: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[str] = Field(default_factory=list)


class AgentPerformance(BaseModel):
    """Agent performance metrics."""

    total_execution_time_ms: int = 0
    successful_steps: int = 0
    failed_steps: int = 0
    tools_used_count: int = 0
    commands_executed_count: int = 0
    average_step_time_ms: float = 0.0
    efficiency_score: float = 0.0


class AgentError(BaseModel):
    """Agent execution error details."""

    error_id: str
    timestamp: datetime
    error_type: str
    error_message: str
    stack_trace: str | None = None
    step_id: str | None = None
    recovery_attempted: bool = False
    recovery_successful: bool = False


class AgentExecution(BaseModel):
    """Agent execution tracking."""

    agent_name: str
    agent_type: str
    execution_id: str
    started: datetime
    completed: datetime | None = None
    last_seen_at: datetime | None = None
    status: ExecutionStatus = ExecutionStatus.RUNNING
    execution_steps: list[ExecutionStep] = Field(default_factory=list)
    context: AgentContext
    dependencies: list[str] = Field(default_factory=list)
    performance: AgentPerformance = Field(default_factory=AgentPerformance)
    errors: list[AgentError] = Field(default_factory=list)


class StateMachine(BaseModel):
    """Workflow state machine representation."""

    current_state: str
    available_transitions: list[str] = Field(default_factory=list)
    state_data: dict[str, Any] = Field(default_factory=dict)
    transition_history: list[dict[str, Any]] = Field(default_factory=list)


class ParallelExecution(BaseModel):
    """Parallel execution tracking."""

    execution_id: str
    agents: list[str]
    started: datetime
    completed: datetime | None = None
    status: ExecutionStatus = ExecutionStatus.RUNNING
    coordination_data: dict[str, Any] = Field(default_factory=dict)


class WorkflowState(BaseModel):
    """Workflow state management."""

    workflow_type: WorkflowType
    current_phase: str
    phases_completed: list[str] = Field(default_factory=list)
    parallel_executions: list[ParallelExecution] = Field(default_factory=list)
    state_machine: StateMachine
    optimizations_applied: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


# ===== DECISION MODELS =====


class DecisionContext(BaseModel):
    """Decision context and rationale."""

    session_id: str
    agent_name: str | None = None
    workflow_phase: str | None = None
    project_state: dict[str, Any] = Field(default_factory=dict)
    available_options: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


class DecisionOutcome(BaseModel):
    """Decision outcome tracking."""

    outcome_id: str
    timestamp: datetime
    actual_result: str
    expected_result: str
    success: bool
    impact_measured: str | None = None
    lessons_learned: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    """Decision tracking and analysis."""

    decision_id: str
    timestamp: datetime
    description: str
    rationale: str | None = None
    context: DecisionContext
    impact_level: ImpactLevel = ImpactLevel.MEDIUM
    related_decisions: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    outcomes: list[DecisionOutcome] = Field(default_factory=list)
    supersedes: str | None = None
    summary: str | None = None


# ===== ANALYTICS AND INTELLIGENCE MODELS =====


class Recommendation(BaseModel):
    """Optimization recommendation."""

    recommendation_id: str
    description: str
    rationale: str
    impact_estimate: str
    effort_estimate: str
    confidence: float = Field(ge=0.0, le=1.0)
    implementation_steps: list[str] = Field(default_factory=list)


class PatternAnalysis(BaseModel):
    """Pattern analysis results."""

    pattern_id: str
    pattern_type: PatternType
    frequency: int
    sessions_affected: list[str] = Field(default_factory=list)
    agents_involved: list[str] = Field(default_factory=list)
    description: str
    impact: str = "neutral"  # positive, neutral, negative
    recommendations: list[Recommendation] = Field(default_factory=list)
    learning_confidence: float = Field(ge=0.0, le=1.0)


class Bottleneck(BaseModel):
    """Performance bottleneck identification."""

    bottleneck_id: str
    description: str
    location: str  # agent, workflow, command, etc.
    impact_score: float = Field(ge=0.0, le=10.0)
    frequency: int = 0
    suggested_fixes: list[str] = Field(default_factory=list)


class PredictedIssue(BaseModel):
    """Predicted issue based on patterns."""

    issue_id: str
    description: str
    probability: float = Field(ge=0.0, le=1.0)
    potential_impact: ImpactLevel = ImpactLevel.MEDIUM
    prevention_steps: list[str] = Field(default_factory=list)
    early_warning_signs: list[str] = Field(default_factory=list)


class LearningInsight(BaseModel):
    """Machine learning insight."""

    insight_id: str
    description: str
    model_confidence: float = Field(ge=0.0, le=1.0)
    data_points_used: int = 0
    actionable_recommendations: list[str] = Field(default_factory=list)
    validation_status: str = "pending"  # pending, validated, rejected


class Trend(BaseModel):
    """Cross-session trend analysis."""

    trend_id: str
    description: str
    trend_direction: str  # improving, declining, stable
    trend_strength: float = Field(ge=0.0, le=1.0)
    time_period: str
    data_points: list[dict[str, Any]] = Field(default_factory=list)


class SessionIntelligence(BaseModel):
    """Session intelligence analytics."""

    session_id: str
    efficiency_score: float = Field(ge=0.0, le=100.0)
    patterns_detected: list[PatternAnalysis] = Field(default_factory=list)
    bottlenecks: list[Bottleneck] = Field(default_factory=list)
    optimization_opportunities: list[Optimization] = Field(default_factory=list)
    predicted_issues: list[PredictedIssue] = Field(default_factory=list)
    learning_insights: list[LearningInsight] = Field(default_factory=list)
    cross_session_trends: list[Trend] = Field(default_factory=list)


class CommandAlternative(BaseModel):
    """Command alternative suggestion."""

    alternative_command: str
    expected_improvement: str
    risk_level: str = "low"  # low, medium, high
    compatibility_notes: list[str] = Field(default_factory=list)


class CommandAnalysis(BaseModel):
    """Command execution analysis."""

    command: str
    frequency: int = 0
    average_duration_ms: float = 0.0
    success_rate: float = Field(ge=0.0, le=1.0)
    error_patterns: list[str] = Field(default_factory=list)
    inefficiency_score: float = Field(ge=0.0, le=10.0)
    alternatives: list[CommandAlternative] = Field(default_factory=list)
    optimization_impact: str = "none"


# ===== MAIN SESSION MODEL =====


class Session(BaseModel):
    """Complete session representation."""

    id: str
    started: datetime
    completed: datetime | None = None
    last_seen_at: datetime | None = None
    mode: str = "local"  # local, remote, hybrid
    project_name: str
    project_path: str
    session_name: str | None = None
    status: SessionStatus = SessionStatus.ACTIVE
    metadata: SessionMetadata
    agents_executed: list[AgentExecution] = Field(default_factory=list)
    decisions: list[Decision] = Field(default_factory=list)
    workflow_state: WorkflowState | None = None
    health_status: HealthStatus = Field(default_factory=HealthStatus)
    performance_metrics: PerformanceMetrics = Field(default_factory=PerformanceMetrics)


# ===== RESULT MODELS FOR MCP FUNCTIONS =====


class SessionResult(BaseModel):
    """Result from session lifecycle management."""

    session_id: str
    operation: str
    status: str
    message: str
    session_data: Session | dict[str, Any] | None = None
    recovery_options: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    # Issue #241: "caller" | "derived" | "unknown" -- who supplied project_path.
    project_path_source: str | None = None
    # Issue #281 (create only): [{kind, message}], and the old scope plus
    # per-table row counts when rebind_project moved the session.
    # parent_project_name: on create, the parent echoed back (or applied); on
    # other lifecycle operations, looked up from the projects table (null if none).
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    parent_project_name: str | None = None
    moved_from: dict[str, str | None] | None = None
    moved_counts: dict[str, int] | None = None
    # Issue #284: the session this one replaced and how it started (null if none);
    # set on every lifecycle result that carries a session.
    previous_session_id: str | None = None
    start_source: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def project_path_derived(self) -> bool:
        """True iff the server inferred project_path (project_path_source ==
        "derived"). When project_path_source is unset (legacy callers) falls
        back to the issue #154 meaning: False iff session_data.project_path is
        the UNKNOWN_PROJECT_PATH sentinel (such a row is not project-recallable;
        #120 matches project_path exactly), True when session_data is absent."""
        if self.project_path_source is not None:
            return self.project_path_source == "derived"
        if self.session_data is None:
            return True
        if isinstance(self.session_data, dict):
            return self.session_data.get("project_path") != UNKNOWN_PROJECT_PATH
        return self.session_data.project_path != UNKNOWN_PROJECT_PATH


class ExecutionTrackingResult(BaseModel):
    """Result from execution tracking."""

    step_id: str
    session_id: str
    agent_name: str
    status: str
    patterns_detected: list[Pattern] = Field(default_factory=list)
    optimizations: list[Optimization] = Field(default_factory=list)
    performance_impact: str | None = None


class CoordinationResult(BaseModel):
    """Result from agent coordination."""

    coordination_id: str
    session_id: str
    execution_plan: dict[str, Any]
    timing_estimate: int = 0  # estimated duration in ms
    dependency_resolution: list[str] = Field(default_factory=list)
    parallel_execution_groups: list[list[str]] = Field(default_factory=list)


class DecisionResult(BaseModel):
    """Result from decision logging."""

    decision_id: str
    session_id: str
    impact_analysis: dict[str, Any] = Field(default_factory=dict)
    linked_decisions: list[str] = Field(default_factory=list)
    predicted_outcomes: list[str] = Field(default_factory=list)
    supersedes: str | None = None
    # Issue #98: the scope the decision was actually bound to.
    project_name: str | None = None
    project_path: str | None = None
    # Issue #89: non-blocking near-duplicate warnings.
    warnings: list[dict[str, Any]] = Field(default_factory=list)


class PatternAnalysisResult(BaseModel):
    """Result from pattern analysis."""

    analysis_id: str
    scope: AnalysisScope
    patterns: list[PatternAnalysis] = Field(default_factory=list)
    trends: list[Trend] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    learning_model_updated: bool = False


class SessionHealthResult(BaseModel):
    """Result from session health monitoring."""

    session_id: str
    health_score: float = Field(ge=0.0, le=100.0)
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(
        default_factory=list, description="Non-fatal findings that lower the score"
    )
    recovery_actions: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    auto_recovery_attempted: bool = False


class WorkflowResult(BaseModel):
    """Result from workflow orchestration."""

    workflow_id: str
    session_id: str
    execution_plan: dict[str, Any]
    state: WorkflowState
    progress: dict[str, Any] = Field(default_factory=dict)
    optimizations: list[str] = Field(default_factory=list)


class CommandAnalysisResult(BaseModel):
    """Result from command analysis."""

    session_id: str
    analysis_period: str
    patterns: list[str] = Field(default_factory=list)
    inefficiencies: list[str] = Field(default_factory=list)
    suggestions: list[CommandAlternative] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)


class MissingFunctionResult(BaseModel):
    """Result from missing function tracking."""

    session_id: str
    functions: list[str] = Field(default_factory=list)
    priorities: dict[str, int] = Field(default_factory=dict)
    suggestions: list[str] = Field(default_factory=list)
    impact: dict[str, str] = Field(default_factory=dict)


class DashboardResult(BaseModel):
    """Result from dashboard generation."""

    dashboard_type: DashboardType
    session_id: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    visualizations: list[dict[str, Any]] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    real_time_data: bool = False


# ===== SESSION NOTEBOOK MODELS =====


class SessionSummary(BaseModel):
    """Session summary for notebook generation."""

    session_id: str
    title: str
    summary_markdown: str
    key_changes: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    created_at: str


class NotebookSection(BaseModel):
    """A section of the session notebook."""

    heading: str
    content: str
    level: int = 2  # Markdown heading level (##, ###, etc.)


class SessionNotebook(BaseModel):
    """Complete session notebook/summary document."""

    session_id: str
    title: str
    created_at: str
    project_name: str
    project_path: str
    duration_minutes: float
    sections: list[NotebookSection] = Field(default_factory=list)
    summary_markdown: str
    # Caller-authored narrative, stored verbatim and never regenerated.
    # Distinct from summary_markdown, which is a regenerated snapshot of
    # the compiled sections (issue #106).
    authored_body: str | None = None
    key_changes: list[str] = Field(default_factory=list)
    agents_used: list[str] = Field(default_factory=list)
    decisions_made: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class NotebookResult(BaseModel):
    """Result from session_create_notebook tool."""

    session_id: str
    status: str
    notebook: SessionNotebook | None = None
    markdown_output: str = ""
    file_path: str | None = None
    # One of "written", "skipped: save_to_file=false",
    # "skipped: filesystem persistence disabled", or "failed: {error}"
    # (issue #128) -- explicit reporting of why file_path may be None,
    # rather than leaving the caller to guess.
    file_status: str | None = None
    search_indexed: bool = False
    message: str = ""
    # Issue #241: non-blocking notes (e.g. project_path_mismatch).
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    # Issue #241: "caller" | "derived" | "unknown" -- who supplied project_path.
    project_path_source: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def project_path_derived(self) -> bool:
        """True iff the server inferred project_path (project_path_source ==
        "derived"). When project_path_source is unset (legacy callers) falls
        back to the issue #154 meaning: False iff notebook.project_path is the
        UNKNOWN_PROJECT_PATH sentinel, True when notebook is absent."""
        if self.project_path_source is not None:
            return self.project_path_source == "derived"
        if self.notebook is None:
            return True
        return self.notebook.project_path != UNKNOWN_PROJECT_PATH


class SearchResult(BaseModel):
    """Result from session search."""

    session_id: str
    # Issue #207: learnings-type rows carry the learning id here (session_id is
    # kept for compatibility but mislabels it); None for other search types.
    learning_id: str | None = None
    title: str | None = None
    snippet: str = ""
    relevance: float = 0.0
    project_name: str | None = None
    project_path: str | None = None
    started_at: str | None = None
    tags: list[str] = Field(default_factory=list)
    # Issue #86: headline of a decision/learning row (decisions/learnings search
    # types only; fulltext rows have their own session summary, not exposed here).
    summary: str | None = None


class SearchResults(BaseModel):
    """Collection of search results."""

    query: str
    total_results: int
    results: list[SearchResult] = Field(default_factory=list)


# ===== KNOWLEDGE SYSTEM MODELS =====


class LearningCategory(StrEnum):
    """Learning category enumeration."""

    ERROR_FIX = "error_fix"
    PATTERN = "pattern"
    PREFERENCE = "preference"
    WORKFLOW = "workflow"


class ErrorCategory(StrEnum):
    """Error category enumeration."""

    COMPILE = "compile"
    RUNTIME = "runtime"
    CONFIG = "config"
    DEPENDENCY = "dependency"
    TEST = "test"
    LINT = "lint"


class ProjectLearning(BaseModel):
    """Project-specific learning record."""

    id: str
    project_path: str
    category: LearningCategory
    trigger_context: str | None = None
    learning_content: str
    source_session_id: str | None = None
    success_count: int = 1
    failure_count: int = 0
    last_used: str | None = None
    promoted_to_universal: bool = False
    created_at: str
    supersedes: str | None = None
    summary: str | None = None


class LearningResult(BaseModel):
    """Result of a learning operation."""

    id: str
    status: str
    message: str = ""
    learning: ProjectLearning | None = None
    # Issue #89: non-blocking near-duplicate warnings.
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    # Issue #241: "caller" | "derived" | "unknown" -- who supplied project_path.
    project_path_source: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def project_path_derived(self) -> bool:
        """True iff the server inferred project_path (project_path_source ==
        "derived"). When project_path_source is unset (legacy callers) falls
        back to the issue #154 meaning: False iff learning.project_path is the
        UNKNOWN_PROJECT_PATH sentinel, True when learning is absent."""
        if self.project_path_source is not None:
            return self.project_path_source == "derived"
        if self.learning is None:
            return True
        return self.learning.project_path != UNKNOWN_PROJECT_PATH


class LearningsQueryResult(BaseModel):
    """Result of querying learnings."""

    project_path: str
    category: str | None = None
    total_count: int
    learnings: list[ProjectLearning] = Field(default_factory=list)


class ErrorSolution(BaseModel):
    """Error→Solution mapping."""

    id: str
    error_pattern: str
    error_hash: str | None = None
    error_category: ErrorCategory | None = None
    solution_steps: list[str] = Field(default_factory=list)
    context_requirements: dict[str, Any] | None = None
    success_rate: float = 1.0
    usage_count: int = 1
    project_path: str | None = None  # None = universal
    source_session_id: str | None = None
    created_at: str
    last_used: str | None = None


class SolutionResult(BaseModel):
    """Result of a solution operation."""

    id: str
    status: str
    error_hash: str | None = None
    message: str = ""
    solution: ErrorSolution | None = None


class SolutionSearchResult(BaseModel):
    """Result of searching for solutions."""

    error_text: str
    total_found: int
    solutions: list[ErrorSolution] = Field(default_factory=list)
    project_specific_count: int = 0
    universal_count: int = 0
    learnings: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Matching project learnings; inherited ones carry inherited_from",
    )
    inherited_count: int = 0
    ancestors: list[str] = Field(default_factory=list)
    degraded: bool = Field(
        default=False,
        description=(
            "True when the search did not run or its results are incomplete; see degraded_reason"
        ),
    )
    degraded_reason: str | None = Field(
        default=None,
        description="Why the result is degraded (truncated), or None",
    )


# ===== AGENT SYSTEM MODELS =====
# Models for sub-agent registry, decisions, learnings, and notebooks
# These persist globally across ALL sessions (not session-scoped)


class Agent(BaseModel):
    """Agent registry entry for tracking sub-agents globally."""

    id: str
    name: str
    agent_type: str  # meta, domain, specialized, etc.
    display_name: str | None = None
    description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    capabilities: list[str] = Field(default_factory=list)
    first_seen_at: str | None = None
    last_active_at: str | None = None
    total_executions: int = 0
    total_decisions: int = 0
    total_learnings: int = 0
    total_notebooks: int = 0
    is_active: bool = True


class AgentRegistrationResult(BaseModel):
    """Result of registering an agent."""

    agent_id: str
    name: str
    status: str  # created, updated, exists
    message: str


class AgentDecision(BaseModel):
    """Agent decision record for tracking decisions globally."""

    id: str
    agent_id: str
    decision_type: str  # architecture, implementation, pattern, etc.
    context: str
    decision: str
    reasoning: str | None = None
    alternatives: list[str] = Field(default_factory=list)
    confidence: float = 0.8
    outcome: str | None = None
    outcome_success: bool | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None


class AgentDecisionResult(BaseModel):
    """Result of logging an agent decision."""

    decision_id: str
    agent_id: str
    status: str
    message: str


class AgentLearning(BaseModel):
    """Agent learning record for tracking learnings globally."""

    id: str
    agent_id: str
    learning_type: str  # pattern, anti-pattern, technique, preference, etc.
    title: str
    content: str
    source_context: str | None = None
    applicability: list[str] = Field(default_factory=list)
    confidence: float = 0.8
    times_applied: int = 0
    success_rate: float = 0.0
    tags: list[str] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None


class AgentLearningResult(BaseModel):
    """Result of logging an agent learning."""

    learning_id: str
    agent_id: str
    status: str
    message: str


class AgentNotebook(BaseModel):
    """Agent notebook record for tracking agent-specific notebooks globally."""

    id: str
    agent_id: str
    title: str
    summary: str | None = None
    content: str
    notebook_type: str = "execution"  # execution, research, learning
    context: dict[str, Any] = Field(default_factory=dict)
    decisions_referenced: list[str] = Field(default_factory=list)
    learnings_referenced: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None


class AgentNotebookResult(BaseModel):
    """Result of creating an agent notebook."""

    notebook_id: str
    agent_id: str
    title: str
    status: str
    message: str
