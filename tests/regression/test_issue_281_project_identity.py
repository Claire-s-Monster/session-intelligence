"""Regression tests for #281 (server side): project identity on create.

S1 latest session_name wins on create-adopt; S2 parent_project_name on create;
S3 rebind_project moves an adopted session and its old-scope entries; S4
linked-worktree naming (real temporary git repositories).

SQLite is exercised for real; PostgreSQL SQL through a fake asyncpg connection.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from core.project_naming import (
    _derive_cached,
    _name_tokens,
    derive_project_identity,
    derive_project_name,
)
from core.session_engine import SessionIntelligenceEngine
from lean_mcp_interface import LeanMCPInterface
from persistence.postgresql import PostgreSQLBackend
from persistence.sqlite import SQLiteBackend

OLD = "proj-old-281"
NEW = "proj-new-281"
SID = "native-uuid-281"


@pytest.fixture
async def engine(tmp_path):
    eng = SessionIntelligenceEngine(repository_path=str(tmp_path))
    eng.database = SQLiteBackend(str(tmp_path / "test.db"))
    await eng.database.initialize()
    yield eng
    await eng.database.close()


@pytest.fixture
def paths(tmp_path):
    a, b = tmp_path / "wt-old", tmp_path / "wt-new"
    a.mkdir()
    b.mkdir()
    return str(a), str(b)


async def _rows(engine, sql, args=()):
    cursor = await engine.database._ensure_connected().execute(sql, args)
    return [dict(r) for r in await cursor.fetchall()]


async def _seed_session(engine, path):
    created = await engine.session_manage_lifecycle(
        "create", project_name=OLD, project_path=path, session_id=SID
    )
    assert created.status == "success"
    return created


# --------------------------------------------------------------------- S1


@pytest.mark.regression
class TestSessionNameLatestWins:
    async def test_rename_on_adopt_replaces_and_reports(self, engine, paths):
        await _seed_session(engine, paths[0])
        await engine.session_manage_lifecycle("create", session_id=SID, session_name="first")
        renamed = await engine.session_manage_lifecycle(
            "create", session_id=SID, session_name="second"
        )
        assert "renamed session_name 'first' -> 'second'" in renamed.message
        assert (await engine.database.get_session(SID))["session_name"] == "second"

    async def test_same_or_empty_name_changes_nothing(self, engine, paths):
        await _seed_session(engine, paths[0])
        await engine.session_manage_lifecycle("create", session_id=SID, session_name="keep")
        same = await engine.session_manage_lifecycle("create", session_id=SID, session_name="keep")
        assert "renamed" not in same.message
        await engine.session_manage_lifecycle("create", session_id=SID, session_name="")
        assert (await engine.database.get_session(SID))["session_name"] == "keep"

    async def test_schema_documents_latest_wins(self, engine):
        props = LeanMCPInterface(engine).tool_registry["session_manage_lifecycle"]["schema"][
            "properties"
        ]
        assert "replaces" in props["session_name"]["description"]
        assert props["rebind_project"]["type"] == "boolean"
        assert props["parent_project_name"]["type"] == "string"


# --------------------------------------------------------------------- S2


@pytest.mark.regression
class TestParentProjectName:
    async def test_parent_set_on_new_session_and_echoed(self, engine, paths):
        created = await engine.session_manage_lifecycle(
            "create",
            project_name="kid-281",
            project_path=paths[0],
            parent_project_name="dad-281",
        )
        assert created.status == "success"
        assert created.parent_project_name == "dad-281"
        assert created.warnings == []
        assert await engine.database.get_project_ancestors("kid-281") == ["dad-281"]

    async def test_parent_set_on_adopt_is_idempotent(self, engine, paths):
        await _seed_session(engine, paths[0])
        for _ in range(2):
            out = await engine.session_manage_lifecycle(
                "create", session_id=SID, parent_project_name="dad-281"
            )
            assert out.warnings == []
            assert out.parent_project_name == "dad-281"
        assert await engine.database.get_project_ancestors(OLD) == ["dad-281"]

    async def test_parent_equal_to_project_is_skipped(self, engine, paths):
        await _seed_session(engine, paths[0])
        out = await engine.session_manage_lifecycle(
            "create", session_id=SID, parent_project_name=OLD
        )
        assert out.warnings == []
        assert await engine.database.get_project_ancestors(OLD) == []

    async def test_cycle_becomes_warning_and_create_succeeds(self, engine, paths):
        await engine.session_manage_lifecycle(
            "create", project_name="a-281", project_path=paths[0], parent_project_name="b-281"
        )
        out = await engine.session_manage_lifecycle(
            "create", project_name="b-281", project_path=paths[1], parent_project_name="a-281"
        )
        assert out.status == "success"
        assert [w["kind"] for w in out.warnings] == ["parent_project_rejected"]
        assert "cycle" in out.warnings[0]["message"]
        assert await engine.database.get_project_ancestors("b-281") == []


# --------------------------------------------------------------------- S3


async def _seed_scoped_entries(engine, path):
    """Decisions (one overridden to OLD, one elsewhere, one following the
    session), a learning and a notebook override, all on SID."""
    for text in ("d-old-override", "d-elsewhere", "d-follows"):
        await engine.session_log_decision(text, session_id=SID)
    await engine.session_log_learning(
        category="pattern",
        learning_content="learn-281",
        trigger_context="trig-281",
        session_id=SID,
    )
    await engine.session_create_notebook_async(session_id=SID, title="nb-281", body="b")
    ids = {r["description"]: r["id"] for r in await _rows(engine, "SELECT * FROM decisions")}
    db = engine.database
    await db.transfer_entries(
        target_project_name=OLD,
        target_project_path=path,
        decision_ids=[ids["d-old-override"]],
        notebook_session_ids=[SID],
        dry_run=False,
    )
    await db.transfer_entries(
        target_project_name="elsewhere-281", decision_ids=[ids["d-elsewhere"]], dry_run=False
    )


@pytest.mark.regression
class TestRebindProject:
    async def test_rebind_moves_row_and_old_scope_entries(self, engine, paths):
        path_old, path_new = paths
        await _seed_session(engine, path_old)
        await _seed_scoped_entries(engine, path_old)

        out = await engine.session_manage_lifecycle(
            "create",
            session_id=SID,
            project_name=NEW,
            project_path=path_new,
            rebind_project=True,
        )
        assert out.status == "success"
        assert out.moved_from == {"project_name": OLD, "project_path": path_old}
        assert out.moved_counts == {
            "decisions": 1,
            "session_summaries": 1,
            "project_learnings": 1,
        }
        assert not [w for w in out.warnings if w["kind"] == "project_name_ignored"]

        row = await engine.database.get_session(SID)
        assert (row["project_name"], row["project_path"]) == (NEW, path_new)
        assert out.session_data["project_name"] == NEW

        by_desc = {r["description"]: r for r in await _rows(engine, "SELECT * FROM decisions")}
        assert (by_desc["d-old-override"]["project_name"]) == NEW
        assert by_desc["d-old-override"]["project_path"] == path_new
        assert by_desc["d-elsewhere"]["project_name"] == "elsewhere-281"
        assert by_desc["d-follows"]["project_name"] is None
        (summary,) = await _rows(engine, "SELECT * FROM session_summaries")
        assert (summary["project_name"], summary["project_path"]) == (NEW, path_new)
        (learning,) = await _rows(engine, "SELECT * FROM project_learnings")
        assert (learning["project_name"], learning["project_path"]) == (NEW, path_new)

    async def test_later_writes_with_new_name_match(self, engine, paths):
        await _seed_session(engine, paths[0])
        await engine.session_manage_lifecycle(
            "create", session_id=SID, project_name=NEW, rebind_project=True
        )
        logged = await engine.session_log_decision("after", session_id=SID, project_name=NEW)
        assert logged.session_id == SID
        row = await engine.database.get_session(SID)
        assert (row["project_name"], row["project_path"]) == (NEW, paths[0])

    async def test_other_sessions_entries_do_not_move(self, engine, paths):
        await _seed_session(engine, paths[0])
        other = await engine.session_manage_lifecycle(
            "create", project_name=OLD, project_path=paths[0], session_id="other-281"
        )
        await engine.session_log_learning(
            category="pattern",
            learning_content="other-learn",
            trigger_context="t",
            session_id=other.session_id,
        )
        out = await engine.session_manage_lifecycle(
            "create", session_id=SID, project_name=NEW, rebind_project=True
        )
        assert out.moved_counts["project_learnings"] == 0
        (learning,) = await _rows(engine, "SELECT * FROM project_learnings")
        assert learning["project_name"] == OLD

    async def test_without_flag_warns_and_keeps_project(self, engine, paths):
        await _seed_session(engine, paths[0])
        out = await engine.session_manage_lifecycle(
            "create", session_id=SID, project_name=NEW, project_path=paths[1]
        )
        (warning,) = out.warnings
        assert warning["kind"] == "project_name_ignored"
        assert OLD in warning["message"]
        assert NEW in warning["message"]
        assert "rebind_project=true" in warning["message"]
        assert out.moved_from is None
        assert out.moved_counts is None
        row = await engine.database.get_session(SID)
        assert (row["project_name"], row["project_path"]) == (OLD, paths[0])

    async def test_same_name_is_not_a_rebind(self, engine, paths):
        await _seed_session(engine, paths[0])
        out = await engine.session_manage_lifecycle(
            "create", session_id=SID, project_name=OLD, rebind_project=True
        )
        assert out.warnings == []
        assert out.moved_from is None

    async def test_mismatch_error_on_other_writes_is_not_loosened(self, engine, paths):
        from core.session_engine import SessionBindingError

        await _seed_session(engine, paths[0])
        with pytest.raises(SessionBindingError):
            await engine.session_log_decision("nope", session_id=SID, project_name=NEW)


class _FakeTx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeConn:
    def __init__(self):
        self.calls = []

    def transaction(self):
        return _FakeTx()

    async def fetchrow(self, query, *args):
        self.calls.append((query, args))
        return {"project_name": OLD, "project_path": "/old"}

    async def execute(self, query, *args):
        self.calls.append((query, args))
        return "UPDATE 1" if "sessions SET" in query else "UPDATE 3"


class _FakeAcquire:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *exc):
        return False


class _FakePool:
    def __init__(self, conn):
        self._conn = conn

    def acquire(self):
        return _FakeAcquire(self._conn)


@pytest.mark.regression
class TestRebindPostgresSql:
    async def test_explicit_update_in_one_transaction_with_counts(self):
        backend = PostgreSQLBackend(dsn="postgresql://localhost/fake_issue_281")
        conn = _FakeConn()
        backend._pool = _FakePool(conn)  # type: ignore[assignment]

        counts = await backend.rebind_session_project(SID, NEW, "/new", OLD, "/old")

        assert counts == {"decisions": 3, "session_summaries": 3, "project_learnings": 3}
        lock_sql, lock_args = conn.calls[0]
        assert "FOR UPDATE" in lock_sql  # concurrent rebinds serialize on the row
        assert lock_args == (SID,)
        first_sql, first_args = conn.calls[1]
        assert first_sql.startswith("UPDATE sessions SET project_name = $1")
        assert "ON CONFLICT" not in first_sql
        assert first_args == (NEW, "/new", SID)
        tables = [c[0].split()[1] for c in conn.calls[2:]]
        assert tables == ["decisions", "session_summaries", "project_learnings"]
        for sql, args in conn.calls[2:]:
            assert "project_name = $5" in sql
            assert "project_name IS NULL" in sql  # legacy NULL-name rows follow the move
            assert args == (NEW, "/new", "/old", SID, OLD)
        assert "source_session_id = $4" in conn.calls[4][0]


# --------------------------------------------------------------------- S4

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")


@pytest.fixture(autouse=True)
def _clear_derive_cache():
    _derive_cached.cache_clear()
    yield
    _derive_cached.cache_clear()


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["git", *args],  # noqa: S607
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    )


def _make_repo(tmp_path: Path, remote: str | None, main_folder: str = "development") -> Path:
    main = tmp_path / main_folder
    main.mkdir()
    _git(main, "init", "-q")
    _git(main, "config", "user.email", "t@example.com")
    _git(main, "config", "user.name", "t")
    if remote:
        _git(main, "remote", "add", "origin", remote)
    _git(main, "commit", "-q", "--allow-empty", "-m", "init")
    return main


def _add_worktree(main: Path, tmp_path: Path, folder: str) -> Path:
    wt = tmp_path / folder
    _git(main, "worktree", "add", "-q", "-b", f"b-{folder}", str(wt))
    return wt


@pytest.mark.regression
class TestWorktreeNaming:
    def test_name_tokens(self):
        assert _name_tokens("GHC-reorg_domain.v2") == {"ghc", "reorg", "domain"}
        assert _name_tokens("zig-feedstock-0.17") == {"zig", "feedstock"}

    @needs_git
    @pytest.mark.parametrize(
        ("remote", "folder", "expected"),
        [
            ("https://github.com/o/ghc-feedstock.git", "ghc-reorg-domain", "ghc-reorg-domain"),
            (
                "https://github.com/o/session-intelligence.git",
                "features",
                "session-intelligence-features",
            ),
            ("https://github.com/o/zig-feedstock.git", "zig-feedstock-0.17", "zig-feedstock-0.17"),
            ("https://github.com/o/Some-Repo.git", "SOME-thing", "SOME-thing"),
        ],
    )
    def test_linked_worktree_rule(self, tmp_path, remote, folder, expected):
        main = _make_repo(tmp_path, remote)
        wt = _add_worktree(main, tmp_path, folder)
        repo = remote.rsplit("/", 1)[1].removesuffix(".git")
        assert derive_project_identity(wt) == (expected, repo)
        assert derive_project_name(wt) == expected

    @needs_git
    def test_main_checkout_derives_repo_with_no_parent(self, tmp_path):
        main = _make_repo(tmp_path, "https://github.com/o/some-repo.git")
        _add_worktree(main, tmp_path, "other")
        assert derive_project_identity(main) == ("some-repo", None)

    @needs_git
    def test_no_origin_uses_main_worktree_folder_name(self, tmp_path):
        main = _make_repo(tmp_path, None, main_folder="mainrepo")
        wt = _add_worktree(main, tmp_path, "scratch")
        assert derive_project_identity(wt) == ("mainrepo-scratch", "mainrepo")
        assert derive_project_identity(main) == ("mainrepo", None)

    @needs_git
    def test_override_is_the_repo_part(self, tmp_path):
        main = _make_repo(tmp_path, "https://github.com/o/some-repo.git")
        _git(main, "config", "si.projectName", "custom-name")
        wt = _add_worktree(main, tmp_path, "custom-feature")
        assert derive_project_identity(wt) == ("custom-feature", "custom-name")
        assert derive_project_identity(main) == ("custom-name", None)

    @needs_git
    def test_subdirectory_of_linked_worktree(self, tmp_path):
        main = _make_repo(tmp_path, "https://github.com/o/session-intelligence.git")
        wt = _add_worktree(main, tmp_path, "features")
        sub = wt / "src"
        sub.mkdir()
        assert derive_project_identity(sub) == (
            "session-intelligence-features",
            "session-intelligence",
        )

    def test_non_git_dir_and_missing_path(self, tmp_path):
        plain = tmp_path / "plainfolder"
        plain.mkdir()
        assert derive_project_identity(plain) == ("plainfolder", None)
        assert derive_project_identity(None) == ("_unbound_", None)

    @needs_git
    async def test_create_with_only_linked_path_derives_worktree_name(self, engine, tmp_path):
        main = _make_repo(tmp_path, "https://github.com/o/session-intelligence.git")
        wt = _add_worktree(main, tmp_path, "features")
        created = await engine.session_manage_lifecycle("create", project_path=str(wt))
        assert created.session_data.project_name == "session-intelligence-features"
        # The repository parent is applied even though the caller sent none.
        assert created.parent_project_name == "session-intelligence"
        assert await engine.database.get_project_ancestors("session-intelligence-features") == [
            "session-intelligence"
        ]

    @needs_git
    def test_worktree_folder_equal_to_repo_name_is_not_the_main_project(self, tmp_path):
        main = _make_repo(tmp_path, "https://github.com/o/some-repo.git")
        wt = _add_worktree(main, tmp_path, "some-repo")
        assert derive_project_identity(wt) == ("some-repo-some-repo", "some-repo")


@pytest.mark.regression
class TestReviewFollowUps:
    async def test_create_trims_project_name(self, engine, paths):
        created = await engine.session_manage_lifecycle(
            "create", project_name="  trim-281  ", project_path=paths[0], parent_project_name="p"
        )
        assert created.session_data.project_name == "trim-281"
        assert await engine.database.get_project_ancestors("trim-281") == ["p"]

    async def test_rebind_moves_entries_when_heal_changes_name_first(self, engine, paths):
        """A sentinel-bound session adopted with a new name still moves its entries."""
        created = await engine.session_manage_lifecycle(
            "create", session_id=SID, project_name="_unbound_"
        )
        assert created.status == "success"
        await engine.session_log_learning(
            category="pattern",
            learning_content="unbound-learn",
            trigger_context="t",
            session_id=SID,
        )
        out = await engine.session_manage_lifecycle(
            "create",
            session_id=SID,
            project_name=NEW,
            project_path=paths[1],
            rebind_project=True,
        )
        assert out.moved_from["project_name"] == "_unbound_"
        (learning,) = await _rows(engine, "SELECT * FROM project_learnings")
        assert learning["project_name"] == NEW
