"""Fixtures for the round-table board tests: every test runs on SQLite and PostgreSQL."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from core.board_engine import BoardEngine
from persistence.board_store import BOARD_TABLES
from persistence.postgresql import PostgreSQLBackend
from persistence.sqlite import SQLiteBackend


class Clock:
    """Controllable clock injected into BoardEngine."""

    def __init__(self) -> None:
        self.t = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kwargs: float) -> None:
        self.t += timedelta(**kwargs)


async def wipe_board_tables(backend: Any) -> None:
    async with backend.board_tx() as tx:
        for table in BOARD_TABLES:
            await tx.execute(f"DELETE FROM {table}")  # noqa: S608


@pytest.fixture(params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgresql)])
async def db(request, tmp_path):
    """Initialised backend; PostgreSQL is skipped when no test DSN is available."""
    if request.param == "sqlite":
        backend: Any = SQLiteBackend(str(tmp_path / "board.db"))
    else:
        dsn = os.environ.get("POSTGRES_DSN")
        if not dsn:
            pytest.skip("POSTGRES_DSN not set; PostgreSQL not available")
        backend = PostgreSQLBackend(dsn=dsn)
    await backend.initialize()
    if request.param == "postgresql":
        await wipe_board_tables(backend)
    yield backend
    if request.param == "postgresql":
        await wipe_board_tables(backend)
    await backend.close()


@pytest.fixture
def clock() -> Clock:
    return Clock()


class AutoSecretEngine(BoardEngine):
    """Engine that replays the secret board_register issued to a uuid.

    Most board tests are about boards, not caller identity, and re-send bare
    callers after registering. This keeps them terse; test_board_secret.py
    uses the plain engine (`raw_board`) and sends secrets explicitly.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.issued: dict[str, str] = {}

    async def board_register(self, caller: dict[str, Any]) -> dict[str, Any]:
        out = await super().board_register(caller=caller)
        if "secret" in out:
            self.issued[caller["session_uuid"]] = out["secret"]
        return out

    async def _verify_secret(self, tx: Any, uuid: str, secret: str | None, **kwargs: Any) -> None:
        await super()._verify_secret(tx, uuid, secret or self.issued.get(uuid), **kwargs)


@pytest.fixture
def board(db, clock) -> AutoSecretEngine:
    return AutoSecretEngine(lambda: db, now=clock)


@pytest.fixture
def raw_board(db, clock) -> BoardEngine:
    return BoardEngine(lambda: db, now=clock)


def make_caller(name: str, ref: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"session_uuid": str(uuid.uuid4()), "session_name": name}
    if ref:
        out["session_ref"] = ref
    return out


async def rows(db: Any, sql: str, *args: Any) -> list[dict[str, Any]]:
    async with db.board_tx() as tx:
        return await tx.fetch(sql, *args)
