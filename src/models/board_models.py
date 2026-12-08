"""Pydantic models for the round-table board (tool inputs and outputs)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .session_models import SUMMARY_MAX_CHARS

BOARD_POST_KINDS = ("update", "blocked", "decided", "handoff")
PUSHING_KINDS = frozenset({"update", "blocked", "decided", "handoff", "invite", "close"})
# Pushed immediately, ignoring the 15-minute window (handoff only for its addressees).
URGENT_KINDS = frozenset({"decided", "close"})
MAX_TO_ADDRESSES = 10

BoardMode = Literal["now", "later"]
RefType = Literal["commit", "pr", "path", "url"]


class BoardCaller(BaseModel):
    """Identity every board_* call (except digest/status) carries."""

    model_config = ConfigDict(extra="forbid")

    session_uuid: str = Field(min_length=1)
    session_name: str = Field(min_length=1)
    session_ref: str | None = None
    project_path: str | None = None


class BoardAddress(BaseModel):
    """A session address: a ListAgents name, plus the ref only to disambiguate."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    ref: str | None = None


class BoardRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: RefType
    value: str = Field(min_length=1)


class PushTarget(BaseModel):
    """One receiver the posting session must SendMessage."""

    address: BoardAddress
    member_id: int
    # The uuid the member row is bound to (None for an unresolved invite). The
    # address is that uuid's current name+ref; a newer session claiming the same
    # name+ref (a --continue fork that is not a member) is NOT the recipient, so
    # a transport that can tell sessions apart delivers to this uuid only.
    session_uuid: str | None = None
    line: str
    addressed: bool | None = None
    # Stable per delivery (one push row): the same key on every hand-out, so a
    # transport can drop a duplicate send.
    delivery_key: str | None = None


class PostResult(BaseModel):
    seq: int | None
    push_to: list[PushTarget] = Field(default_factory=list)
    coalesced_count: int = 0
    replayed: bool = False
    # Replay only: owed deliveries still leased to an earlier hand-out.
    leased_count: int = 0


class OpenResult(BaseModel):
    board_id: int
    seq: int | None
    push_to: list[PushTarget] = Field(default_factory=list)
    coalesced_count: int = 0
    skipped: list[BoardAddress] = Field(default_factory=list)


class PostView(BaseModel):
    seq: int
    kind: str
    author: str
    summary: str
    what_changed: str | None = None
    needs_user: bool = False
    refs: list[dict[str, Any]] = Field(default_factory=list)
    to: list[dict[str, Any]] | None = None
    created_at: str


class ReadResult(BaseModel):
    slug: str
    contract: str
    owner: str
    posts: list[PostView]
    more: bool = False


def error_result(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """The inner failure shape: status "error" flips the outer envelope too."""
    return {"status": "error", "code": code, "error": message, **extra}


def over_length_error(field: str, value: str) -> dict[str, Any] | None:
    """Error dict when `value` exceeds SUMMARY_MAX_CHARS (never truncate), else None."""
    if len(value) > SUMMARY_MAX_CHARS:
        return error_result(
            "over_length",
            f"{field} must be at most {SUMMARY_MAX_CHARS} characters (got {len(value)}); "
            "shorten it",
            field=field,
            limit=SUMMARY_MAX_CHARS,
        )
    return None
