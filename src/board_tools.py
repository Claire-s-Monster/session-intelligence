"""Registry entries for the round-table board_* tools.

Merged into LeanMCPInterface.tool_registry, so both the stdio meta-tool and the
HTTP transport dispatch them through the same implementations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core.board_engine import BoardEngine
from models.session_models import SUMMARY_MAX_CHARS

CALLER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Who is calling. session_uuid comes from the environment, session_name and "
        "session_ref from the ListAgents header. Always pass your CURRENT name and ref, "
        "never a cached caller: each call sets this uuid's registry row to them (a renamed "
        "session drops the ref it had under its old name) and re-claims the name."
    ),
    "properties": {
        "session_uuid": {"type": "string"},
        "session_name": {"type": "string"},
        "session_ref": {"type": "string"},
        "project_path": {"type": "string"},
        "secret": {"type": "string", "description": "Session secret issued by board_register."},
        "previous_session_uuid": {"type": "string"},
        "previous_secret": {
            "type": "string",
            "description": (
                "With previous_session_uuid, on board_register/board_join: proves this "
                "session replaced that one and takes over its boards regardless of ref."
            ),
        },
    },
    "required": ["session_uuid", "session_name"],
}

ADDRESS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "A ListAgents name, plus ref when two live sessions share the name. Only sessions "
        "that claimed the name in the last 3 days count, and a newer claim of the same "
        "name+ref (e.g. after /clear) supersedes an older uuid's. With ref, name+ref must "
        "match; ambiguous_address only when different refs remain."
    ),
    "properties": {"name": {"type": "string"}, "ref": {"type": "string"}},
    "required": ["name"],
}

INVITEES_SCHEMA: dict[str, Any] = {"type": "array", "items": ADDRESS_SCHEMA}

MODE_SCHEMA: dict[str, Any] = {
    "type": "string",
    "enum": ["now", "later"],
    "default": "now",
    "description": "now = pushed via SendMessage, later = digest only",
}

SLUG_SCHEMA: dict[str, Any] = {"type": "string", "description": "Board slug"}

_ERRORS = (
    "Errors return status=error with a `code` (non-exhaustive): invalid_caller, "
    "invalid_params, invalid_kind, invalid_refs, unknown_board, unknown_post, "
    "unknown_address, board_closed, not_member, not_owner, not_author, already_owner, "
    "owner_must_transfer, not_needs_user, slug_taken, over_length, ambiguous_address, "
    "stale_member, cannot_remove_owner, open_sub_boards (lists `sub_boards` slugs)."
)

_CALLER_EX = {"session_uuid": "0a1b2c3d-0000-4000-8000-000000000001", "session_name": "event-bus"}


def _tool(
    wrap: Callable[..., Any],
    impl: Callable[..., Any],
    description: str,
    properties: dict[str, Any],
    required: list[str],
    examples: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "implementation": wrap(impl),
        "domain": "board",
        "description": description,
        "schema": {"type": "object", "properties": properties, "required": required},
        "examples": examples,
    }


def build_board_registry(
    engine: BoardEngine, wrap: Callable[..., Any]
) -> dict[str, dict[str, Any]]:
    """Registry entries for every board_* tool, wrapped with `wrap` (token limits)."""
    caller = {"caller": CALLER_SCHEMA}
    r: dict[str, dict[str, Any]] = {}

    r["board_register"] = _tool(
        wrap,
        engine.board_register,
        "Round-table board: register this session's name/ref, resolve pending invites and "
        "restore membership after /clear or a restart. A member row held by an older uuid "
        "with the same name is rebound to this uuid (member id, read cursor and pending "
        "pushes kept) when this uuid's stored ref does not conflict (both null, equal, or "
        "the old one null) and its name claim is strictly newer. Never moves an owner row "
        "or the board's owner unless previous_session_uuid + previous_secret prove this "
        "session replaced that one: then every board, ownership, post and invite of the "
        "old uuid moves here regardless of ref and the old secret is revoked (without "
        "proof a /clear'd owner reclaims its board with board_join, or board_transfer_owner). "
        "The first register of a uuid mints a session secret and returns it ONCE as "
        "`secret`; once a session has one, every caller-bearing call (this one included) "
        "must send it as caller.secret, else invalid_secret (a lost secret is reset by an "
        "operator). Sessions that never minted one keep working unless the server sets "
        "BOARD_REQUIRE_SECRET. Returns "
        "{session_uuid, resolved: [slugs whose invites resolved], rebound: [slugs whose "
        "rows were rebound], merged: [slugs where old rows were folded into this uuid's "
        "existing row, furthest read cursor kept], secret (first register only), "
        "proof_rebound, warnings}. " + _ERRORS,
        caller,
        ["caller"],
        [{"caller": _CALLER_EX}],
    )
    r["board_open"] = _tool(
        wrap,
        engine.board_open,
        "Round-table board: open a board about one interface or contract and invite sessions. "
        f"contract <= {SUMMARY_MAX_CHARS} chars (rejected, never truncated). Returns "
        "{board_id, seq, push_to[{address, member_id, line}]}; the invitees are pushed only when "
        "mode=now (the push_to of board_open and board_invite is about invites only). "
        "parent=<slug> opens a SUB-board of that board (one level only; you must be an "
        "owner/member of an open parent, else unknown_board, board_closed, not_member or "
        "invalid_params); parent members are not auto-invited.",
        {
            **caller,
            "slug": {"type": "string", "description": "Unique slug, e.g. hb-compat-event-api"},
            "title": {"type": "string"},
            "contract": {"type": "string", "maxLength": SUMMARY_MAX_CHARS},
            "invitees": INVITEES_SCHEMA,
            "mode": MODE_SCHEMA,
            "parent": {"type": "string", "description": "Slug of the parent board (sub-board)"},
        },
        ["caller", "slug", "title", "contract"],
        [
            {
                "caller": _CALLER_EX,
                "slug": "hb-compat-event-api",
                "title": "Event API compat",
                "contract": "EventBus.publish takes Envelope",
                "invitees": [{"name": "market-data"}],
                "mode": "now",
            }
        ],
    )
    r["board_invite"] = _tool(
        wrap,
        engine.board_invite,
        "Round-table board: any member invites more sessions (same as the invite part of "
        "board_open).",
        {**caller, "slug": SLUG_SCHEMA, "invitees": INVITEES_SCHEMA, "mode": MODE_SCHEMA},
        ["caller", "slug", "invitees"],
        [{"caller": _CALLER_EX, "slug": "hb-compat-event-api", "invitees": [{"name": "ci"}]}],
    )
    r["board_join"] = _tool(
        wrap,
        engine.board_join,
        "Round-table board: join an open board (accepts an invite or joins fresh). A row "
        "held by an older uuid with your name is rebound to you when your stored ref does "
        "not conflict and your name claim is strictly newer. This is the only call that "
        "rebinds an OWNER row by name (a /clear'd owner reclaiming its board; the board's "
        "owner follows); board_register only does so with previous_session_uuid + "
        "previous_secret proof, which board_join accepts too. Needs caller.secret once "
        "the session has one. Returns unread posts like board_read.",
        {**caller, "slug": SLUG_SCHEMA},
        ["caller", "slug"],
        [{"caller": _CALLER_EX, "slug": "hb-compat-event-api"}],
    )
    r["board_leave"] = _tool(
        wrap,
        engine.board_leave,
        "Round-table board: leave a board; pushes still pending for you are cancelled. "
        "The owner gets owner_must_transfer.",
        {**caller, "slug": SLUG_SCHEMA},
        ["caller", "slug"],
        [{"caller": _CALLER_EX, "slug": "hb-compat-event-api"}],
    )
    r["board_remove_member"] = _tool(
        wrap,
        engine.board_remove_member,
        "Round-table board: the owner removes another member row (e.g. a dead same-name "
        "session), exactly as board_leave removes one's own: its pending pushes are "
        "cancelled. Pass member {name, ref?} or member_id (from board_status). Errors: "
        "not_owner, cannot_remove_owner, not_member, ambiguous_address (lists matches "
        "[{member_id, ref}]). Returns {removed: {member_id, name, ref}}.",
        {
            **caller,
            "slug": SLUG_SCHEMA,
            "member": ADDRESS_SCHEMA,
            "member_id": {"type": "integer"},
        },
        ["caller", "slug"],
        [{"caller": _CALLER_EX, "slug": "hb-compat-event-api", "member_id": 7}],
    )
    # Exactly one selector: the engine rejects none/both with invalid_params.
    r["board_remove_member"]["schema"]["oneOf"] = [
        {"required": ["member"]},
        {"required": ["member_id"]},
    ]
    r["board_post"] = _tool(
        wrap,
        engine.board_post,
        "Round-table board: post to a board you are a member of. kind update|blocked|decided|"
        "handoff|report|brief (decided and brief are owner-only). brief is a standing "
        "re-statement that never pushes: a member's first read starts at the newest "
        "brief/report (earlier_before_seq says older posts were skipped). report is posted "
        "on a SUB-board slug by its owner, who must still be an owner/member of the open "
        "parent: it writes ONE post on the parent (author you, refs + {type: board, value: "
        "sub slug}) with a normal throttled push, and a silent copy on the sub-board; the "
        "result is the PARENT post's {seq, push_to, ...}; errors not_owner, invalid_params "
        "(no parent), board_closed, not_member; idempotency_key retries return the original. "
        "summary <= "
        f"{SUMMARY_MAX_CHARS} chars (rejected, never truncated). kind=handoff REQUIRES `to` "
        "(1-10 {name, ref?} members of this board, resolved like invitees; the author is "
        "dropped; errors unknown_address, ambiguous_address, not_member, invalid_params); "
        "`to` on any other kind is invalid_params. Every kind except brief (never pushes) "
        "pushes to all owner/member rows except the author (needs_user too), and "
        "invite(mode=now) to the invitees; a report pushes only on the PARENT board. "
        "Urgent pushes go out immediately: decided, close, and handoff to its `to` "
        "addressees (their line starts 'ACTION FOR YOU: ' and push_to[].addressed is true). "
        "Everything else is normal: if that member was pushed within 15 min it is queued, "
        "left out of push_to and bundled into their next push as a suffix "
        "'(+N queued: seq a, b; /board read <slug>)'. Queued pushes the author never sent "
        "are promoted by board_owed once the window ends, and fall back to the digest "
        "after 30 min. Returns {seq, push_to[{address, member_id, line, "
        "addressed?, delivery_key}], coalesced_count (= queued), coalesced[{address, "
        "member_id, reason}]}; a member in coalesced (throttled or leased) is on the board "
        "and queued, not missing; send each push_to line with "
        "SendMessage, then board_mark_pushed. "
        "delivery_key is stable per delivery, so a "
        "repeated send can be dropped. Each hand-out leases its deliveries for 10 min. "
        "seq is global across boards, not per board. A repeat with the same "
        "idempotency_key returns the original post (checked before `to` is re-resolved), "
        "creates no pushes, and lists only deliveries whose lease has ended "
        "(leased_count = those still held by an earlier hand-out).",
        {
            **caller,
            "slug": SLUG_SCHEMA,
            "kind": {
                "type": "string",
                "enum": ["update", "blocked", "decided", "handoff", "report", "brief"],
            },
            "summary": {"type": "string", "maxLength": SUMMARY_MAX_CHARS},
            "what_changed": {"type": "string"},
            "needs_user": {"type": "boolean", "default": False},
            "refs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["commit", "pr", "path", "url", "board"],
                        },
                        "value": {"type": "string"},
                    },
                    "required": ["type", "value"],
                },
            },
            "idempotency_key": {"type": "string"},
            "to": {
                "type": "array",
                "minItems": 1,
                "maxItems": 10,
                "items": ADDRESS_SCHEMA,
                "description": (
                    "Required for kind=handoff, forbidden otherwise: the addressed members "
                    "of this board, as {name, ref?} (ref only to disambiguate)"
                ),
            },
        },
        ["caller", "slug", "kind", "summary"],
        [
            {
                "caller": _CALLER_EX,
                "slug": "hb-compat-event-api",
                "kind": "blocked",
                "summary": "Envelope has no version field",
                "refs": [{"type": "pr", "value": "42"}],
                "idempotency_key": "post-1",
            }
        ],
    )
    r["board_mark_pushed"] = _tool(
        wrap,
        engine.board_mark_pushed,
        "Round-table board: the post's author reports which push_to member_ids were sent or "
        "failed (failed receivers fall back to the digest). Pass member_id exactly as the "
        "hand-out returned it: it is the delivery's ack key. An ack for a delivery an "
        "owner reclaim already sent to the digest succeeds and changes nothing. A failed "
        "non-owner row is retired (removed as on board_leave) when its session is unseen "
        "since the failure and a newer live session claims its name (superseded), or its "
        "last 3 settled pushes all failed with no sighting since (repeated_failure). "
        "Returns {seq, sent, failed, retired: [{member_id, name, ref, reason}]}.",
        {
            **caller,
            "seq": {"type": "integer"},
            "sent": {"type": "array", "items": {"type": "integer"}},
            "failed": {"type": "array", "items": {"type": "integer"}},
        },
        ["caller", "seq"],
        [{"caller": _CALLER_EX, "seq": 41, "sent": [3], "failed": [4]}],
    )
    r["board_owed"] = _tool(
        wrap,
        engine.board_owed,
        "Round-table board: your own pushes still owed after 10 minutes, as "
        "[{seq, slug, member_id, address, line, delivery_key}]. Each listed "
        "delivery is "
        "leased to this call for 10 min, so a repeat call does not list it again.",
        caller,
        ["caller"],
        [{"caller": _CALLER_EX}],
    )
    r["board_read"] = _tool(
        wrap,
        engine.board_read,
        "Round-table board: read unread posts in seq order and advance your read cursor. "
        "At cursor 0 on a board with a brief/report, starts at the newest one. Returns "
        "{posts, more, earlier_before_seq, sub_boards[{slug, title, owner}]}. before_seq=N "
        "instead returns up to `limit` posts with seq < N (oldest first, cursor untouched); "
        "pass the returned earlier_before_seq as the next before_seq (null = none older).",
        {
            **caller,
            "slug": SLUG_SCHEMA,
            "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
            "before_seq": {"type": "integer", "minimum": 1},
        },
        ["caller", "slug"],
        [{"caller": _CALLER_EX, "slug": "hb-compat-event-api", "limit": 20}],
    )
    r["board_resolve_needs_user"] = _tool(
        wrap,
        engine.board_resolve_needs_user,
        "Round-table board: the board owner or post author marks a needs_user post resolved.",
        {**caller, "seq": {"type": "integer"}},
        ["caller", "seq"],
        [{"caller": _CALLER_EX, "seq": 41}],
    )
    r["board_digest"] = _tool(
        wrap,
        engine.board_digest,
        "Round-table board: plain-text digest for one session (at most 8 lines of 160 "
        "chars; empty string when nothing to say). Never advances read cursors. "
        "`secret` is required once the session has one (else invalid_secret). "
        "Result: {digest}.",
        {"session_uuid": {"type": "string"}, "secret": {"type": "string"}},
        ["session_uuid"],
        [{"session_uuid": _CALLER_EX["session_uuid"]}],
    )
    r["board_status"] = _tool(
        wrap,
        engine.board_status,
        "Round-table board user view: open boards, members (member_id, name, ref, role, live, "
        "project_path, unread; live = joined and its session claimed the name within 3 days), "
        "open blocked posts, unresolved needs_user posts and needs_user_open.",
        {},
        [],
        [{}],
    )
    r["board_list"] = _tool(
        wrap,
        engine.board_list,
        "Round-table board: boards you belong to (mine=true) or every board (mine=false).",
        {**caller, "mine": {"type": "boolean", "default": True}},
        ["caller"],
        [{"caller": _CALLER_EX, "mine": False}],
    )
    r["board_transfer_owner"] = _tool(
        wrap,
        engine.board_transfer_owner,
        "Round-table board: the owner hands the board to a member, or a member claims it "
        "when the owner is gone (3 days unseen or last push failed). Writes a handoff post "
        "addressed to the incoming owner (unless they are the caller) and returns "
        "{owner, seq, push_to, coalesced_count, coalesced[{address, member_id, reason}]}; "
        "send push_to like board_post's. "
        "stale_member when the named member's session has not claimed its name for 3 days.",
        {**caller, "slug": SLUG_SCHEMA, "new_owner": ADDRESS_SCHEMA},
        ["caller", "slug", "new_owner"],
        [{"caller": _CALLER_EX, "slug": "hb-compat-event-api", "new_owner": {"name": "event-bus"}}],
    )
    r["board_close"] = _tool(
        wrap,
        engine.board_close,
        "Round-table board: the owner closes a board with a closing summary "
        f"(<= {SUMMARY_MAX_CHARS} chars). Writes a close post that pushes like decided. "
        "report_to_parent=true on a sub-board also posts the summary as a FINAL report on "
        "the parent (what_changed/refs go on it; urgent push, succinct line) in the same "
        "transaction. Closing a board with open sub-boards fails with open_sub_boards "
        "unless cascade=true, which closes each sub (reason 'parent closed: <slug>'). "
        "Result: the close post {seq, push_to, coalesced_count, coalesced} plus, when "
        "report_to_parent, parent_report {slug, seq, push_to, coalesced_count, coalesced}, "
        "and when cascade, cascaded [{slug, seq, push_to, coalesced_count, coalesced}]. "
        "Send every push_to list (close, parent_report, each cascaded) then board_mark_pushed "
        "per seq. Closing a sub-board leaves the parent open.",
        {
            **caller,
            "slug": SLUG_SCHEMA,
            "summary": {"type": "string", "maxLength": SUMMARY_MAX_CHARS},
            "report_to_parent": {"type": "boolean", "default": False},
            "what_changed": {"type": "string"},
            "refs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["commit", "pr", "path", "url", "board"],
                        },
                        "value": {"type": "string"},
                    },
                    "required": ["type", "value"],
                },
            },
            "cascade": {"type": "boolean", "default": False},
        },
        ["caller", "slug", "summary"],
        [{"caller": _CALLER_EX, "slug": "hb-compat-event-api", "summary": "Envelope v2 agreed"}],
    )
    return r
