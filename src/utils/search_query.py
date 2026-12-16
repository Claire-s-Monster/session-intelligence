"""Shared session_search query syntax (PostgreSQL websearch semantics).

Syntax: bare words are ANDed; an ``OR`` between terms ORs them
(any case; AND binds tighter); ``-word`` /``-"phrase"`` negates; ``"a phrase"`` matches
the phrase. The query is parsed into disjunctive normal form so the SQLite
backend can reproduce the same semantics with LIKE / FTS5.
"""

from __future__ import annotations

from typing import NamedTuple


class Term(NamedTuple):
    text: str
    negated: bool
    is_phrase: bool


Groups = list[list[Term]]


def parse_search_query(query: str | None) -> Groups:
    """Parse ``query`` into OR-groups of ANDed terms.

    Unbalanced quotes run to the end of the string; a lone ``-`` and stray
    ``OR`` operators at either end are ignored. Empty input gives ``[]``.
    """
    groups: Groups = []
    current: list[Term] = []
    text = query or ""
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        negated = False
        if ch == "-" and i + 1 < n and not text[i + 1].isspace():
            negated = True
            i += 1
            ch = text[i]
        if ch == "-":
            # "--x" or similar: treat extra dashes as noise
            i += 1
            continue
        if ch == '"':
            end = text.find('"', i + 1)
            if end == -1:
                end = n
            term_text = text[i + 1 : end].strip()
            i = end + 1
            if term_text:
                current.append(Term(term_text, negated, True))
            continue
        end = i
        while end < n and not text[end].isspace() and text[end] != '"':
            end += 1
        word = text[i:end]
        i = end
        if word.upper() == "OR" and not negated:  # PG treats "or" case-insensitively
            if current:
                groups.append(current)
            current = []
        else:
            current.append(Term(word, negated, False))
    if current:
        groups.append(current)
    return groups


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def to_sqlite_like_clause(groups: Groups, columns: list[str]) -> tuple[str, list[str]]:
    """Render groups as a parenthesised SQL boolean over ``columns``.

    Matching is substring-based and case-insensitive for ASCII (SQLite LIKE).
    NULL columns are coalesced to '' so NOT() behaves. Returns ``("", [])``
    when there are no groups.
    """
    if not groups:
        return "", []
    params: list[str] = []
    group_sqls: list[str] = []
    for group in groups:
        term_sqls: list[str] = []
        for term in group:
            any_col = " OR ".join(f"COALESCE({c}, '') LIKE ? ESCAPE '\\'" for c in columns)
            params.extend([f"%{_escape_like(term.text)}%"] * len(columns))
            term_sqls.append(f"NOT ({any_col})" if term.negated else f"({any_col})")
        group_sqls.append("(" + " AND ".join(term_sqls) + ")")
    return "(" + " OR ".join(group_sqls) + ")", params


def _fts5_quote(text: str) -> str:
    return '"' + text.replace('"', '""') + '"'


def to_fts5_query(groups: Groups) -> str | None:
    """Render groups as a safe FTS5 MATCH expression, every term quoted.

    A group is ``(p1 AND p2) NOT (n1 OR n2)``. FTS5 NOT is binary and needs a
    positive left side, so a negative-only group is DROPPED here; callers that
    must honour such groups (SQLite backend) detect them first and use the
    LIKE renderer instead. If no group survives, ``None`` is returned.
    """
    parts: list[str] = []
    for group in groups:
        pos = [_fts5_quote(t.text) for t in group if not t.negated]
        neg = [_fts5_quote(t.text) for t in group if t.negated]
        if not pos:
            continue
        expr = "(" + " AND ".join(pos) + ")"
        if neg:
            expr += " NOT (" + " OR ".join(neg) + ")"
        parts.append("(" + expr + ")")
    if not parts:
        return None
    return " OR ".join(parts)
