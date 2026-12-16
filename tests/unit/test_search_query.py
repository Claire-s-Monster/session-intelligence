"""Unit tests for the shared session_search query parser and renderers (#285)."""

from __future__ import annotations

import sqlite3

import pytest

from src.utils.search_query import (
    Term,
    parse_search_query,
    to_fts5_query,
    to_sqlite_like_clause,
)


def _t(text, negated=False, is_phrase=False):
    return Term(text, negated, is_phrase)


class TestParse:
    def test_single_word(self):
        assert parse_search_query("a") == [[_t("a")]]

    def test_and_by_default(self):
        assert parse_search_query("a b") == [[_t("a"), _t("b")]]

    def test_or(self):
        assert parse_search_query("a OR b") == [[_t("a")], [_t("b")]]

    def test_and_binds_tighter_than_or(self):
        assert parse_search_query("a OR b c") == [[_t("a")], [_t("b"), _t("c")]]

    def test_or_is_case_insensitive_like_postgres(self):
        assert parse_search_query("a or b") == [[_t("a")], [_t("b")]]
        assert parse_search_query("a Or b") == [[_t("a")], [_t("b")]]

    def test_quoted_or_is_a_phrase(self):
        assert parse_search_query('a "or" b') == [[_t("a"), _t("or", is_phrase=True), _t("b")]]

    def test_negation(self):
        assert parse_search_query("a -b") == [[_t("a"), _t("b", negated=True)]]

    def test_phrase(self):
        assert parse_search_query('"exact phrase"') == [[_t("exact phrase", is_phrase=True)]]

    def test_negated_phrase(self):
        assert parse_search_query('-"x y"') == [[_t("x y", negated=True, is_phrase=True)]]

    def test_unbalanced_quote_runs_to_end(self):
        assert parse_search_query('a "b c') == [[_t("a"), _t("b c", is_phrase=True)]]

    @pytest.mark.parametrize("q", ["", "   ", None, "-", '""', "OR", " OR OR "])
    def test_empty_like(self, q):
        assert parse_search_query(q) == []

    def test_stray_or_at_ends(self):
        assert parse_search_query("OR a OR") == [[_t("a")]]

    def test_lone_dash_ignored(self):
        assert parse_search_query("a - b") == [[_t("a"), _t("b")]]

    def test_inner_dash_kept(self):
        assert parse_search_query("foo-bar") == [[_t("foo-bar")]]

    def test_only_negative(self):
        assert parse_search_query("-a") == [[_t("a", negated=True)]]


class TestLikeClause:
    def test_empty(self):
        assert to_sqlite_like_clause([], ["c"]) == ("", [])

    def test_or_and_params(self):
        sql, params = to_sqlite_like_clause(parse_search_query("a OR b c"), ["x", "y"])
        assert sql.count("LIKE ?") == 6
        assert " OR (" in sql
        assert params == ["%a%", "%a%", "%b%", "%b%", "%c%", "%c%"]

    def test_negation_uses_not(self):
        sql, _ = to_sqlite_like_clause(parse_search_query("a -b"), ["x"])
        assert "NOT (" in sql

    def test_escapes_wildcards(self):
        _, params = to_sqlite_like_clause(parse_search_query("50%_x\\"), ["x"])
        assert params == ["%50\\%\\_x\\\\%"]

    def test_executes_in_sqlite(self):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE TABLE t (x TEXT, y TEXT)")
        rows = [("Alpha one", None), ("beta two", "x"), ("alpha beta", None), ("100% sure", None)]
        con.executemany("INSERT INTO t VALUES (?, ?)", rows)

        def run(q):
            sql, params = to_sqlite_like_clause(parse_search_query(q), ["x", "y"])
            return {r[0] for r in con.execute(f"SELECT x FROM t WHERE {sql}", params)}  # noqa: S608

        assert run("alpha OR beta") == {"Alpha one", "beta two", "alpha beta"}
        assert run("alpha -beta") == {"Alpha one"}
        assert run('"beta two"') == {"beta two"}
        assert run("100%") == {"100% sure"}
        assert run("1_0") == set()
        assert run("-alpha") == {"beta two", "100% sure"}


class TestFts5:
    def test_empty_is_none(self):
        assert to_fts5_query([]) is None

    def test_and(self):
        assert to_fts5_query(parse_search_query("a b")) == '(("a" AND "b"))'

    def test_or(self):
        assert to_fts5_query(parse_search_query("a OR b")) == '(("a")) OR (("b"))'

    def test_negation(self):
        assert to_fts5_query(parse_search_query("a -b -c")) == '(("a") NOT ("b" OR "c"))'

    def test_only_negative_group_dropped(self):
        assert to_fts5_query(parse_search_query("-a")) is None
        assert to_fts5_query(parse_search_query("-a OR b")) == '(("b"))'

    def test_internal_quotes_doubled(self):
        groups = [[_t('say "hi', is_phrase=True)]]
        assert to_fts5_query(groups) == '(("say ""hi"))'

    def test_operators_are_neutralised_and_valid(self):
        con = sqlite3.connect(":memory:")
        con.execute("CREATE VIRTUAL TABLE f USING fts5(body)")
        con.executemany(
            "INSERT INTO f VALUES (?)",
            [("alpha beta",), ("alpha gamma",), ("delta",), ("x AND y",)],
        )

        def run(q):
            m = to_fts5_query(parse_search_query(q))
            return {r[0] for r in con.execute("SELECT body FROM f WHERE f MATCH ?", (m,))}

        assert run("alpha -beta") == {"alpha gamma"}
        assert run("beta OR delta") == {"alpha beta", "delta"}
        assert run('"alpha beta"') == {"alpha beta"}
        assert run("alpha OR delta -gamma") == {"alpha beta", "alpha gamma", "delta"}
        assert run("delta OR alpha -gamma") == {"alpha beta", "delta"}
        assert run("NEAR( ) * ^ :") is not None  # must not raise
        assert run('a" OR "b') == set()
