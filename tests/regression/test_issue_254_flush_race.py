"""
Regression tests for issue #254: SubagentStop fires ~13 ms after the final
assistant text is written, so a single read can miss it (or see a half-written
trailing line) and score a clean agent ERROR. Ambiguous outcomes are re-read.

https://github.com/Claire-s-Monster/session-intelligence/issues/254
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hooks import transcript_summary
from hooks.transcript_summary import summarize_transcript


def _tool_use(tool_id: str, name: str = "Read") -> dict:
    return {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": {}}],
        },
    }


def _tool_result(tool_id: str, is_error: bool = False) -> dict:
    block: dict = {"tool_use_id": tool_id, "type": "tool_result", "content": "ok"}
    if is_error:
        block["is_error"] = True
    return {
        "type": "user",
        "message": {"role": "user", "content": [block]},
    }


def _text(text: str = "done") -> dict:
    return {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
    }


def _write(path: Path, lines: list[dict], tail: str = "") -> None:
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n" + tail)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    calls: list[float] = []
    monkeypatch.setattr(transcript_summary, "_sleep", calls.append)
    return calls


def test_text_appearing_on_second_read_scores_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.jsonl"
    _write(path, [_tool_use("t1"), _tool_result("t1")])
    calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        calls.append(seconds)
        with path.open("a") as fh:
            fh.write(json.dumps(_text()) + "\n")

    monkeypatch.setattr(transcript_summary, "_sleep", fake_sleep)
    assert summarize_transcript(str(path))["success"] is True
    assert calls == [transcript_summary.FLUSH_RETRY_DELAY_S]


def test_permanently_truncated_trailing_line_is_indeterminate(
    tmp_path: Path, sleeps: list[float]
) -> None:
    path = tmp_path / "t.jsonl"
    _write(path, [_tool_use("t1"), _tool_result("t1")], tail='{"type": "assis')
    result = summarize_transcript(str(path))
    assert result["success"] is None
    assert "truncated" in result["parse_error"]
    assert len(sleeps) == transcript_summary.FLUSH_RETRY_ATTEMPTS


def test_clean_tool_result_ending_stays_false_after_retries(
    tmp_path: Path, sleeps: list[float]
) -> None:
    path = tmp_path / "t.jsonl"
    _write(path, [_tool_use("t1"), _tool_result("t1")])
    assert summarize_transcript(str(path))["success"] is False
    assert len(sleeps) == transcript_summary.FLUSH_RETRY_ATTEMPTS


def test_recovered_earlier_error_still_retries_rule_b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.jsonl"
    _write(
        path,
        [
            _tool_use("t1"),
            _tool_result("t1", is_error=True),
            _tool_use("t2"),
            _tool_result("t2"),
        ],
    )
    calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        calls.append(seconds)
        with path.open("a") as fh:
            fh.write(json.dumps(_text()) + "\n")

    monkeypatch.setattr(transcript_summary, "_sleep", fake_sleep)
    result = summarize_transcript(str(path))
    assert result["success"] is True
    assert result["error_count"] == 1
    assert len(calls) == 1


def test_last_result_error_is_final_without_retry(tmp_path: Path, sleeps: list[float]) -> None:
    path = tmp_path / "t.jsonl"
    _write(path, [_tool_use("t1"), _tool_result("t1", is_error=True)])
    assert summarize_transcript(str(path))["success"] is False
    assert sleeps == []


def test_unusable_truncated_only_transcript_retries_then_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text('{"type": "assis')
    calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        calls.append(seconds)
        _write(path, [_text()])

    monkeypatch.setattr(transcript_summary, "_sleep", fake_sleep)
    assert summarize_transcript(str(path))["success"] is True
    assert len(calls) == 1


def test_partial_utf8_tail_does_not_raise_and_is_indeterminate(
    tmp_path: Path, sleeps: list[float]
) -> None:
    path = tmp_path / "t.jsonl"
    path.write_bytes(
        "\n".join(json.dumps(x) for x in [_tool_use("t1"), _tool_result("t1")]).encode()
        + b'\n{"type": "assistant", "x": "\xe2\x82'
    )
    result = summarize_transcript(str(path))
    assert result["success"] is None
    assert len(sleeps) == transcript_summary.FLUSH_RETRY_ATTEMPTS


def test_clean_success_does_not_sleep(tmp_path: Path, sleeps: list[float]) -> None:
    path = tmp_path / "t.jsonl"
    _write(path, [_tool_use("t1"), _tool_result("t1"), _text()])
    assert summarize_transcript(str(path))["success"] is True
    assert sleeps == []


def test_handback_ending_unchanged(tmp_path: Path, sleeps: list[float]) -> None:
    path = tmp_path / "t.jsonl"
    _write(path, [_tool_use("h1", "SubagentHandback")])
    assert summarize_transcript(str(path))["success"] is True
    assert sleeps == []
