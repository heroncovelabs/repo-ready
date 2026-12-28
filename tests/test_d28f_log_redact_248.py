"""Unit tests for repo_ready.d28f_log_redact_248."""

from __future__ import annotations

import json

import pytest

from repo_ready.d28f_log_redact_248 import (
    MAX_DEPTH,
    REDACTED,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)


# --- redact_text -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Authorization: Bearer abc.def-123", "Authorization: Bearer [REDACTED]"),
        ("bearer XYZ==", "Bearer [REDACTED]"),
        ("key sk_live_ABCDEFGH12345678", f"key {REDACTED}"),
        ("token ghp_" + "a" * 20, f"token {REDACTED}"),
        ("slack xoxb-1234567890-abc", f"slack {REDACTED}"),
        ("postgres://user:hunter2@db.local/app", f"postgres://{REDACTED}@db.local/app"),
        ("api_key=abc123 next", f"api_key={REDACTED} next"),
        ('{"password": "pw1"}', f'{{"password": "{REDACTED}"}}'),
        ("x-api-key: k-99", f"x-api-key: {REDACTED}"),
        ("contact ops@example.com now", f"contact {REDACTED} now"),
        ("plain message", "plain message"),
        ("", ""),
    ],
)
def test_redact_text_masks_known_shapes(text: str, expected: str) -> None:
    assert redact_text(text) == expected


def test_redact_text_is_idempotent() -> None:
    once = redact_text("Bearer abc password=pw ops@example.com")
    assert redact_text(once) == once


def test_redact_text_leaves_bearer_word_without_token_alone() -> None:
    assert redact_text("the bearer") == "the bearer"
    assert redact_text("bearer") == "bearer"


def test_redact_text_rejects_non_str() -> None:
    with pytest.raises(TypeError, match="text must be str, got int"):
        redact_text(42)  # type: ignore[arg-type]


def test_redact_text_rejects_none() -> None:
    with pytest.raises(TypeError):
        redact_text(None)  # type: ignore[arg-type]


# --- redact_record ---------------------------------------------------------


def test_redact_record_masks_secret_named_scalars() -> None:
    result = redact_record({"msg": "ok", "apiKey": "abc", "clientSecret": 7})
    assert isinstance(result, RedactionResult)
    assert result.record == {"msg": "ok", "apiKey": REDACTED, "clientSecret": REDACTED}
    assert result.redaction_count == 2


def test_redact_record_keeps_none_under_secret_key() -> None:
    result = redact_record({"token": None})
    assert result.record == {"token": None}
    assert result.redaction_count == 0


def test_redact_record_recurses_into_nested_containers() -> None:
    record = {
        "req": {"headers": {"Authorization": "Bearer t0k"}, "url": "https://u:p@h.io/x"},
        "items": ["ops@example.com", {"password": "pw"}, 3, True, None],
    }
    result = redact_record(record)
    assert result.record == {
        "req": {
            "headers": {"Authorization": REDACTED},
            "url": f"https://{REDACTED}@h.io/x",
        },
        "items": [REDACTED, {"password": REDACTED}, 3, True, None],
    }
    assert result.redaction_count == 4


def test_redact_record_secret_key_with_container_value_is_recursed() -> None:
    result = redact_record({"credentials": {"user": "bob", "note": "Bearer zz"}})
    assert result.record == {"credentials": {"user": "bob", "note": f"Bearer {REDACTED}"}}


def test_redact_record_tuple_becomes_list() -> None:
    assert redact_record({"v": ("a", "ops@example.com")}).record == {"v": ["a", REDACTED]}


def test_redact_record_does_not_mutate_input() -> None:
    record = {"password": "pw", "nested": {"msg": "Bearer abc"}}
    snapshot = json.dumps(record, sort_keys=True)
    redact_record(record)
    assert json.dumps(record, sort_keys=True) == snapshot


def test_redact_record_empty_mapping() -> None:
    assert redact_record({}) == RedactionResult(record={}, redaction_count=0)


def test_redact_record_preserves_key_order() -> None:
    result = redact_record({"z": 1, "a": "x", "m": 2})
    assert list(result.record) == ["z", "a", "m"]


def test_redact_record_accepts_any_mapping() -> None:
    from types import MappingProxyType

    result = redact_record(MappingProxyType({"secret": "s"}))
    assert result.record == {"secret": REDACTED}


def test_redact_record_rejects_non_mapping() -> None:
    with pytest.raises(TypeError, match="record must be a mapping, got list"):
        redact_record([("a", 1)])  # type: ignore[arg-type]


def test_redact_record_rejects_non_str_key() -> None:
    with pytest.raises(TypeError, match="keys must be str, got int"):
        redact_record({1: "x"})  # type: ignore[dict-item]


def test_redact_record_rejects_nested_non_str_key() -> None:
    with pytest.raises(TypeError, match="keys must be str"):
        redact_record({"a": {None: "x"}})  # type: ignore[dict-item]


def test_redact_record_rejects_unsupported_value() -> None:
    with pytest.raises(TypeError, match="unsupported value type in log record: set"):
        redact_record({"a": {1, 2}})


def test_redact_record_rejects_object_value() -> None:
    with pytest.raises(TypeError, match="unsupported value type"):
        redact_record({"a": object()})


def test_redact_record_allows_max_depth() -> None:
    record: dict = {}
    current = record
    for _ in range(MAX_DEPTH - 2):
        current["n"] = {}
        current = current["n"]
    current["msg"] = "ok"
    assert redact_record(record).redaction_count == 0


def test_redact_record_rejects_excess_depth() -> None:
    record: dict = {}
    current = record
    for _ in range(MAX_DEPTH + 5):
        current["n"] = {}
        current = current["n"]
    with pytest.raises(ValueError, match="nesting exceeds"):
        redact_record(record)


def test_redact_record_rejects_deep_list_nesting() -> None:
    value: list = []
    for _ in range(MAX_DEPTH + 5):
        value = [value]
    with pytest.raises(ValueError, match="nesting exceeds"):
        redact_record({"a": value})


# --- redact_json_line ------------------------------------------------------


def test_redact_json_line_happy_path_sorted_compact() -> None:
    line = '{"token":"abc","msg":"Bearer q1","level":"info"}'
    assert redact_json_line(line) == (
        f'{{"level":"info","msg":"Bearer {REDACTED}","token":"{REDACTED}"}}'
    )


def test_redact_json_line_is_deterministic() -> None:
    line = '{"b":1,"a":{"y":"ops@example.com","x":2}}'
    assert redact_json_line(line) == redact_json_line(line)


def test_redact_json_line_keeps_unicode() -> None:
    assert redact_json_line('{"msg":"héllo"}') == '{"msg":"héllo"}'


def test_redact_json_line_output_is_valid_json() -> None:
    out = redact_json_line('{"authorization":"Bearer x","n":[1,2]}')
    assert json.loads(out) == {"authorization": REDACTED, "n": [1, 2]}


def test_redact_json_line_empty_object() -> None:
    assert redact_json_line("{}") == "{}"


@pytest.mark.parametrize("line", ["", "   ", "\n\t"])
def test_redact_json_line_rejects_blank(line: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        redact_json_line(line)


@pytest.mark.parametrize("line", ["{", "not json", '{"a":}', "{'a': 1}"])
def test_redact_json_line_rejects_malformed(line: str) -> None:
    with pytest.raises(ValueError, match="malformed JSON log line"):
        redact_json_line(line)


@pytest.mark.parametrize("line", ["[1,2]", '"text"', "42", "null", "true"])
def test_redact_json_line_rejects_non_object(line: str) -> None:
    with pytest.raises(ValueError, match="must be a JSON object"):
        redact_json_line(line)


def test_redact_json_line_rejects_non_str() -> None:
    with pytest.raises(TypeError, match="line must be str, got bytes"):
        redact_json_line(b"{}")  # type: ignore[arg-type]


def test_redact_json_line_rejects_none() -> None:
    with pytest.raises(TypeError):
        redact_json_line(None)  # type: ignore[arg-type]


def test_redact_json_line_rejects_excess_depth() -> None:
    line = "[" * (MAX_DEPTH + 5) + "]" * (MAX_DEPTH + 5)
    # Top-level is a list, so it is rejected as a non-object before depth checks.
    with pytest.raises(ValueError):
        redact_json_line(line)
    deep = '{"a":' * (MAX_DEPTH + 5) + "1" + "}" * (MAX_DEPTH + 5)
    with pytest.raises(ValueError, match="nesting exceeds"):
        redact_json_line(deep)


def test_redact_result_is_frozen() -> None:
    result = redact_record({})
    with pytest.raises(AttributeError):
        result.redaction_count = 5  # type: ignore[misc]
