import json

import pytest

from repo_ready.d30b_log_redact_048 import (
    REDACTED,
    RULES,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_string,
)

# Secret-shaped values are assembled from parts so no full literal sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdef"
SK_KEY = "sk" + "-" + "Zy9" * 8
JWT = "eyJ" + "hbGciOi" + "." + "eyJ" + "zdWIiOi" + "." + "c2lnbmF0dXJl"
BEARER_VALUE = "abc" + "DEF" + "123456"


# --- happy paths -----------------------------------------------------------------


def test_empty_record_yields_empty_result():
    result = redact_record({})
    assert result == RedactionResult(record={}, redactions=())
    assert result.total == 0


def test_clean_record_is_unchanged_and_keys_sorted():
    record = {"msg": "user logged in", "level": "info", "count": 3, "ok": True, "ratio": 0.5, "extra": None}
    result = redact_record(record)
    assert result.record == record
    assert list(result.record) == sorted(record)
    assert result.redactions == ()


def test_sensitive_keys_replaced_wholesale():
    record = {"password": "hunter2", "clientSecret": {"nested": 1}, "API-Key": 12345, "user": "bob"}
    result = redact_record(record)
    assert result.record == {"API-Key": REDACTED, "clientSecret": REDACTED, "password": REDACTED, "user": "bob"}
    assert result.redactions == (
        Redaction("/API-Key", "sensitive-key", 1),
        Redaction("/clientSecret", "sensitive-key", 1),
        Redaction("/password", "sensitive-key", 1),
    )


def test_null_sensitive_value_kept():
    result = redact_record({"password": None})
    assert result.record == {"password": None}
    assert result.redactions == ()


def test_bearer_token_redacted_keeping_scheme():
    result = redact_record({"msg": f"sent header Bearer {BEARER_VALUE} upstream"})
    assert result.record == {"msg": f"sent header Bearer {REDACTED} upstream"}
    assert result.redactions == (Redaction("/msg", "bearer-token", 1),)


def test_short_word_after_bearer_is_not_a_token():
    assert redact_string("the Bearer of bad news") == "the Bearer of bad news"


@pytest.mark.parametrize("secret", [AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, SK_KEY])
def test_api_key_shapes_redacted(secret):
    assert redact_string(f"key={{{secret}}} used") == f"key={{{REDACTED}}} used"
    assert redact_string(f"using {secret} now") == f"using {REDACTED} now"


def test_jwt_redacted():
    assert redact_string(f"session {JWT} ok") == f"session {REDACTED} ok"


def test_url_password_redacted_but_user_kept():
    url = "postgres://admin:" + "hunter2" + "@db.internal:5432/app"
    assert redact_string(url) == f"postgres://admin:{REDACTED}@db.internal:5432/app"


def test_inline_credential_assignment_redacted():
    text = "login failed password=hunter2&user=bob; token: abc123"
    assert redact_string(text) == f"login failed password={REDACTED}&user=bob; token: {REDACTED}"


def test_email_redacted():
    assert redact_string("contact alice.smith+ops@example.co.uk now") == f"contact {REDACTED} now"


def test_email_redaction_can_be_disabled():
    config = RedactionConfig(redact_emails=False)
    assert redact_string("mail bob@example.com", config) == "mail bob@example.com"


def test_multiple_hits_counted_per_rule_in_rule_order():
    text = f"a@example.com b@example.com Bearer {BEARER_VALUE}"
    result = redact_record({"msg": text})
    assert result.record["msg"] == f"{REDACTED} {REDACTED} Bearer {REDACTED}"
    assert result.redactions == (
        Redaction("/msg", "bearer-token", 1),
        Redaction("/msg", "email", 2),
    )
    assert result.total == 3


def test_nested_structures_and_pointers():
    record = {
        "req": {"headers": {"Authorization": f"Bearer {BEARER_VALUE}"}, "path": "/x"},
        "events": ["ok", "mail carol@example.org", {"a/b~c": "dave@example.org"}],
    }
    result = redact_record(record)
    assert result.record == {
        "events": ["ok", f"mail {REDACTED}", {"a/b~c": REDACTED}],
        "req": {"headers": {"Authorization": REDACTED}, "path": "/x"},
    }
    assert result.redactions == (
        Redaction("/events/1", "email", 1),
        Redaction("/events/2/a~1b~0c", "email", 1),
        Redaction("/req/headers/Authorization", "sensitive-key", 1),
    )


def test_custom_placeholder_and_extra_keys():
    config = RedactionConfig(placeholder="***", extra_sensitive_keys=("ssn", "card_number"))
    result = redact_record({"user_SSN": "123", "cardNumber": "4111", "name": "eve"}, config)
    assert result.record == {"cardNumber": "***", "name": "eve", "user_SSN": "***"}


def test_input_record_is_not_mutated():
    record = {"password": "hunter2", "nested": {"msg": "x@example.com"}}
    snapshot = json.loads(json.dumps(record))
    redact_record(record)
    assert record == snapshot


def test_redaction_is_idempotent():
    text = f"Bearer {BEARER_VALUE} password=hunter2 postgres://u:pw@h/db {AWS_KEY} z@example.com"
    once = redact_string(text)
    assert redact_string(once) == once


def test_deterministic_regardless_of_key_order():
    first = redact_record({"b": "x@example.com", "a": "hunter2", "token": "t"})
    second = redact_record({"token": "t", "a": "hunter2", "b": "x@example.com"})
    assert first == second
    assert list(first.record) == ["a", "b", "token"]


def test_rules_constant_order():
    assert RULES[0] == "sensitive-key"
    assert RULES[-1] == "email"


def test_keys_themselves_are_not_rewritten():
    result = redact_record({"x@example.com": 1})
    assert result.record == {"x@example.com": 1}


# --- JSON lines ------------------------------------------------------------------


def test_redact_json_line_canonical_output():
    line = json.dumps({"msg": "from a@example.com", "password": "hunter2", "level": "warn"})
    assert redact_json_line(line) == f'{{"level":"warn","msg":"from {REDACTED}","password":"{REDACTED}"}}'


def test_redact_json_line_preserves_unicode():
    assert redact_json_line('{"msg":"héllo"}') == '{"msg":"héllo"}'


def test_redact_json_line_empty_object():
    assert redact_json_line("{}") == "{}"


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        '{"a":1}\n',
        '{"a":\n1}',
        '{"a":1}\r',
        "not json",
        '{"a":1',
        '{"a":1} trailing',
        "[1, 2]",
        '"text"',
        "null",
        '{"a":NaN}',
        '{"a":Infinity}',
        '{"a":-Infinity}',
        '{"a":1,"a":2}',
        '{"o":{"k":1,"k":2}}',
    ],
)
def test_redact_json_line_rejects_malformed(line):
    with pytest.raises(LogRedactError):
        redact_json_line(line)


def test_redact_json_line_rejects_non_string():
    with pytest.raises(LogRedactError):
        redact_json_line(b'{"a":1}')  # type: ignore[arg-type]


def test_redact_json_line_rejects_excessive_nesting():
    with pytest.raises(LogRedactError):
        redact_json_line('{"a":' * 5000 + "1" + "}" * 5000)


# --- invalid records -------------------------------------------------------------


@pytest.mark.parametrize("record", [None, [], "text", 1, (("a", 1),)])
def test_record_must_be_dict(record):
    with pytest.raises(LogRedactError):
        redact_record(record)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "record",
    [
        {1: "a"},
        {"o": {None: 1}},
        {"v": float("nan")},
        {"v": [float("inf")]},
        {"v": -float("inf")},
        {"v": (1, 2)},
        {"v": {1, 2}},
        {"v": b"bytes"},
        {"v": object()},
        {"password": float("nan")},
        {"token": {"x": object()}},
    ],
)
def test_record_rejects_non_json_values(record):
    with pytest.raises(LogRedactError):
        redact_record(record)


def test_max_depth_boundary():
    config = RedactionConfig(max_depth=2)
    assert redact_record({"a": {"b": {"c": 1}}}, config).record == {"a": {"b": {"c": 1}}}
    assert redact_record({"a": [[1]]}, config).record == {"a": [[1]]}
    with pytest.raises(LogRedactError):
        redact_record({"a": {"b": {"c": {}}}}, config)
    with pytest.raises(LogRedactError):
        redact_record({"a": [[[]]]}, config)


def test_redact_string_rejects_non_string():
    with pytest.raises(LogRedactError):
        redact_string(None)  # type: ignore[arg-type]


# --- invalid config --------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"placeholder": ""},
        {"placeholder": "x" * 65},
        {"placeholder": "bad\n"},
        {"placeholder": 1},
        {"extra_sensitive_keys": "ssn"},
        {"extra_sensitive_keys": ["ssn"]},
        {"extra_sensitive_keys": ("",)},
        {"extra_sensitive_keys": ("ssn\n",)},
        {"extra_sensitive_keys": ("a b",)},
        {"extra_sensitive_keys": ("__",)},
        {"extra_sensitive_keys": ("k" * 65,)},
        {"extra_sensitive_keys": (1,)},
        {"redact_emails": 1},
        {"max_depth": 0},
        {"max_depth": 257},
        {"max_depth": -1},
        {"max_depth": True},
        {"max_depth": 2.0},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(LogRedactError):
        RedactionConfig(**kwargs)


@pytest.mark.parametrize("config", [{}, 0, "x", {"placeholder": "***"}])
def test_config_argument_must_be_redaction_config(config):
    with pytest.raises(LogRedactError):
        redact_record({"a": 1}, config)  # type: ignore[arg-type]
    with pytest.raises(LogRedactError):
        redact_string("a", config)  # type: ignore[arg-type]


def test_config_boundaries_accepted():
    assert RedactionConfig(placeholder="x" * 64, max_depth=256).max_depth == 256
    assert RedactionConfig(max_depth=1).max_depth == 1
    assert "ssn" in RedactionConfig(extra_sensitive_keys=("S.S-N",)).sensitive_fragments
