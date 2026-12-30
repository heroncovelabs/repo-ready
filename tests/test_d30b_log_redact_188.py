import json
import unittest
from collections import OrderedDict

from repo_ready.d30b_log_redact_188 import (
    DEFAULT_SENSITIVE_KEYS,
    MAX_DEPTH_LIMIT,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    normalize_key,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Token-shaped values are assembled from parts so no full literal sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890-abc"


def nested(depth: int) -> dict:
    """A record whose containers are nested ``depth`` levels deep (the record is level 1)."""
    record: dict = {}
    for _ in range(depth - 1):
        record = {"n": record}
    return record


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.DEF-123_~+/=="), f"Authorization: Bearer {REDACTED}")
        self.assertEqual(redact_text("bearer hunter2 ok"), f"bearer {REDACTED} ok")

    def test_url_credentials_keep_user_and_host(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://app:hunter2@db.internal:5432/main"),
            f"connect postgres://app:{REDACTED}@db.internal:5432/main",
        )

    def test_credential_assignments(self) -> None:
        self.assertEqual(redact_text("password=hunter2 user=bob"), f"password={REDACTED} user=bob")
        self.assertEqual(redact_text('db_password: "hunter2"'), f'db_password: "{REDACTED}"')
        self.assertEqual(redact_text("API-KEY=abc123&x=1"), f"API-KEY={REDACTED}&x=1")
        self.assertEqual(redact_text("token: Bearer abc"), f"token: Bearer {REDACTED}")

    def test_provider_api_keys(self) -> None:
        self.assertEqual(redact_text(f"key {AWS_KEY} used"), f"key {REDACTED} used")
        self.assertEqual(redact_text(f"gh {GITHUB_TOKEN}"), f"gh {REDACTED}")
        self.assertEqual(redact_text(f"slack {SLACK_TOKEN}"), f"slack {REDACTED}")

    def test_email_addresses(self) -> None:
        self.assertEqual(
            redact_text("from alice.smith+logs@mail.example.co.uk to bob@example.org."),
            f"from {REDACTED} to {REDACTED}.",
        )

    def test_custom_placeholder(self) -> None:
        config = RedactionConfig(placeholder="***")
        self.assertEqual(redact_text("mail bob@example.org", config), "mail ***")

    def test_leaves_innocent_text_alone(self) -> None:
        for text in ("", "plain message", "user@localhost", "AKIA123", "ghp_short", "x = 1", "a@b"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_is_idempotent(self) -> None:
        text = f"Bearer abc password=hunter2 https://u:p@h {AWS_KEY} bob@example.org"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)
        self.assertNotIn("hunter2", once)
        self.assertNotIn(AWS_KEY, once)

    def test_rejects_non_string(self) -> None:
        for value in (None, b"text", 3, ["a"]):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "login by alice@example.com",
            "level": "info",
            "password": "hunter2",
            "http": {"headers": {"Authorization": "Bearer abc", "Accept": "*/*"}, "status": 200},
            "tags": ["ok", f"key={AWS_KEY}"],
            "elapsed": 1.5,
            "retry": False,
            "parent": None,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "elapsed": 1.5,
                "http": {"headers": {"Accept": "*/*", "Authorization": REDACTED}, "status": 200},
                "level": "info",
                "msg": f"login by {REDACTED}",
                "parent": None,
                "password": REDACTED,
                "retry": False,
                "tags": ["ok", f"key={REDACTED}"],
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/http/headers/Authorization", "sensitive-key"),
                Redaction("/msg", "email"),
                Redaction("/password", "sensitive-key"),
                Redaction("/tags/1", "aws-access-key"),
            ),
        )
        self.assertTrue(result.redacted)

    def test_does_not_mutate_input(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "bob@example.org"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, redactions=()))
        self.assertFalse(result.redacted)

    def test_sensitive_key_matching_is_normalized(self) -> None:
        record = {"API-Key": "x", "Set_Cookie": "y", "X.Auth.Token": "z", "tokenizer": "bpe", "tokens_used": 12}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"API-Key": REDACTED, "Set_Cookie": REDACTED, "X.Auth.Token": REDACTED, "tokenizer": "bpe", "tokens_used": 12},
        )

    def test_sensitive_key_replaces_any_value(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "pin": 1234}, "secret": [1, 2], "token": None})
        self.assertEqual(result.record, {"credentials": REDACTED, "secret": REDACTED, "token": REDACTED})

    def test_multiple_matches_are_counted_per_rule(self) -> None:
        result = redact_record({"msg": "a@example.com b@example.com password=hunter2"})
        self.assertEqual(
            result.redactions,
            (Redaction("/msg", "credential-assignment", 1), Redaction("/msg", "email", 2)),
        )

    def test_custom_sensitive_keys(self) -> None:
        config = RedactionConfig(sensitive_keys=("SSN", "card-number"))
        result = redact_record({"ssn": "123", "card_number": "4111", "password": "kept"}, config)
        self.assertEqual(result.record, {"card_number": REDACTED, "password": "kept", "ssn": REDACTED})
        self.assertEqual(config.sensitive_keys, frozenset({"ssn", "cardnumber"}))

    def test_empty_sensitive_keys_still_scans_text(self) -> None:
        config = RedactionConfig(sensitive_keys=())
        result = redact_record({"password": "hunter2", "msg": "password=hunter2"}, config)
        self.assertEqual(result.record, {"msg": f"password={REDACTED}", "password": "hunter2"})

    def test_pointer_escaping_and_list_order(self) -> None:
        result = redact_record({"a/b~c": ["x", "bob@example.org"] * 6})
        paths = [r.path for r in result.redactions]
        self.assertEqual(paths[0], "/a~1b~0c/1")
        self.assertEqual(paths, [f"/a~1b~0c/{i}" for i in range(1, 12, 2)])

    def test_is_deterministic_regardless_of_key_order(self) -> None:
        first = redact_record({"b": "bob@example.org", "password": "x", "a": 1})
        second = redact_record(OrderedDict([("a", 1), ("password", "x"), ("b", "bob@example.org")]))
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "b", "password"])

    def test_max_depth_boundaries(self) -> None:
        config = RedactionConfig(max_depth=3)
        redact_record(nested(3), config)
        with self.assertRaises(LogRedactError):
            redact_record(nested(4), config)
        with self.assertRaises(LogRedactError):
            redact_record({"n": {"n": [[]]}}, config)
        redact_record({"n": {"n": []}}, config)
        redact_record({}, RedactionConfig(max_depth=1))
        with self.assertRaises(LogRedactError):
            redact_record({"n": []}, RedactionConfig(max_depth=1))
        redact_record(nested(MAX_DEPTH_LIMIT), RedactionConfig(max_depth=MAX_DEPTH_LIMIT))

    def test_depth_is_checked_inside_sensitive_values(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": nested(3)}, RedactionConfig(max_depth=3))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            "{}",
            [("a", 1)],
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": -float("inf")},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": object()},
            {"password": {"x": object()}},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.placeholder, REDACTED)
        self.assertEqual(config.max_depth, 32)
        self.assertEqual(config.sensitive_keys, DEFAULT_SENSITIVE_KEYS)

    def test_rejects_invalid_options(self) -> None:
        bad = [
            {"sensitive_keys": "password"},
            {"sensitive_keys": b"password"},
            {"sensitive_keys": 3},
            {"sensitive_keys": ["ok", ""]},
            {"sensitive_keys": ["--"]},
            {"sensitive_keys": [1]},
            {"placeholder": ""},
            {"placeholder": "has space"},
            {"placeholder": "x\n"},
            {"placeholder": "█"},
            {"placeholder": "x" * 65},
            {"placeholder": None},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": MAX_DEPTH_LIMIT + 1},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "3"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)

    def test_accepts_boundary_options(self) -> None:
        RedactionConfig(placeholder="x" * 64, max_depth=1)
        RedactionConfig(placeholder="#", max_depth=MAX_DEPTH_LIMIT)

    def test_normalize_key(self) -> None:
        self.assertEqual(normalize_key("X-Api_Key"), "xapikey")
        self.assertEqual(normalize_key("--"), "")
        with self.assertRaises(LogRedactError):
            normalize_key(5)


class TestRedactRecords(unittest.TestCase):
    def test_keeps_input_order(self) -> None:
        results = redact_records([{"token": "x"}, {}, {"msg": "bob@example.org"}])
        self.assertEqual([r.record for r in results], [{"token": REDACTED}, {}, {"msg": REDACTED}])

    def test_empty_sequence(self) -> None:
        self.assertEqual(redact_records([]), ())

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^record 1: "):
            redact_records([{}, {"a": float("nan")}])

    def test_rejects_non_sequences(self) -> None:
        for records in (None, "{}", b"{}", {"a": 1}, 3):
            with self.subTest(records=records), self.assertRaises(LogRedactError):
                redact_records(records)


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path(self) -> None:
        line = '{"msg":"user bob@example.org","Authorization":"Bearer abc","n":1,"name":"Zoë"}'
        self.assertEqual(
            redact_json_line(line),
            f'{{"Authorization":"{REDACTED}","msg":"user {REDACTED}","n":1,"name":"Zoë"}}',
        )

    def test_output_is_valid_json_and_stable(self) -> None:
        line = '{"b": [1, 2.5, true, null], "a": {}}'
        output = redact_json_line(line)
        self.assertEqual(output, '{"a":{},"b":[1,2.5,true,null]}')
        self.assertEqual(redact_json_line(output), output)
        self.assertEqual(json.loads(output), json.loads(line))

    def test_respects_config(self) -> None:
        config = RedactionConfig(placeholder="<x>", max_depth=2)
        self.assertEqual(redact_json_line('{"a":{"password":1}}', config), '{"a":{"password":"<x>"}}')
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":{"b":{}}}', config)

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            " ",
            '{"a":1}\n',
            ' {"a":1}',
            '{"a":1} ',
            "{not json",
            '{"a":1}{"b":2}',
            '{"a":1,"a":2}',
            '{"a":{"b":1,"b":2}}',
            '{"a":NaN}',
            '{"a":-Infinity}',
            "[]",
            '"text"',
            "1",
            "null",
            "[" * 100000 + "]" * 100000,
        ]
        for line in bad:
            with self.subTest(line=line[:20]), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_rejects_non_string(self) -> None:
        for line in (None, b'{"a":1}', {"a": 1}):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
