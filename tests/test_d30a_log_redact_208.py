import json
import unittest

from repo_ready.d30a_log_redact_208 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
)

# Credential-shaped values are assembled from parts so no full literal sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xoxb" + "-" + "1234567890-abcdef"
SK_KEY = "sk" + "-" + "Zy9" * 8
BEARER_VALUE = "eyJhbGciOi" + "Jub25lIn0.abc-def_123"


class TestRedactRecordHappyPath(unittest.TestCase):
    def test_sensitive_keys_are_replaced_whole(self) -> None:
        record = {
            "password": "hunter2",
            "apiKey": 12345,
            "Authorization": "Basic abc",
            "session_id": "s1",
            "client-secret": {"nested": "value"},
            "refresh_token": ["a", "b"],
            "user": "alice",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Authorization": REDACTED,
                "apiKey": REDACTED,
                "client-secret": REDACTED,
                "password": REDACTED,
                "refresh_token": REDACTED,
                "session_id": REDACTED,
                "user": "alice",
            },
        )
        self.assertEqual(result.rule_counts, {"sensitive-key": 6})

    def test_none_under_sensitive_key_is_kept(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertEqual(result.redactions, ())

    def test_bearer_token_in_message(self) -> None:
        result = redact_record({"msg": f"sent header bearer {BEARER_VALUE} ok"})
        self.assertEqual(result.record, {"msg": f"sent header bearer {REDACTED} ok"})
        self.assertEqual(result.redactions, (Redaction(("msg",), "bearer-token"),))

    def test_bearer_token_length_boundary(self) -> None:
        self.assertEqual(redact_record({"m": "Bearer " + "a" * 15}).record, {"m": "Bearer " + "a" * 15})
        self.assertEqual(redact_record({"m": "Bearer " + "a" * 16}).record, {"m": f"Bearer {REDACTED}"})

    def test_api_key_shapes(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, SK_KEY):
            with self.subTest(key=key):
                result = redact_record({"msg": f"using {key} now"})
                self.assertEqual(result.record, {"msg": f"using {REDACTED} now"})
                self.assertEqual(result.rule_counts, {"api-key": 1})

    def test_url_credentials_keep_user_and_host(self) -> None:
        result = redact_record({"dsn": "postgres://app:hunter2@db.example.com:5432/main"})
        self.assertEqual(result.record, {"dsn": f"postgres://app:{REDACTED}@db.example.com:5432/main"})
        self.assertEqual(result.rule_counts, {"url-credential": 1})

    def test_inline_credential_assignments(self) -> None:
        result = redact_record({"msg": "login password=hunter2, api_key: abc123; pwd=xyz&next=1"})
        self.assertEqual(
            result.record,
            {"msg": f"login password={REDACTED}, api_key: {REDACTED}; pwd={REDACTED}&next=1"},
        )
        self.assertEqual(result.rule_counts, {"credential-assignment": 3})

    def test_email_addresses(self) -> None:
        result = redact_record({"msg": "from alice.smith+logs@mail.example.org to bob@example.io"})
        self.assertEqual(result.record, {"msg": f"from {REDACTED} to {REDACTED}"})
        self.assertEqual(result.rule_counts, {"email": 2})

    def test_nested_structures_and_paths(self) -> None:
        record = {
            "request": {"headers": {"X-Api-Key": "k"}, "body": ["ok", "mail carol@example.com"]},
            "level": "info",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "level": "info",
                "request": {"body": ["ok", f"mail {REDACTED}"], "headers": {"X-Api-Key": REDACTED}},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction(("request", "body", 1), "email"),
                Redaction(("request", "headers", "X-Api-Key"), "sensitive-key"),
            ),
        )

    def test_non_string_scalars_pass_through(self) -> None:
        record = {"count": 3, "ratio": 0.5, "ok": True, "missing": None}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "hunter2", "items": [{"email": "x"}]}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_custom_config(self) -> None:
        config = RedactionConfig(placeholder="***", extra_sensitive_keys=("ssn", "card.number"))
        result = redact_record({"SSN": "123", "card_number": "4111", "note": "token=abc"}, config)
        self.assertEqual(result.record, {"SSN": "***", "card_number": "***", "note": "token=***"})

    def test_already_redacted_text_is_stable(self) -> None:
        once = redact_record({"msg": f"Bearer {BEARER_VALUE} password=hunter2 eve@example.net"}).record
        twice = redact_record(once)
        self.assertEqual(twice.record, once)
        self.assertEqual(twice.redactions, ())


class TestRedactRecordEdgeCases(unittest.TestCase):
    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redactions=()))

    def test_empty_string_and_list(self) -> None:
        result = redact_record({"msg": "", "tags": []})
        self.assertEqual(result.record, {"msg": "", "tags": []})
        self.assertEqual(result.rule_counts, {})

    def test_benign_text_is_untouched(self) -> None:
        text = "user@ alone, token count 5, bearer of news, sk-short, AKIA123"
        self.assertEqual(redact_record({"msg": text}).record, {"msg": text})

    def test_output_keys_are_sorted_and_deterministic(self) -> None:
        record = {"b": "x@example.com", "a": {"z": 1, "y": "password=p"}, "c": [AWS_KEY]}
        first = redact_record(record)
        self.assertEqual(list(first.record), ["a", "b", "c"])
        self.assertEqual(list(first.record["a"]), ["y", "z"])
        self.assertEqual([r.path for r in first.redactions], [("a", "y"), ("b",), ("c", 0)])
        self.assertEqual(redact_record(dict(reversed(list(record.items())))), first)

    def test_rule_counts_are_sorted(self) -> None:
        result = redact_record({"z": "e@example.com", "a": "password=x", "m": "f@example.com"})
        self.assertEqual(list(result.rule_counts.items()), [("credential-assignment", 1), ("email", 2)])

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": {"c": 1}}}, config).record, {"a": {"b": {"c": 1}}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": {}}}}, config)
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": [[1]]}}, config)
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"secret": {"c": {}}}}, config)

    def test_flat_records_allowed_at_depth_one(self) -> None:
        config = RedactionConfig(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, config).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, config)

    def test_default_depth(self) -> None:
        deep: dict = {}
        node = deep
        for _ in range(DEFAULT_MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        redact_record(deep)
        node["n"] = {}
        with self.assertRaises(LogRedactError):
            redact_record(deep)


class TestRedactRecordInvalidInput(unittest.TestCase):
    def test_rejects_non_mapping_record(self) -> None:
        for record in (None, [], "{}", 3, [("a", 1)]):
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_malformed_values(self) -> None:
        bad = [
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": object()},
            {"password": float("nan")},
            {"token": [object()]},
            {"secret": {1: "x"}},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config_type(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual((config.placeholder, config.extra_sensitive_keys, config.max_depth), (REDACTED, (), 32))

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"placeholder": ""},
            {"placeholder": " "},
            {"placeholder": " x"},
            {"placeholder": "x "},
            {"placeholder": "x\n"},
            {"placeholder": "a\tb"},
            {"placeholder": None},
            {"extra_sensitive_keys": ["ssn"]},
            {"extra_sensitive_keys": ("",)},
            {"extra_sensitive_keys": ("ssn\n",)},
            {"extra_sensitive_keys": ("a b",)},
            {"extra_sensitive_keys": ("__",)},
            {"extra_sensitive_keys": (3,)},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": 257},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "3"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)

    def test_accepts_boundaries(self) -> None:
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionConfig(max_depth=256).max_depth, 256)
        self.assertEqual(RedactionConfig(placeholder="<hidden value>").placeholder, "<hidden value>")


class TestRedactJsonLine(unittest.TestCase):
    def test_returns_canonical_json(self) -> None:
        line = json.dumps({"msg": "hi bob@example.com", "level": "warn", "password": "hunter2"})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"warn","msg":"hi [REDACTED]","password":"[REDACTED]"}',
        )

    def test_keeps_unicode_and_surrounding_whitespace(self) -> None:
        self.assertEqual(redact_json_line('  {"msg": "café"}  '), '{"msg":"café"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_uses_config(self) -> None:
        self.assertEqual(redact_json_line('{"token": "x"}', RedactionConfig(placeholder="#")), '{"token":"#"}')

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            "{not json",
            "[]",
            '"text"',
            "null",
            "3",
            '{"a": 1} {"b": 2}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 2}}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_rejects_non_string(self) -> None:
        for line in (None, b"{}", {"a": 1}):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_rejects_excess_depth(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": 1}}', RedactionConfig(max_depth=1))
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": ' + "[" * 100_000 + "]" * 100_000 + "}")


if __name__ == "__main__":
    unittest.main()
