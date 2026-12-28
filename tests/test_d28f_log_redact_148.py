import json
import unittest
from types import MappingProxyType

from repo_ready.d28f_log_redact_148 import (
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Token-shaped stand-ins are assembled from parts so no full credential literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234-abcd-5678"
OPENAI_KEY = "sk" + "-" + "Zq9" * 8
BEARER = "Bearer " + "eyJ" + "hbGc.payload.sig"


class TestRedactText(unittest.TestCase):
    def test_each_rule(self) -> None:
        cases = [
            (f"auth {BEARER} ok", f"auth Bearer {REDACTED} ok", "bearer-token"),
            ("bearer abc123== end", f"bearer {REDACTED} end", "bearer-token"),
            (f"key {AWS_KEY}.", f"key {REDACTED}.", "aws-access-key-id"),
            (f"gh {GITHUB_TOKEN}", f"gh {REDACTED}", "github-token"),
            (f"slack {SLACK_TOKEN}", f"slack {REDACTED}", "slack-token"),
            (f"llm {OPENAI_KEY}", f"llm {REDACTED}", "openai-api-key"),
            ("db postgres://app:hunter2@db/x", f"db postgres://app:{REDACTED}@db/x", "url-credentials"),
            ("login password=hunter2 user=bob", f"login password={REDACTED} user=bob", "secret-assignment"),
            ("api_key: hunter2, next", f"api_key: {REDACTED}, next", "secret-assignment"),
            ("mail alice.b+x@example.com now", f"mail {REDACTED} now", "email"),
        ]
        for text, expected, rule in cases:
            with self.subTest(rule=rule, text=text):
                self.assertEqual(redact_text(text), (expected, (rule,)))

    def test_clean_and_empty_text_unchanged(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))
        self.assertEqual(redact_text("GET /health 200 in 3ms"), ("GET /health 200 in 3ms", ()))
        self.assertEqual(redact_text("token count=5"), ("token count=5", ()))

    def test_boundaries_of_token_shapes(self) -> None:
        short_aws = "AKIA" + "ABC" * 5  # 15 chars after prefix
        short_sk = "sk-" + "a" * 19
        self.assertEqual(redact_text(short_aws), (short_aws, ()))
        self.assertEqual(redact_text(short_sk), (short_sk, ()))
        self.assertEqual(redact_text("sk-" + "a" * 20), (REDACTED, ("openai-api-key",)))

    def test_multiple_rules_reported_in_rule_order(self) -> None:
        text = f"bob@example.com sent {BEARER} with {AWS_KEY}"
        redacted, rules = redact_text(text)
        self.assertEqual(redacted, f"{REDACTED} sent Bearer {REDACTED} with {REDACTED}")
        self.assertEqual(rules, ("bearer-token", "aws-access-key-id", "email"))

    def test_idempotent(self) -> None:
        once, _ = redact_text(f"password=hunter2 {BEARER} postgres://u:p@h")
        self.assertEqual(redact_text(once), (once, ()))

    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact_text("secret=hunter2", "***"), ("secret=***", ("secret-assignment",)))

    def test_rejects_invalid_arguments(self) -> None:
        for args in ((None,), (b"bytes",), ("x", ""), ("x", 3)):
            with self.subTest(args=args), self.assertRaises(LogRedactError):
                redact_text(*args)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": f"request from carol@example.com with {BEARER}",
            "level": "info",
            "headers": {"Authorization": BEARER, "Accept": "json"},
            "user": {"password": "hunter2", "id": 7},
            "tags": ["ok", f"key={AWS_KEY}"],
            "latency_ms": 12.5,
            "retry": False,
            "parent": None,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertTrue(result.changed)
        self.assertEqual(
            result.record,
            {
                "headers": {"Accept": "json", "Authorization": REDACTED},
                "latency_ms": 12.5,
                "level": "info",
                "msg": f"request from {REDACTED} with Bearer {REDACTED}",
                "parent": None,
                "retry": False,
                "tags": ["ok", f"key={REDACTED}"],
                "user": {"id": 7, "password": REDACTED},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/headers/Authorization", "sensitive-key"),
                Redaction("/msg", "bearer-token"),
                Redaction("/msg", "email"),
                Redaction("/tags/1", "aws-access-key-id"),
                Redaction("/user/password", "sensitive-key"),
            ),
        )

    def test_does_not_mutate_input(self) -> None:
        record = {"password": "hunter2", "nested": {"list": ["a@b.io"]}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_empty_and_clean_records(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redactions=()))
        clean = redact_record({"b": 1, "a": [], "c": {}})
        self.assertFalse(clean.changed)
        self.assertEqual(list(clean.record), ["a", "b", "c"])

    def test_sensitive_key_variants(self) -> None:
        keys = ["API_KEY", "apiKey", "x-api-key", "clientSecret", "access_token", "db.passwd", "privateKey"]
        result = redact_record({key: "hunter2" for key in keys})
        self.assertEqual(set(result.record.values()), {REDACTED})
        self.assertEqual(len(result.redactions), len(keys))

    def test_sensitive_container_replaced_wholesale(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "pin": 1234}})
        self.assertEqual(result.record, {"credentials": REDACTED})
        self.assertEqual(result.redactions, (Redaction("/credentials", "sensitive-key"),))

    def test_deterministic_regardless_of_key_order(self) -> None:
        first = redact_record({"z": "a@b.io", "token": "x", "a": ["c@d.io"]})
        second = redact_record({"a": ["c@d.io"], "token": "x", "z": "a@b.io"})
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "token", "z"])
        self.assertEqual([r.path for r in first.redactions], ["/a/0", "/token", "/z"])

    def test_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "e@f.io"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "email"),))

    def test_tuples_and_mapping_proxies_accepted(self) -> None:
        result = redact_record(MappingProxyType({"items": ("a@b.io", 1)}))
        self.assertEqual(result.record, {"items": [REDACTED, 1]})

    def test_already_redacted_record_is_stable(self) -> None:
        once = redact_record({"password": "hunter2", "msg": "secret=hunter2"}).record
        again = redact_record(once)
        self.assertEqual(again.record, once)
        self.assertEqual(again.redactions, ())

    def test_custom_config(self) -> None:
        config = RedactionConfig(sensitive_keys={"Session-ID"}, placeholder="<hidden>")
        result = redact_record({"session_id": "abc", "password": "hunter2"}, config)
        self.assertEqual(result.record, {"password": "hunter2", "session_id": "<hidden>"})
        self.assertEqual(config.sensitive_keys, frozenset({"sessionid"}))

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": [1]}}, config).record, {"a": {"b": [1]}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": [[1]]}}, config)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "not a record",
            {1: "int key"},
            {"a": {("t",): 1}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": b"bytes"},
            {"a": {1, 2}},
            {"password": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"max_depth": 3})


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.placeholder, REDACTED)
        self.assertIn("password", config.sensitive_keys)

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"sensitive_keys": "password"},
            {"sensitive_keys": 5},
            {"sensitive_keys": [1]},
            {"sensitive_keys": ["--"]},
            {"placeholder": ""},
            {"placeholder": "  "},
            {"placeholder": "a\nb"},
            {"placeholder": None},
            {"max_depth": 0},
            {"max_depth": True},
            {"max_depth": 2.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)

    def test_empty_sensitive_keys_disables_key_rule(self) -> None:
        result = redact_record({"password": "hunter2"}, RedactionConfig(sensitive_keys=()))
        self.assertEqual(result.record, {"password": "hunter2"})


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip_sorted_and_compact(self) -> None:
        line = json.dumps({"msg": "from dave@example.com", "api_key": "hunter2", "n": 1})
        self.assertEqual(
            redact_json_line(line),
            f'{{"api_key":"{REDACTED}","msg":"from {REDACTED}","n":1}}',
        )

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')

    def test_rejects_invalid_lines(self) -> None:
        for line in (None, 3, "", "   ", "{not json", "[1, 2]", '"text"', '{"a": NaN}', '{"a": Infinity}'):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
