import json
import unittest

from repo_ready.d28f_log_redact_228 import (
    DEFAULT_MASK,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Credential-shaped values are assembled from parts so no full literal sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
BEARER = "abc" + "123.def-456_ghi"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        text, hits = redact_text(f"Authorization: Bearer {BEARER}")
        self.assertEqual(text, "Authorization: Bearer [REDACTED]")
        self.assertEqual(hits, (("bearer-token", 1),))

    def test_key_value_secrets_keep_key_name(self) -> None:
        text, hits = redact_text("login password=hunter2 api_key: s3cr3t, token=abc&x=1")
        self.assertEqual(text, "login password=[REDACTED] api_key: [REDACTED], token=[REDACTED]&x=1")
        self.assertEqual(hits, (("key-value-secret", 3),))

    def test_aws_access_key(self) -> None:
        text, hits = redact_text(f"key {AWS_KEY} used")
        self.assertEqual(text, "key [REDACTED] used")
        self.assertEqual(hits, (("aws-access-key-id", 1),))

    def test_email(self) -> None:
        text, hits = redact_text("sent to alice.smith+logs@mail.example.org today")
        self.assertEqual(text, "sent to [REDACTED] today")
        self.assertEqual(hits, (("email", 1),))

    def test_url_credentials_not_split_into_email(self) -> None:
        text, hits = redact_text("connect postgres://admin:hunter2@db.example.com/app")
        self.assertEqual(text, "connect postgres://[REDACTED]@db.example.com/app")
        self.assertEqual(hits, (("url-credentials", 1),))

    def test_rules_report_in_fixed_order(self) -> None:
        _, hits = redact_text(f"bob@example.com {AWS_KEY} Bearer {BEARER} secret=x")
        self.assertEqual(
            [rule for rule, _ in hits],
            ["bearer-token", "key-value-secret", "aws-access-key-id", "email"],
        )

    def test_clean_and_empty_text_unchanged(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))
        self.assertEqual(redact_text("GET /health 200 in 3ms"), ("GET /health 200 in 3ms", ()))

    def test_near_misses_unchanged(self) -> None:
        for text in ("AKIA" + "ABCD" * 3, "user@localhost", "Bearer", "tokens are fine", "@example.com"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_is_idempotent(self) -> None:
        once, _ = redact_text(f"password=hunter2 Bearer {BEARER} me@example.com")
        self.assertEqual(redact_text(once), (once, ()))

    def test_custom_mask_with_backslash(self) -> None:
        self.assertEqual(redact_text("secret=x", mask="\\1***")[0], "secret=\\1***")

    def test_rejects_bad_input(self) -> None:
        for args in ((None,), (b"bytes",), ("x", ""), ("x", "  "), ("x", 3)):
            with self.subTest(args=args), self.assertRaises(LogRedactError):
                redact_text(*args)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": f"login ok for carol@example.com with Bearer {BEARER}",
            "level": "info",
            "headers": {"Authorization": f"Bearer {BEARER}", "Accept": "application/json"},
            "user": {"Password": "hunter2", "id": 7},
            "tags": ["a", "api-key=hunter2"],
            "latency": 1.5,
            "ok": True,
            "extra": None,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertTrue(result.redacted)
        self.assertEqual(
            result.record,
            {
                "extra": None,
                "headers": {"Accept": "application/json", "Authorization": DEFAULT_MASK},
                "latency": 1.5,
                "level": "info",
                "msg": "login ok for [REDACTED] with Bearer [REDACTED]",
                "ok": True,
                "tags": ["a", "api-key=[REDACTED]"],
                "user": {"Password": DEFAULT_MASK, "id": 7},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/headers/Authorization", "sensitive-key", 1),
                Redaction("/msg", "bearer-token", 1),
                Redaction("/msg", "email", 1),
                Redaction("/tags/1", "key-value-secret", 1),
                Redaction("/user/Password", "sensitive-key", 1),
            ),
        )

    def test_output_keys_sorted_and_deterministic(self) -> None:
        record = {"b": "x@example.com", "a": {"z": 1, "y": "token=t"}}
        first = redact_record(record)
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(list(first.record["a"]), ["y", "z"])
        self.assertEqual(first, redact_record(dict(reversed(list(record.items())))))

    def test_does_not_mutate_input(self) -> None:
        record = {"password": "hunter2", "nested": {"msg": "me@example.com"}, "items": ["secret=x"]}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_sensitive_key_variants_and_whole_value(self) -> None:
        record = {"api_key": "k", "API-KEY": "k", "clientSecret": {"nested": "v"}, "refresh_token": ["a"], "cookie": 5}
        result = redact_record(record)
        self.assertEqual(set(result.record.values()), {DEFAULT_MASK})
        self.assertEqual({r.rule for r in result.redactions}, {"sensitive-key"})

    def test_null_sensitive_value_kept(self) -> None:
        result = redact_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertFalse(result.redacted)

    def test_empty_record_and_containers(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redactions=()))
        result = redact_record({"a": [], "b": {}, "c": ""})
        self.assertEqual(result.record, {"a": [], "b": {}, "c": ""})
        self.assertFalse(result.redacted)

    def test_json_pointer_escaping(self) -> None:
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "email", 1),))

    def test_counts_multiple_matches(self) -> None:
        result = redact_record({"msg": "a@example.com, b@example.com"})
        self.assertEqual(result.redactions, (Redaction("/msg", "email", 2),))

    def test_custom_config(self) -> None:
        config = RedactionConfig(mask="***", sensitive_keys=frozenset({"Session-Id"}))
        result = redact_record({"session_id": "abc", "password": "hunter2", "msg": "secret=x"}, config)
        self.assertEqual(result.record, {"msg": "secret=***", "password": "hunter2", "session_id": "***"})

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": "x"}}, config).record, {"a": {"b": "x"}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": "x"}}}, config)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [["x"]]}, config)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": ("tuple",)},
            {"a": {"x"}},
            {"a": b"bytes"},
            {"a": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, config={"mask": "x"})


class TestRedactionConfig(unittest.TestCase):
    def test_defaults_and_compaction(self) -> None:
        config = RedactionConfig(sensitive_keys={"X-Api-Key", "x_api_key"})
        self.assertEqual(config.sensitive_keys, frozenset({"xapikey"}))
        self.assertEqual(RedactionConfig().mask, DEFAULT_MASK)
        self.assertIn("password", RedactionConfig().sensitive_keys)

    def test_empty_sensitive_keys_allowed(self) -> None:
        result = redact_record({"password": "hunter2"}, RedactionConfig(sensitive_keys=frozenset()))
        self.assertEqual(result.record, {"password": "hunter2"})

    def test_rejects_invalid_settings(self) -> None:
        bad = [
            {"mask": ""},
            {"mask": " "},
            {"mask": None},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": True},
            {"max_depth": 1.5},
            {"sensitive_keys": "password"},
            {"sensitive_keys": None},
            {"sensitive_keys": {"--"}},
            {"sensitive_keys": {3}},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)


class TestRedactRecords(unittest.TestCase):
    def test_preserves_input_order(self) -> None:
        results = redact_records(iter([{"n": 2, "secret": "x"}, {"n": 1}]))
        self.assertEqual([r.record["n"] for r in results], [2, 1])
        self.assertEqual([r.redacted for r in results], [True, False])

    def test_empty_input(self) -> None:
        self.assertEqual(redact_records([]), [])

    def test_reports_failing_index(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^record 1: "):
            redact_records([{}, {"a": float("nan")}])

    def test_rejects_non_iterables(self) -> None:
        for records in (None, 3, "abc", b"abc", {"a": 1}):
            with self.subTest(records=records), self.assertRaises(LogRedactError):
                redact_records(records)


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip(self) -> None:
        line = json.dumps({"msg": "mail dave@example.com", "token": "t", "level": "warn", "note": "café"})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"warn","msg":"mail [REDACTED]","note":"café","token":"[REDACTED]"}',
        )

    def test_rejects_malformed_lines(self) -> None:
        for line in ("", "   \n", "{not json", "[1, 2]", '"text"', "null", '{"a": NaN}', '{"a": Infinity}', None, b"{}"):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
