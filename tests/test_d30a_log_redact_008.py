import json
import math
import unittest

from repo_ready.d30a_log_redact_008 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in source.
BEARER = "Bearer " + "abc" + "DEF" + ".123-_~+/="
OPENAI_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
GITHUB_KEY = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1"
SLACK_KEY = "xox" + "b-" + "1234567890-abc"
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
EMAIL = "jane.doe+ops@example.co.uk"


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("auth: " + BEARER), "auth: Bearer " + REDACTED)

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc123"), "Bearer " + REDACTED)

    def test_token_shapes_are_redacted(self) -> None:
        for token in (OPENAI_KEY, GITHUB_KEY, SLACK_KEY, AWS_KEY):
            with self.subTest(token=token[:4]):
                self.assertEqual(redact_text(f"key={token}"), f"key={REDACTED}")

    def test_key_value_secrets_are_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=abc123"), f"api_key={REDACTED}")
        self.assertEqual(redact_text("password: hunter2"), f"password: {REDACTED}")
        self.assertEqual(redact_text('token="xyz 9"'), f"token={REDACTED}")
        self.assertEqual(redact_text("client-secret=s3cr3t&x=1"), f"client-secret={REDACTED}&x=1")

    def test_url_credentials_are_redacted(self) -> None:
        self.assertEqual(
            redact_text("db=postgres://admin:pw@db.internal/app"),
            f"db=postgres://{REDACTED}@db.internal/app",
        )

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"user {EMAIL} logged in"), f"user {REDACTED_EMAIL} logged in")

    def test_plain_text_is_unchanged(self) -> None:
        text = "request completed in 12ms for /api/items"
        self.assertEqual(redact_text(text), text)

    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"{BEARER} {EMAIL} password=x")
        self.assertEqual(redact_text(once), once)

    def test_rejects_non_string(self) -> None:
        for bad in (None, 1, b"bytes", ["a"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_sensitive_keys_are_replaced_wholesale(self) -> None:
        result = redact_record({"password": "hunter2", "Api-Key": 12345, "msg": "ok"})
        self.assertEqual(result.record, {"password": REDACTED, "Api-Key": REDACTED, "msg": "ok"})
        self.assertEqual(
            result.redactions,
            (Redaction("$.password", "sensitive_key"), Redaction("$.Api-Key", "sensitive_key")),
        )

    def test_sensitive_key_with_none_value_stays_none(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.redactions, ())

    def test_sensitive_key_with_nested_value_is_replaced(self) -> None:
        result = redact_record({"credentials": {"user": "a"}})
        self.assertEqual(result.record, {"credentials": REDACTED})

    def test_nested_strings_and_lists_are_redacted_with_paths(self) -> None:
        record = {
            "req": {"headers": [f"Authorization: {BEARER}", "ok"], "user": EMAIL},
            "n": 3,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "req": {"headers": [f"Authorization: Bearer {REDACTED}", "ok"], "user": REDACTED_EMAIL},
                "n": 3,
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("$.req.headers[0]", "bearer_token"),
                Redaction("$.req.user", "email"),
            ),
        )

    def test_tuple_values_become_lists(self) -> None:
        result = redact_record({"items": ("a", EMAIL)})
        self.assertEqual(result.record, {"items": ["a", REDACTED_EMAIL]})

    def test_scalar_values_pass_through(self) -> None:
        record = {"a": True, "b": False, "c": None, "d": 0, "e": -(2**80), "f": 1.5, "g": ""}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, redactions=()))

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "x", "nested": {"m": EMAIL}}
        redact_record(record)
        self.assertEqual(record, {"password": "x", "nested": {"m": EMAIL}})

    def test_output_keeps_insertion_order(self) -> None:
        result = redact_record({"z": 1, "a": 2, "m": 3})
        self.assertEqual(list(result.record), ["z", "a", "m"])

    def test_redaction_order_is_deterministic(self) -> None:
        record = {"b": EMAIL, "a": f"{BEARER} {EMAIL}"}
        first = redact_record(record).redactions
        second = redact_record(record).redactions
        self.assertEqual(first, second)
        self.assertEqual([r.path for r in first], ["$.b", "$.a", "$.a"])

    def test_depth_limit_is_inclusive(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["x"] = {}
            node = node["x"]
        redact_record(record)  # exactly at the limit is accepted

    def test_too_deep_record_is_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["x"] = {}
            node = node["x"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_non_finite_float_is_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": bad})

    def test_unsupported_value_type_is_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"raw"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": bad})

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})

    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, [], "text", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_self_referencing_record_is_rejected(self) -> None:
        record: dict = {}
        record["loop"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_json_object_line(self) -> None:
        line = json.dumps({"level": "info", "password": "p", "msg": f"mail {EMAIL}"})
        result = redact_json_line(line)
        self.assertEqual(result.record, {"level": "info", "password": REDACTED, "msg": f"mail {REDACTED_EMAIL}"})

    def test_to_json_is_compact_sorted_and_deterministic(self) -> None:
        result = redact_json_line('{"b": 1, "a": {"token": "t"}}')
        self.assertEqual(result.to_json(), '{"a":{"token":"[REDACTED]"},"b":1}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}").record, {})

    def test_empty_line_is_rejected(self) -> None:
        for bad in ("", "   \n"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ("{not json", '{"a": 1} trailing', "plain text"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_constant_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": NaN}')
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": Infinity}')

    def test_deeply_nested_json_is_rejected_cleanly(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"{}", {}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]


class TestRedactionResult(unittest.TestCase):
    def test_result_is_frozen(self) -> None:
        result = redact_record({"a": 1})
        with self.assertRaises(AttributeError):
            result.record = {}  # type: ignore[misc]

    def test_redaction_is_frozen(self) -> None:
        item = Redaction("$.a", "email")
        with self.assertRaises(AttributeError):
            item.rule = "other"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
