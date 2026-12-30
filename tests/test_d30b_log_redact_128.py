import json
import unittest

from repo_ready.d30b_log_redact_128 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactedRecord,
    RedactionCount,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GITHUB_TOKEN = "ghp" + "_" + "a1B2c3D4e5F6g7H8i9J0k1L2"
SLACK_TOKEN = "xox" + "b-" + "1" * 12
OPENAI_KEY = "sk" + "-" + "a1b2c3d4e5f6g7h8i9j0"
BEARER = "Bearer " + "abc.DEF_123~+/=xyz"


class TestRedactTextBearer(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text(f"Authorization: {BEARER}"), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdefgh12"), f"bearer {REDACTED}")

    def test_short_bearer_value_is_left_alone(self) -> None:
        self.assertEqual(redact_text("Bearer abc"), "Bearer abc")

    def test_bearer_word_without_value_is_left_alone(self) -> None:
        self.assertEqual(redact_text("the bearer of news"), "the bearer of news")


class TestRedactTextCredentials(unittest.TestCase):
    def test_url_userinfo_is_redacted(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://admin:s3cret@db.internal:5432/app"),
            f"connect postgres://{REDACTED}@db.internal:5432/app",
        )

    def test_url_without_password_is_not_userinfo_redacted(self) -> None:
        self.assertEqual(redact_text("https://example.com/path"), "https://example.com/path")

    def test_password_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("DB_PASSWORD=hunter2 ok"), f"DB_PASSWORD={REDACTED} ok")

    def test_quoted_assignment_keeps_quotes(self) -> None:
        self.assertEqual(redact_text("api_key: 'abc 123'"), f"api_key: '{REDACTED}'")
        self.assertEqual(redact_text('"clientSecret": "xyz"'), f'"clientSecret": "{REDACTED}"')

    def test_token_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("access_token=abc123&x=1"), f"access_token={REDACTED}&x=1")

    def test_already_redacted_assignment_is_unchanged(self) -> None:
        text = f"password={REDACTED}"
        self.assertEqual(redact_text(text), text)

    def test_unrelated_key_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("user=alice retries=3"), "user=alice retries=3")


class TestRedactTextTokenShapes(unittest.TestCase):
    def test_aws_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"id {AWS_KEY} end"), f"id {REDACTED} end")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(GITHUB_TOKEN), REDACTED)

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_openai_style_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(OPENAI_KEY), REDACTED)

    def test_short_key_shape_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")


class TestRedactTextEmail(unittest.TestCase):
    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail bob.smith+x@example.co.uk now"), f"mail {REDACTED} now")

    def test_text_without_at_sign_is_unchanged(self) -> None:
        self.assertEqual(redact_text("no mail here"), "no mail here")

    def test_at_sign_without_domain_is_unchanged(self) -> None:
        self.assertEqual(redact_text("user@localhost"), "user@localhost")


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string_returns_empty(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("service started on port 8080"), "service started on port 8080")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"{BEARER} {AWS_KEY} bob@example.com password=x")
        self.assertEqual(redact_text(once), once)

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"bearer abcdefgh12", 3, ["x"], {"a": "b"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_redacted_record_with_sorted_counts(self) -> None:
        result = redact_record({"msg": f"{BEARER} bob@example.com", "n": 1})
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(result.data, {"msg": f"Bearer {REDACTED} {REDACTED}", "n": 1})
        self.assertEqual(
            result.counts,
            (RedactionCount("bearer", 1), RedactionCount("email", 1)),
        )
        self.assertEqual(result.total, 2)

    def test_clean_record_has_no_counts(self) -> None:
        result = redact_record({"level": "info", "ok": True, "n": None})
        self.assertEqual(result.data, {"level": "info", "ok": True, "n": None})
        self.assertEqual(result.counts, ())
        self.assertEqual(result.total, 0)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result.data, {})
        self.assertEqual(result.counts, ())

    def test_secret_named_key_value_is_replaced_whatever_its_type(self) -> None:
        result = redact_record({"password": 1234, "Api-Key": ["a", "b"], "token": {"x": 1}})
        self.assertEqual(result.data, {"password": REDACTED, "Api-Key": REDACTED, "token": REDACTED})
        self.assertEqual(result.counts, (RedactionCount("sensitive_key", 3),))

    def test_secret_named_key_with_none_stays_none(self) -> None:
        self.assertEqual(redact_record({"password": None}).data, {"password": None})

    def test_authorization_key_is_sensitive(self) -> None:
        self.assertEqual(redact_record({"Authorization": "anything"}).data, {"Authorization": REDACTED})

    def test_nested_mappings_and_lists_are_walked(self) -> None:
        record = {"req": {"headers": [{"auth": f"{BEARER}"}, "bob@example.com"]}, "tags": ("x", 2)}
        result = redact_record(record)
        self.assertEqual(
            result.data,
            {"req": {"headers": [{"auth": f"Bearer {REDACTED}"}, REDACTED]}, "tags": ["x", 2]},
        )

    def test_input_record_is_not_mutated(self) -> None:
        record = {"msg": "bob@example.com", "nested": {"password": "x"}}
        redact_record(record)
        self.assertEqual(record, {"msg": "bob@example.com", "nested": {"password": "x"}})

    def test_numeric_and_bool_values_pass_through(self) -> None:
        values = {"i": 2**80, "f": 1.5, "b": False, "z": 0, "s": ""}
        self.assertEqual(redact_record(values).data, values)

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, "x", [("a", 1)], 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_raises_type_error(self) -> None:
        for bad in (object(), b"bytes", bytearray(b"x"), {1, 2}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})  # type: ignore[dict-item]

    def test_non_finite_float_raises_log_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_cycle_raises_log_error(self) -> None:
        cyclic: dict = {"a": 1}
        cyclic["self"] = cyclic
        with self.assertRaises(LogRedactError):
            redact_record(cyclic)

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = {"x": "bob@example.com"}
        result = redact_record({"a": shared, "b": shared})
        self.assertEqual(result.data, {"a": {"x": REDACTED}, "b": {"x": REDACTED}})

    def test_depth_limit_is_enforced(self) -> None:
        deep: dict = {}
        node = deep
        for _ in range(MAX_DEPTH + 2):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(deep)

    def test_depth_at_limit_is_allowed(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 2):
            node["n"] = {}
            node = node["n"]
        redact_record(record)


class TestRedactionCountValidation(unittest.TestCase):
    def test_valid_count(self) -> None:
        self.assertEqual(RedactionCount("email", 2).count, 2)

    def test_empty_rule_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionCount("", 1)

    def test_non_str_rule_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionCount(3, 1)  # type: ignore[arg-type]

    def test_zero_or_negative_count_raises(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionCount("email", bad)

    def test_bool_or_float_count_raises(self) -> None:
        for bad in (True, 1.0, "1"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionCount("email", bad)  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_outputs_canonical_sorted_compact_json(self) -> None:
        line = '{"b": 1, "a": {"token": "t", "msg": "hi bob@example.com"}}'
        self.assertEqual(
            redact_json_line(line),
            '{"a":{"msg":"hi [REDACTED]","token":"[REDACTED]"},"b":1}',
        )

    def test_surrounding_whitespace_is_accepted(self) -> None:
        self.assertEqual(redact_json_line('  {"a": 1}\n'), '{"a":1}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_output_is_deterministic(self) -> None:
        line = json.dumps({"z": 1, "y": [f"{OPENAI_KEY}"], "x": "a@b.io"})
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_empty_line_raises(self) -> None:
        for bad in ("", "   \n"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_invalid_json_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": ')

    def test_json_constants_raise(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_raises(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (None, b'{"a": 1}', 1, ["{}"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
