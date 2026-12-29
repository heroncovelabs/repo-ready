import dataclasses
import json
import unittest

from repo_ready.d29a_log_redact_038 import (
    DEFAULT_PLACEHOLDER,
    KIND_API_KEY,
    KIND_ASSIGNMENT,
    KIND_BEARER,
    KIND_EMAIL,
    KIND_SENSITIVE_KEY,
    KIND_URL_CREDENTIAL,
    MAX_DEPTH_LIMIT,
    LogRedactError,
    Redaction,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no literal appears here.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
STRIPE_KEY = "sk" + "_live_" + "x9Y8" * 4
SLACK_TOKEN = "xox" + "b-" + "1234-abcd-5678"


def nested(depth: int) -> dict:
    record: dict = {}
    for _ in range(depth - 1):
        record = {"n": record}
    return record


class TestRedactText(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("user logged in"), "user logged in")

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_bearer_token_keeps_scheme(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.DEF-123_x~+/=="), f"Authorization: Bearer {R}")
        self.assertEqual(redact_text("bearer   hunter2"), f"bearer   {R}")

    def test_bearer_without_token_unchanged(self) -> None:
        self.assertEqual(redact_text("Bearer"), "Bearer")

    def test_api_key_formats(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, STRIPE_KEY, SLACK_TOKEN):
            with self.subTest(key=key[:4]):
                self.assertEqual(redact_text(f"key {key} used"), f"key {R} used")

    def test_api_key_boundaries(self) -> None:
        short_aws = "AKIA" + "ABC" * 5  # 15 characters after the prefix
        self.assertEqual(redact_text(short_aws), short_aws)
        self.assertEqual(redact_text("X" + AWS_KEY), "X" + AWS_KEY)
        short_github = "ghp_" + "a" * 35
        self.assertEqual(redact_text(short_github), short_github)

    def test_credential_assignments_keep_name(self) -> None:
        self.assertEqual(redact_text("password=hunter2&user=bob"), f"password={R}&user=bob")
        self.assertEqual(redact_text("API-KEY: hunter2, ok"), f"API-KEY: {R}, ok")
        self.assertEqual(redact_text("pwd=x;token = y"), f"pwd={R};token = {R}")

    def test_url_credentials(self) -> None:
        self.assertEqual(
            redact_text("postgres://admin:hunter2@db.example.com/app"),
            f"postgres://{R}@db.example.com/app",
        )

    def test_url_without_credentials_unchanged(self) -> None:
        url = "https://example.com/path?q=1"
        self.assertEqual(redact_text(url), url)

    def test_email(self) -> None:
        self.assertEqual(redact_text("from alice.b+tag@mail.example.org!"), f"from {R}!")

    def test_not_an_email(self) -> None:
        for text in ("user@localhost", "@example.com", "a@b.c"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_custom_placeholder_is_literal(self) -> None:
        policy = RedactionPolicy(placeholder=r"\1 0")
        self.assertEqual(redact_text("Bearer hunter2", policy), r"Bearer \1 0")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(b"Bearer x")  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, ()))
        self.assertFalse(result.redacted)
        self.assertEqual(result.total, 0)

    def test_clean_record_is_copied(self) -> None:
        record = {"msg": "ok", "n": 1, "f": 1.5, "b": True, "z": None, "l": [1, "a"]}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertIsNot(result.record, record)
        self.assertEqual(result.redactions, ())

    def test_sensitive_keys_replace_any_value(self) -> None:
        record = {
            "Password": "hunter2",
            "api-key": 12345,
            "session": {"Set-Cookie": ["a", "b"], "id": 7},
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"Password": R, "api-key": R, "session": {"Set-Cookie": R, "id": 7}},
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("$.Password", KIND_SENSITIVE_KEY, 1),
                Redaction("$.api-key", KIND_SENSITIVE_KEY, 1),
                Redaction("$.session.Set-Cookie", KIND_SENSITIVE_KEY, 1),
            ),
        )

    def test_string_patterns_in_nested_values(self) -> None:
        record = {
            "msg": "sent to bob@example.com and eve@example.com",
            "headers": [{"value": "Bearer hunter2"}],
            "dsn": "redis://u:p@cache.local:6379",
            "note": f"key={AWS_KEY}",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "dsn": f"redis://{R}@cache.local:6379",
                "headers": [{"value": f"Bearer {R}"}],
                "msg": f"sent to {R} and {R}",
                "note": f"key={R}",
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("$.dsn", KIND_URL_CREDENTIAL, 1),
                Redaction("$.headers[0].value", KIND_BEARER, 1),
                Redaction("$.msg", KIND_EMAIL, 2),
                Redaction("$.note", KIND_API_KEY, 1),
            ),
        )
        self.assertEqual(result.total, 5)

    def test_multiple_kinds_in_one_string_sorted_by_kind(self) -> None:
        result = redact_record({"m": f"secret=hunter2 Bearer abc {STRIPE_KEY} x@example.io"})
        self.assertEqual(
            [r.kind for r in result.redactions],
            sorted([KIND_ASSIGNMENT, KIND_BEARER, KIND_API_KEY, KIND_EMAIL]),
        )

    def test_output_keys_sorted_and_deterministic(self) -> None:
        record = {"z": "a@example.com", "a": "Bearer t", "m": {"y": 1, "b": 2}}
        first = redact_record(record)
        self.assertEqual(list(first.record), ["a", "m", "z"])
        self.assertEqual(list(first.record["m"]), ["b", "y"])  # type: ignore[arg-type]
        self.assertEqual(first, redact_record(dict(reversed(record.items()))))

    def test_custom_sensitive_keys_are_normalized(self) -> None:
        policy = RedactionPolicy(sensitive_keys=("X-Trace-ID", "ssn"))
        self.assertEqual(policy.sensitive_keys, ("ssn", "x_trace_id"))
        result = redact_record({"x_trace_id": "abc", "password": "hunter2"}, policy)
        self.assertEqual(result.record, {"password": "hunter2", "x_trace_id": R})

    def test_empty_sensitive_keys_still_scans_strings(self) -> None:
        result = redact_record({"password": "Bearer hunter2"}, RedactionPolicy(sensitive_keys=()))
        self.assertEqual(result.record, {"password": f"Bearer {R}"})

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        self.assertEqual(redact_record(nested(3), policy).record, nested(3))
        with self.assertRaisesRegex(LogRedactError, "nesting deeper than 3"):
            redact_record(nested(4), policy)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[[]]]}, policy)

    def test_scalars_do_not_count_toward_depth(self) -> None:
        policy = RedactionPolicy(max_depth=1)
        self.assertEqual(redact_record({"a": "x"}, policy).record, {"a": "x"})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, policy)

    def test_sensitive_key_hides_deep_value_without_depth_error(self) -> None:
        policy = RedactionPolicy(max_depth=1)
        self.assertEqual(redact_record({"secret": {"a": {}}}, policy).record, {"secret": R})

    def test_malformed_records(self) -> None:
        cases = [
            [],
            "text",
            None,
            {1: "x"},
            {"a": {2: "x"}},
            {"a": b"bytes"},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": object()},
        ]
        for record in cases:
            with self.subTest(record=type(record).__name__):
                with self.assertRaises(LogRedactError):
                    redact_record(record)  # type: ignore[arg-type]

    def test_error_does_not_leak_value(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"a": b"hunter2"})
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("$.a", str(ctx.exception))

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).redactions = ()  # type: ignore[misc]


class TestRedactionPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RedactionPolicy()
        self.assertEqual(policy.placeholder, R)
        self.assertIn("authorization", policy.sensitive_keys)
        self.assertEqual(list(policy.sensitive_keys), sorted(policy.sensitive_keys))

    def test_placeholder_validation(self) -> None:
        RedactionPolicy(placeholder="*")
        RedactionPolicy(placeholder="x" * 64)
        for bad in ("", "x" * 65, "a\n", "\t", "é", None, 1):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(placeholder=bad)  # type: ignore[arg-type]

    def test_sensitive_keys_validation(self) -> None:
        for bad in (["token"], ("",), ("a b",), ("tok\n",), (1,), ("token", "TOKEN"), ("x" * 65,)):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(sensitive_keys=bad)  # type: ignore[arg-type]

    def test_max_depth_validation(self) -> None:
        RedactionPolicy(max_depth=1)
        RedactionPolicy(max_depth=MAX_DEPTH_LIMIT)
        for bad in (0, -1, MAX_DEPTH_LIMIT + 1, True, 2.0, "3", None):
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(max_depth=bad)  # type: ignore[arg-type]


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip_sorted_compact(self) -> None:
        line = json.dumps({"user": "a@example.com", "level": "info", "token": "hunter2"})
        self.assertEqual(
            redact_json_line(line),
            f'{{"level":"info","token":"{R}","user":"{R}"}}',
        )

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "héllo"}'), '{"msg":"héllo"}')

    def test_surrounding_spaces_allowed(self) -> None:
        self.assertEqual(redact_json_line('  {}  '), "{}")

    def test_invalid_lines(self) -> None:
        cases = [
            "",
            "   ",
            "{}\n",
            '{"a":\n1}',
            "{}\r",
            "{",
            "[]",
            '"text"',
            "1",
            "null",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": 1, "a": 2}',
            "{} {}",
            '{"a": ' + "1" * 5000 + "}",
            "[" * 100000 + "]" * 100000,
        ]
        for line in cases:
            with self.subTest(line=line[:20]):
                with self.assertRaises(LogRedactError):
                    redact_json_line(line)

    def test_depth_limit_applies(self) -> None:
        line = json.dumps(nested(5))
        with self.assertRaises(LogRedactError):
            redact_json_line(line, RedactionPolicy(max_depth=4))
        self.assertEqual(redact_json_line(line, RedactionPolicy(max_depth=5)), line.replace(" ", ""))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
