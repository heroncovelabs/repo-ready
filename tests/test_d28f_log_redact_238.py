import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_238 import (
    DEFAULT_PLACEHOLDER,
    LogRedactError,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
STRIPE_KEY = "sk_" + "live_" + "x9" * 12
SLACK_TOKEN = "xox" + "b-" + "1234-5678-abcd"
JWT_LIKE = "eyJ" + "hbGciOi" + ".payload.sig"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text(f"Authorization: Bearer {JWT_LIKE}"), f"Authorization: Bearer {R}")

    def test_bearer_is_case_insensitive_and_keeps_scheme(self) -> None:
        self.assertEqual(redact_text("bearer abc.def=="), f"bearer {R}")

    def test_api_key_formats(self) -> None:
        for key in (AWS_KEY, GITHUB_TOKEN, STRIPE_KEY, SLACK_TOKEN):
            with self.subTest(key=key[:4]):
                self.assertEqual(redact_text(f"using {key} now"), f"using {R} now")

    def test_key_value_credentials(self) -> None:
        self.assertEqual(
            redact_text("login password=hunter2 user=bob api-key: abc123&x=1"),
            f"login password={R} user=bob api-key: {R}&x=1",
        )

    def test_email(self) -> None:
        self.assertEqual(redact_text("sent to jane.doe+logs@example.co.uk"), f"sent to {R}")

    def test_url_userinfo(self) -> None:
        self.assertEqual(
            redact_text("db=postgres://admin:hunter2@db.internal:5432/app"),
            f"db=postgres://{R}@db.internal:5432/app",
        )

    def test_plain_text_untouched(self) -> None:
        for text in ("", "request finished in 12ms", "Bearer", "user@localhost", "AKIA123"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_idempotent(self) -> None:
        once = redact_text(f"Bearer {JWT_LIKE} token={AWS_KEY} a@b.io")
        self.assertEqual(redact_text(once), once)

    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact_text("a@b.io", placeholder="***"), "***")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(b"bytes")  # type: ignore[arg-type]
        with self.assertRaises(LogRedactError):
            redact_text("x", placeholder="")


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": f"auth with Bearer {JWT_LIKE}",
            "level": "info",
            "user": {"email": "jane@example.com", "id": 7},
            "password": "hunter2",
            "tags": ["ok", f"key {AWS_KEY}"],
            "ms": 1.5,
            "ok": True,
            "parent": None,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "level": "info",
                "ms": 1.5,
                "msg": f"auth with Bearer {R}",
                "ok": True,
                "parent": None,
                "password": R,
                "tags": ["ok", f"key {R}"],
                "user": {"email": R, "id": 7},
            },
        )
        self.assertEqual(
            result.redacted_paths, ("$.msg", "$.password", "$.tags[1]", "$.user.email")
        )
        self.assertTrue(result.changed)

    def test_sensitive_keys_replace_any_type(self) -> None:
        record = {"Authorization": {"scheme": "basic"}, "API-Key": 42, "Token": ["a"]}
        result = redact_record(record)
        self.assertEqual(result.record, {"API-Key": R, "Authorization": R, "Token": R})
        self.assertEqual(result.redacted_paths, ("$.API-Key", "$.Authorization", "$.Token"))

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))
        self.assertFalse(redact_record({}).changed)

    def test_clean_record_unchanged(self) -> None:
        record = {"b": [1, 2.0, False], "a": {"c": ""}}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redacted_paths, ())

    def test_does_not_mutate_input(self) -> None:
        record = {"nested": {"msg": "to a@b.io"}, "items": ["c@d.io"]}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_deterministic_key_order(self) -> None:
        first = redact_record({"z": "a@b.io", "a": "c@d.io", "m": {"y": 1, "b": 2}})
        second = redact_record({"m": {"b": 2, "y": 1}, "a": "c@d.io", "z": "a@b.io"})
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "m", "z"])
        self.assertEqual(list(first.record["m"]), ["b", "y"])  # type: ignore[arg-type]
        self.assertEqual(first.redacted_paths, ("$.a", "$.z"))

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"t": ("a@b.io", 1)}).record, {"t": [R, 1]})

    def test_custom_policy(self) -> None:
        policy = RedactionPolicy(placeholder="<x>", sensitive_keys=frozenset({"Session-ID"}))
        result = redact_record({"session_id": "abc", "password": "pw", "m": "a@b.io"}, policy)
        self.assertEqual(result.record, {"m": "<x>", "password": "pw", "session_id": "<x>"})

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=2)
        self.assertEqual(redact_record({"a": {"b": "x"}}, policy).record, {"a": {"b": "x"}})
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"a": {"b": {"c": 1}}}, policy)
        self.assertEqual(str(ctx.exception), "$.a.b.c exceeds max_depth 2")

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redacted_paths = ("x",)  # type: ignore[misc]


class TestRecordErrors(unittest.TestCase):
    def assert_error(self, record: object, message: str) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record(record)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_not_an_object(self) -> None:
        for record in (None, [], "text", 3):
            with self.subTest(record=record):
                self.assert_error(record, "record must be a JSON object")

    def test_non_string_key(self) -> None:
        self.assert_error({"a": {1: "x"}}, "$.a has a non-string key")

    def test_unsupported_type(self) -> None:
        self.assert_error({"a": [b"hunter2"]}, "$.a[0] has unsupported type bytes")

    def test_non_finite_number(self) -> None:
        self.assert_error({"n": float("nan")}, "$.n is not a finite number")
        self.assert_error({"n": float("inf")}, "$.n is not a finite number")

    def test_invalid_policy_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, policy={"placeholder": "x"})  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_invalid_values(self) -> None:
        cases = [
            {"placeholder": ""},
            {"placeholder": None},
            {"sensitive_keys": {"password"}},
            {"sensitive_keys": frozenset({""})},
            {"sensitive_keys": frozenset({1})},
            {"max_depth": 0},
            {"max_depth": True},
            {"max_depth": 1.5},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(**kwargs)  # type: ignore[arg-type]

    def test_keys_are_normalized(self) -> None:
        policy = RedactionPolicy(sensitive_keys=frozenset({" X-Api-Token "}))
        self.assertEqual(policy.sensitive_keys, frozenset({"x_api_token"}))


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = json.dumps({"msg": "from a@b.io", "level": "warn", "secret": "s"})
        self.assertEqual(
            redact_json_line(line), f'{{"level":"warn","msg":"from {R}","secret":"{R}"}}'
        )

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "héllo"}'), '{"msg":"héllo"}')

    def test_malformed_lines(self) -> None:
        cases = {
            "": "line is empty",
            "   ": "line is empty",
            "{not json": "line is not valid JSON",
            '{"n": NaN}': "line is not valid JSON",
            "[1, 2]": "record must be a JSON object",
        }
        for line, message in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(LogRedactError) as ctx:
                    redact_json_line(line)
                self.assertEqual(str(ctx.exception), message)

    def test_error_does_not_leak_secret(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_line('{"password": hunter2}')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_line(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
