import dataclasses
import json
import unittest

from repo_ready.d30a_log_redact_218 import (
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled from parts so no realistic literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
BEARER = "eyJhbGciOi" + "." + "payload" + "." + "sig"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        text, rules = redact_text(f"Authorization: Bearer {BEARER}")
        self.assertEqual(text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(rules, ("bearer-token",))

    def test_lowercase_bearer(self) -> None:
        self.assertEqual(redact_text("bearer hunter2")[0], f"bearer {REDACTED}")

    def test_aws_and_github_tokens(self) -> None:
        text, rules = redact_text(f"keys {AWS_KEY} and {GITHUB_TOKEN}")
        self.assertEqual(text, f"keys {REDACTED} and {REDACTED}")
        self.assertEqual(rules, ("aws-access-key-id", "github-token"))

    def test_email(self) -> None:
        text, rules = redact_text("login by alice.smith+ops@mail.example.org ok")
        self.assertEqual(text, f"login by {REDACTED} ok")
        self.assertEqual(rules, ("email",))

    def test_url_credentials_keep_user_and_host(self) -> None:
        text, rules = redact_text("connect postgres://app:hunter2@db.internal:5432/main")
        self.assertEqual(text, f"connect postgres://app:{REDACTED}@db.internal:5432/main")
        self.assertEqual(rules, ("url-credentials",))

    def test_credential_assignments(self) -> None:
        text, rules = redact_text("retry password=hunter2&api_key: s3cr3t, Token=abc")
        self.assertEqual(text, f"retry password={REDACTED}&api_key: {REDACTED}, Token={REDACTED}")
        self.assertEqual(rules, ("credential-assignment",))

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("user logged in after 3 attempts"), ("user logged in after 3 attempts", ()))

    def test_empty_text(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))

    def test_near_misses_unchanged(self) -> None:
        for text in ("AKIA" + "ABCD" * 3, "ghp_short", "alice@localhost", "bearer", "user@"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, ()))

    def test_idempotent(self) -> None:
        once, _ = redact_text(f"Bearer {BEARER} password=hunter2 bob@example.com")
        self.assertEqual(redact_text(once), (once, ()))

    def test_custom_placeholder(self) -> None:
        policy = RedactionPolicy(placeholder="***")
        self.assertEqual(redact_text("password=hunter2", policy)[0], "password=***")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(b"Bearer x")  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_secret_keys_and_nested_values(self) -> None:
        record = {
            "msg": f"call with Bearer {BEARER}",
            "user": {"email": "bob@example.com", "id": 7},
            "password": "hunter2",
            "headers": {"Authorization": "Basic Zm9v", "X-Api-Key": 12345},
            "tags": ["ok", "owner=carol@example.com"],
            "level": "info",
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "headers": {"Authorization": REDACTED, "X-Api-Key": REDACTED},
                "level": "info",
                "msg": f"call with Bearer {REDACTED}",
                "password": REDACTED,
                "tags": ["ok", f"owner={REDACTED}"],
                "user": {"email": REDACTED, "id": 7},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("$.headers.Authorization", "secret-key"),
                Redaction('$.headers["X-Api-Key"]', "secret-key"),
                Redaction("$.msg", "bearer-token"),
                Redaction("$.password", "secret-key"),
                Redaction("$.tags[1]", "email"),
                Redaction("$.user.email", "email"),
            ),
        )
        self.assertTrue(result.redacted)

    def test_secret_key_replaces_container_values(self) -> None:
        result = redact_record({"credentials": {"user": "a", "pass": "b"}, "session_token": None})
        self.assertEqual(result.record, {"credentials": REDACTED, "session_token": REDACTED})

    def test_output_keys_sorted_and_input_untouched(self) -> None:
        record = {"b": 1, "a": {"z": "password=hunter2", "y": 2}}
        result = redact_record(record)
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["y", "z"])  # type: ignore[arg-type]
        self.assertEqual(record, {"b": 1, "a": {"z": "password=hunter2", "y": 2}})

    def test_deterministic_regardless_of_insertion_order(self) -> None:
        first = redact_record({"token": "x", "msg": "a@example.com", "n": 1})
        second = redact_record({"n": 1, "msg": "a@example.com", "token": "x"})
        self.assertEqual(first, second)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, ()))
        self.assertFalse(result.redacted)

    def test_scalars_preserved(self) -> None:
        record = {"ok": True, "n": -3, "f": 1.5, "none": None, "big": 10**30, "empty": "", "list": []}
        self.assertEqual(redact_record(record).record, record)

    def test_already_redacted_record_reports_nothing(self) -> None:
        once = redact_record({"password": "hunter2", "msg": "Bearer abc"}).record
        again = redact_record(once)
        self.assertEqual(again.record, once)
        self.assertEqual(again.redactions, ())

    def test_extra_keys(self) -> None:
        policy = RedactionPolicy(extra_keys=("ssn", "card-number"))
        result = redact_record({"SSN": "123", "cardNumber": "4111", "name": "x"}, policy)
        self.assertEqual(result.record, {"SSN": REDACTED, "cardNumber": REDACTED, "name": "x"})

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": [1]}}, policy).record, {"a": {"b": [1]}})
        with self.assertRaisesRegex(LogRedactError, r"^\$\.a\.b\[0\] exceeds max_depth 3$"):
            redact_record({"a": {"b": [{}]}}, policy)

    def test_depth_one_allows_only_flat_records(self) -> None:
        policy = RedactionPolicy(max_depth=1)
        self.assertEqual(redact_record({"a": 1}, policy).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": []}, policy)

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.redactions = ()  # type: ignore[misc]

    def test_malformed_records(self) -> None:
        cases = [
            [],
            "text",
            None,
            {1: "x"},
            {"": "x"},
            {"a": {"": 1}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"a": object()},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(LogRedactError):
                    redact_record(record)  # type: ignore[arg-type]

    def test_error_does_not_echo_secret_value(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_record({"password": "hunter2", "bad": float("nan")})
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertEqual(str(ctx.exception), "$.bad must be a finite number")

    def test_rejects_wrong_policy_type(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"max_depth": 3})  # type: ignore[arg-type]


class TestRedactionPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RedactionPolicy()
        self.assertEqual((policy.extra_keys, policy.placeholder, policy.max_depth), ((), REDACTED, 32))

    def test_max_depth_limits(self) -> None:
        self.assertEqual(RedactionPolicy(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionPolicy(max_depth=256).max_depth, 256)
        for bad in (0, -1, 257, True, 2.0, "3", None):
            with self.subTest(max_depth=bad):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(max_depth=bad)  # type: ignore[arg-type]

    def test_invalid_extra_keys(self) -> None:
        for bad in (["ssn"], ("",), ("ssn\n",), (" ssn",), ("-ssn",), ("a" * 65,), (1,), "ssn"):
            with self.subTest(extra_keys=bad):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(extra_keys=bad)  # type: ignore[arg-type]

    def test_extra_key_length_boundary(self) -> None:
        self.assertEqual(RedactionPolicy(extra_keys=("a" * 64,)).extra_keys, ("a" * 64,))

    def test_invalid_placeholder(self) -> None:
        for bad in ("", "x" * 65, "[REDACTED]\n", "a b", "x@y", None):
            with self.subTest(placeholder=bad):
                with self.assertRaises(LogRedactError):
                    RedactionPolicy(placeholder=bad)  # type: ignore[arg-type]

    def test_is_secret_key(self) -> None:
        policy = RedactionPolicy()
        for key in ("password", "DB_PASSWD", "apiKey", "x-access-key", "refresh_token", "Cookie", "clientSecret"):
            with self.subTest(key=key):
                self.assertTrue(policy.is_secret_key(key))
        for key in ("user", "message", "author", "level"):
            with self.subTest(key=key):
                self.assertFalse(policy.is_secret_key(key))


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip_sorted_compact(self) -> None:
        line = json.dumps({"msg": "mail bob@example.com", "api_key": "hunter2", "n": 1})
        self.assertEqual(
            redact_json_line(line),
            '{"api_key":"[REDACTED]","msg":"mail [REDACTED]","n":1}',
        )

    def test_byte_identical_for_reordered_input(self) -> None:
        a = redact_json_line('{"b": 1, "a": "token=x"}')
        b = redact_json_line('{"a":"token=x","b":1}')
        self.assertEqual(a, b)

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line("  {}  "), "{}")

    def test_malformed_lines(self) -> None:
        cases = [
            "",
            "   ",
            "{}\n",
            '{"a":1}\r\n',
            '{"a":\n1}',
            "{",
            "[]",
            '"text"',
            "null",
            "1",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"a": 1, "a": 2}',
            '{"": 1}',
            '{"a": 1} {"b": 2}',
            "[" * 100000 + "]" * 100000,
        ]
        for line in cases:
            with self.subTest(line=line[:20]):
                with self.assertRaises(LogRedactError):
                    redact_json_line(line)

    def test_depth_limit_applies(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": 1}}', RedactionPolicy(max_depth=1))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line(b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
