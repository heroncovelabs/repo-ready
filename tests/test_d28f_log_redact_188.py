import copy
import json
import unittest

from repo_ready.d28f_log_redact_188 import (
    DEFAULT_PLACEHOLDER,
    DEFAULT_SENSITIVE_KEYS,
    LogRedactError,
    RedactionPolicy,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no realistic literal lives in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
STRIPE_KEY = "sk_" + "live_" + "x9" * 8
JWT_LIKE = "eyJ" + "hbGciOi" + "." + "abc123" + "." + "sig-_xyz"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text(f"Authorization: Bearer {JWT_LIKE}"), (f"Authorization: Bearer {R}", 1))
        self.assertEqual(redact_text("auth=bearer abc+/def=="), (f"auth=bearer {R}", 1))

    def test_api_key_shapes(self) -> None:
        for secret in (AWS_KEY, GITHUB_TOKEN, STRIPE_KEY):
            with self.subTest(secret=secret):
                self.assertEqual(redact_text(f"using {secret} now"), (f"using {R} now", 1))

    def test_credential_assignments_keep_the_key(self) -> None:
        cases = {
            "password=hunter2": f"password={R}",
            "login ok, pwd: hunter2; next": f"login ok, pwd: {R}; next",
            "API-KEY = 'abc123'": f"API-KEY = '{R}'",
            '{"token": "abc"}': f'{{"token": "{R}"}}',
            "secret=a&user=bob": f"secret={R}&user=bob",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (expected, 1))

    def test_assignment_with_bearer_value_is_redacted_once(self) -> None:
        self.assertEqual(redact_text("token: Bearer hunter2"), (f"token: Bearer {R}", 1))

    def test_url_credentials(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://admin:hunter2@db.internal:5432/app"),
            (f"connect postgres://{R}@db.internal:5432/app", 1),
        )

    def test_email_addresses(self) -> None:
        self.assertEqual(
            redact_text("mail first.last+tag@example.co.uk and ops@corp.io"),
            (f"mail {R} and {R}", 2),
        )

    def test_benign_text_is_untouched(self) -> None:
        for text in ("", "request handled in 12ms", "user @octocat", "tokens remaining: 5 of 10", "a@b"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), (text, 0))

    def test_is_idempotent(self) -> None:
        text = f"Bearer {JWT_LIKE} password=hunter2 {AWS_KEY} bob@example.com https://u:p@host"
        once, count = redact_text(text)
        self.assertEqual(count, 5)
        self.assertEqual(redact_text(once), (once, 0))

    def test_custom_placeholder(self) -> None:
        policy = RedactionPolicy(placeholder="***")
        self.assertEqual(redact_text("Bearer abc", policy), ("Bearer ***", 1))

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"Bearer x", ["x"]):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": "login for bob@example.com",
            "level": "info",
            "headers": {"Authorization": f"Bearer {JWT_LIKE}", "Accept": "application/json"},
            "user": {"id": 7, "password": "hunter2", "Api-Key": {"nested": "object"}},
            "events": [{"note": f"rotated {AWS_KEY}"}, "plain", 3.5, None, True],
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "events": [{"note": f"rotated {R}"}, "plain", 3.5, None, True],
                "headers": {"Accept": "application/json", "Authorization": R},
                "level": "info",
                "msg": f"login for {R}",
                "user": {"Api-Key": R, "id": 7, "password": R},
            },
        )
        self.assertEqual(result.redaction_count, 5)
        self.assertEqual(
            result.redacted_paths,
            ("$.events[0].note", "$.headers.Authorization", "$.msg", "$.user.Api-Key", "$.user.password"),
        )
        self.assertTrue(result.changed)

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "hunter2", "items": [{"email": "a@example.com"}]}
        original = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, original)

    def test_output_keys_are_sorted_and_deterministic(self) -> None:
        first = redact_record({"b": 1, "a": {"z": "x", "c": "y"}})
        second = redact_record({"a": {"c": "y", "z": "x"}, "b": 1})
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual(list(first.record["a"]), ["c", "z"])
        self.assertEqual(first, second)

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redaction_count=0, redacted_paths=()))
        self.assertFalse(redact_record({"a": [], "b": {}, "c": ""}).changed)

    def test_sensitive_key_redacts_any_value_type(self) -> None:
        result = redact_record({"token": None, "secret": 0, "cookie": ["a", "b"]})
        self.assertEqual(result.record, {"cookie": R, "secret": R, "token": R})
        self.assertEqual(result.redaction_count, 3)

    def test_custom_sensitive_keys_are_normalized(self) -> None:
        policy = RedactionPolicy(sensitive_keys={" Session-ID "})
        result = redact_record({"session_id": "abc", "password": "kept-literal"}, policy)
        self.assertEqual(result.record, {"password": "kept-literal", "session_id": R})
        self.assertIn("session_id", policy.sensitive_keys)

    def test_max_depth_boundary(self) -> None:
        policy = RedactionPolicy(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": "x"}}, policy).record, {"a": {"b": "x"}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": "x"}}}, policy)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [["x"]]}, policy)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {None: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": b"bytes"},
            {"a": (1, 2)},
            {"a": {1, 2}},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)  # type: ignore[arg-type]

    def test_rejects_bad_policy_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, policy={"placeholder": "x"})  # type: ignore[arg-type]


class TestRedactionPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RedactionPolicy()
        self.assertEqual(policy.placeholder, "[REDACTED]")
        self.assertEqual(policy.sensitive_keys, DEFAULT_SENSITIVE_KEYS)
        self.assertEqual(policy.max_depth, 32)
        self.assertTrue(policy.is_sensitive("Set-Cookie"))
        self.assertFalse(policy.is_sensitive("user"))

    def test_depth_bounds(self) -> None:
        self.assertEqual(RedactionPolicy(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionPolicy(max_depth=1000).max_depth, 1000)
        self.assertEqual(RedactionPolicy(sensitive_keys=()).sensitive_keys, frozenset())

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"placeholder": ""},
            {"placeholder": "   "},
            {"placeholder": "a\nb"},
            {"placeholder": None},
            {"sensitive_keys": "password"},
            {"sensitive_keys": 5},
            {"sensitive_keys": ["ok", ""]},
            {"sensitive_keys": ["ok", 3]},
            {"max_depth": 0},
            {"max_depth": 1001},
            {"max_depth": True},
            {"max_depth": 2.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionPolicy(**kwargs)

    def test_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            RedactionPolicy().placeholder = "x"  # type: ignore[misc]


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip(self) -> None:
        line = json.dumps({"msg": "hi bob@example.com", "password": "hunter2", "n": 1, "ü": "ö"})
        self.assertEqual(redact_json_line(line), f'{{"msg":"hi {R}","n":1,"password":"{R}","ü":"ö"}}')

    def test_is_deterministic(self) -> None:
        self.assertEqual(redact_json_line('{"b":1,"a":2}'), redact_json_line('{ "a": 2, "b": 1 }'))

    def test_rejects_malformed_lines(self) -> None:
        for line in ("", "   ", "{not json", "[1, 2]", '"text"', "null", '{"a": NaN}', '{"a": Infinity}', None, 5):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
