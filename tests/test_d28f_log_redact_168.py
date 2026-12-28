import json
import unittest
from collections import OrderedDict

from repo_ready.d28f_log_redact_168 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_log_lines,
    redact_record,
    redact_text,
)

# Token-shaped stand-ins are assembled from parts so no full credential literal appears in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2
BEARER = "eyJhbGci" + "." + "payload" + "." + "sig_-"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text(f"Authorization: Bearer {BEARER}"), f"Authorization: Bearer {REDACTED}")
        self.assertEqual(redact_text("bearer abc123=="), f"bearer {REDACTED}")

    def test_known_key_shapes(self) -> None:
        cases = {
            f"aws {AWS_KEY} used": f"aws {REDACTED} used",
            f"gh={GITHUB_TOKEN}": f"gh={REDACTED}",
            f"slack {SLACK_TOKEN}": f"slack {REDACTED}",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), expected)

    def test_credential_assignments(self) -> None:
        self.assertEqual(redact_text("api_key=hunter2&page=1"), f"api_key={REDACTED}&page=1")
        self.assertEqual(redact_text("Password: hunter2, user=bob"), f"Password: {REDACTED}, user=bob")
        self.assertEqual(redact_text('"token": "hunter2"'), f'"token": "{REDACTED}"')

    def test_url_credentials_and_email(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://admin:hunter2@db.internal/app"),
            f"connect postgres://admin:{REDACTED}@db.internal/app",
        )
        self.assertEqual(redact_text("mail jane.doe+x@example.co.uk now"), f"mail {REDACTED} now")

    def test_plain_text_and_empty_unchanged(self) -> None:
        for text in ("", "user logged in", "bearer", "token count 5", "a@b"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_idempotent(self) -> None:
        text = f"Bearer {BEARER} password=hunter2 https://u:p@host x@example.com {AWS_KEY}"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)
        for secret in (BEARER, "hunter2", ":p@", "x@example.com", AWS_KEY):
            self.assertNotIn(secret, once)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"text"):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": f"request from ops@example.com with Bearer {BEARER}",
            "level": "info",
            "headers": {"Authorization": f"Bearer {BEARER}", "Accept": "*/*"},
            "user": {"password": "hunter2", "name": "bob"},
            "count": 3,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertTrue(result.changed)
        self.assertEqual(
            result.record,
            {
                "count": 3,
                "headers": {"Accept": "*/*", "Authorization": REDACTED},
                "level": "info",
                "msg": f"request from {REDACTED} with Bearer {REDACTED}",
                "user": {"name": "bob", "password": REDACTED},
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("$.headers.Authorization", "sensitive-key"),
                Redaction("$.msg", "bearer-token"),
                Redaction("$.msg", "email"),
                Redaction("$.user.password", "sensitive-key"),
            ),
        )

    def test_does_not_mutate_input(self) -> None:
        record = {"secret": "hunter2", "nested": {"items": ["a@example.com"]}}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_sensitive_key_variants_and_containers(self) -> None:
        record = {"X-Api-Key": "hunter2", "clientSecret": {"k": "v"}, "access_tokens": [1, 2], "session_cookie": 7}
        result = redact_record(record)
        self.assertEqual(set(result.record.values()), {REDACTED})
        self.assertEqual([r.rule for r in result.redactions], ["sensitive-key"] * 4)

    def test_null_and_already_redacted_values_are_kept(self) -> None:
        result = redact_record({"password": None, "token": REDACTED, "msg": f"Bearer {REDACTED}"})
        self.assertEqual(result.record, {"msg": f"Bearer {REDACTED}", "password": None, "token": REDACTED})
        self.assertEqual(result.redactions, ())
        self.assertFalse(result.changed)

    def test_lists_paths_and_counts(self) -> None:
        record = {"events": [{"to": "a@example.com, b@example.com"}, "ok"], "odd key": "c@example.com"}
        result = redact_record(record)
        self.assertEqual(result.record["events"], [{"to": f"{REDACTED}, {REDACTED}"}, "ok"])
        self.assertEqual(
            result.redactions,
            (
                Redaction("$.events[0].to", "email", 2),
                Redaction('$["odd key"]', "email"),
            ),
        )

    def test_extra_keys(self) -> None:
        result = redact_record({"SSN": "123-45-6789", "name": "bob"}, extra_keys=["ssn"])
        self.assertEqual(result.record, {"SSN": REDACTED, "name": "bob"})

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(record={}, redactions=()))

    def test_deterministic_ordering(self) -> None:
        forward = OrderedDict([("b", "x@example.com"), ("a", "password=hunter2")])
        backward = OrderedDict(reversed(list(forward.items())))
        first, second = redact_record(forward), redact_record(backward)
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "b"])
        self.assertEqual([r.path for r in first.redactions], ["$.a", "$.b"])

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(redact_record({"a": {"b": 1}}, max_depth=2).record, {"a": {"b": 1}})
        self.assertEqual(redact_record({"a": 1}, max_depth=1).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": 1}}, max_depth=1)
        nested: dict = {}
        cursor = nested
        for _ in range(DEFAULT_MAX_DEPTH):
            cursor["n"] = {}
            cursor = cursor["n"]
        with self.assertRaises(LogRedactError):
            redact_record(nested)

    def test_validates_hidden_values(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": {"x": object()}})

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [],
            "text",
            None,
            {1: "a"},
            {"a": {2: "b"}},
            {"a": float("nan")},
            {"a": float("inf")},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)  # type: ignore[arg-type]

    def test_rejects_bad_options(self) -> None:
        cases = [
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"extra_keys": "ssn"},
            {"extra_keys": [1]},
            {"extra_keys": ["--"]},
            {"extra_keys": None},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                redact_record({}, **kwargs)  # type: ignore[arg-type]


class TestRedactJsonLines(unittest.TestCase):
    def test_redact_json_line(self) -> None:
        line = json.dumps({"msg": "login ok", "user": "é@example.com", "password": "hunter2"})
        self.assertEqual(
            redact_json_line(line),
            f'{{"msg":"login ok","password":"{REDACTED}","user":"{REDACTED}"}}',
        )

    def test_redact_json_line_rejects_malformed(self) -> None:
        for line in ("", "   ", "{not json", "[1, 2]", '"text"', "null", '{"a": NaN}', '{"a": Infinity}', None):
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)  # type: ignore[arg-type]

    def test_redact_log_lines(self) -> None:
        lines = ['{"b": 1, "a": "token=hunter2"}', "", "  ", '{"msg": "plain"}']
        self.assertEqual(redact_log_lines(lines), [f'{{"a":"token={REDACTED}","b":1}}', '{"msg":"plain"}'])
        self.assertEqual(redact_log_lines([]), [])
        self.assertEqual(redact_log_lines(iter(['{"ssn": "1"}']), extra_keys=["SSN"]), [f'{{"ssn":"{REDACTED}"}}'])

    def test_redact_log_lines_reports_line_number(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^line 3: malformed JSON"):
            redact_log_lines(['{"a": 1}', "", "{oops"])
        with self.assertRaisesRegex(LogRedactError, r"^line 1: line must be a string"):
            redact_log_lines([1])  # type: ignore[list-item]

    def test_redact_log_lines_rejects_non_iterables(self) -> None:
        for lines in ('{"a": 1}', None, 5):
            with self.subTest(lines=lines), self.assertRaises(LogRedactError):
                redact_log_lines(lines)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
