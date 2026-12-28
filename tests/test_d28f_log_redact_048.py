import json
import unittest

from repo_ready.d28f_log_redact_048 import (
    DEFAULT_MAX_DEPTH,
    REDACTED,
    LogRedactError,
    Redaction,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped literals are assembled from parts so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234-5678-" + "abcdEFGH" * 2
SK_KEY = "sk" + "-" + "abcd1234" * 3
BEARER = "abc" + ".def" * 3
PASSWORD = "hunter2"
EMAIL = "alice" + "@" + "example.com"


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text(f"Authorization: Bearer {BEARER}"), f"Authorization: Bearer {REDACTED}")
        self.assertEqual(redact_text(f"bearer {BEARER} sent"), f"bearer {REDACTED} sent")

    def test_api_key_shapes(self) -> None:
        text = f"aws={AWS_KEY} gh {GITHUB_TOKEN} slack {SLACK_TOKEN} openai {SK_KEY}"
        self.assertEqual(redact_text(text), f"aws={REDACTED} gh {REDACTED} slack {REDACTED} openai {REDACTED}")

    def test_url_credentials_keep_user_and_host(self) -> None:
        url = f"postgres://app:{PASSWORD}@db.internal:5432/main"
        self.assertEqual(redact_text(f"connect {url}"), f"connect postgres://app:{REDACTED}@db.internal:5432/main")

    def test_inline_credential_assignments(self) -> None:
        self.assertEqual(redact_text(f"login password={PASSWORD} ok"), f"login password={REDACTED} ok")
        self.assertEqual(redact_text(f"db_pwd: {PASSWORD}, retry"), f"db_pwd: {REDACTED}, retry")
        self.assertEqual(redact_text(f"?api-key={PASSWORD}&page=2"), f"?api-key={REDACTED}&page=2")

    def test_assignment_does_not_double_redact(self) -> None:
        self.assertEqual(redact_text(f"token: Bearer {BEARER}"), f"token: Bearer {REDACTED}")
        self.assertEqual(redact_text(f"api_key={AWS_KEY}"), f"api_key={REDACTED}")

    def test_email(self) -> None:
        self.assertEqual(redact_text(f"sent to {EMAIL}."), f"sent to {REDACTED}.")

    def test_plain_text_and_empty_unchanged(self) -> None:
        for text in ("", "user logged in", "tokens left: none", "Bearer", "@handle", "a@b"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_rejects_non_string(self) -> None:
        for value in (None, 3, b"bytes"):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "msg": f"login by {EMAIL}",
            "level": "info",
            "headers": {"Authorization": f"Bearer {BEARER}", "Accept": "*/*"},
            "password": PASSWORD,
            "attempts": 2,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "attempts": 2,
                "headers": {"Accept": "*/*", "Authorization": REDACTED},
                "level": "info",
                "msg": f"login by {REDACTED}",
                "password": REDACTED,
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/headers/Authorization", "secret-key", 1),
                Redaction("/msg", "email", 1),
                Redaction("/password", "secret-key", 1),
            ),
        )

    def test_secret_key_name_variants(self) -> None:
        keys = ["api_key", "API-KEY", "clientSecret", "sessionToken", "Cookie", "aws_access_key", "db.passwd"]
        result = redact_record({key: PASSWORD for key in keys})
        self.assertEqual(result.record, {key: REDACTED for key in keys})
        self.assertEqual([item.rule for item in result.redactions], ["secret-key"] * len(keys))

    def test_secret_key_replaces_whole_container(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "pass": PASSWORD}, "tokens": [PASSWORD]})
        self.assertEqual(result.record, {"credentials": REDACTED, "tokens": REDACTED})

    def test_secret_key_keeps_null_bool_and_empty(self) -> None:
        record = {"token": None, "token_expired": True, "password": ""}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.redactions, ())

    def test_nested_lists_use_json_pointer_paths(self) -> None:
        result = redact_record({"events": [{"to": EMAIL}, "ok", f"key {AWS_KEY} and {SK_KEY}"], "a/b~c": EMAIL})
        self.assertEqual(result.record["events"], [{"to": REDACTED}, "ok", f"key {REDACTED} and {REDACTED}"])
        self.assertEqual(
            result.redactions,
            (
                Redaction("/a~1b~0c", "email", 1),
                Redaction("/events/0/to", "email", 1),
                Redaction("/events/2", "api-key", 2),
            ),
        )

    def test_multiple_rules_in_one_string_sorted_by_rule(self) -> None:
        result = redact_record({"msg": f"{EMAIL} used Bearer {BEARER} and {EMAIL}"})
        self.assertEqual(result.record["msg"], f"{REDACTED} used Bearer {REDACTED} and {REDACTED}")
        self.assertEqual(
            result.redactions,
            (Redaction("/msg", "bearer-token", 1), Redaction("/msg", "email", 2)),
        )

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult({}, ()))

    def test_does_not_mutate_input_and_is_deterministic(self) -> None:
        record = {"b": [EMAIL], "a": {"secret": PASSWORD}}
        snapshot = json.dumps(record)
        first = redact_record(record)
        self.assertEqual(json.dumps(record), snapshot)
        self.assertEqual(first, redact_record(dict(reversed(list(record.items())))))
        self.assertEqual(list(first.record), ["a", "b"])

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"tags": ("x", EMAIL)}).record, {"tags": ["x", REDACTED]})

    def test_max_depth_boundary(self) -> None:
        self.assertEqual(redact_record({"a": 1}, max_depth=1).record, {"a": 1})
        with self.assertRaises(LogRedactError):
            redact_record({"a": [1]}, max_depth=1)
        nested: dict[str, object] = {}
        current = nested
        for _ in range(DEFAULT_MAX_DEPTH):
            current["n"] = {}
            current = current["n"]
        redact_record(nested)
        current["n"] = {}
        with self.assertRaises(LogRedactError):
            redact_record(nested)

    def test_depth_is_checked_under_secret_keys(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"secret": {"a": {"b": 1}}}, max_depth=2)

    def test_rejects_invalid_records(self) -> None:
        cases = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": object()},
            {"a": {1, 2}},
            {"password": b"raw"},
        ]
        for record in cases:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_max_depth(self) -> None:
        for max_depth in (0, -1, True, 2.0, "3", None):
            with self.subTest(max_depth=max_depth), self.assertRaises(LogRedactError):
                redact_record({}, max_depth=max_depth)


class TestRedactJsonLine(unittest.TestCase):
    def test_round_trip_sorted_compact(self) -> None:
        line = json.dumps({"z": 1, "msg": f"hi {EMAIL}", "api_key": PASSWORD, "u": "é"})
        self.assertEqual(
            redact_json_line(line),
            '{"api_key":"[REDACTED]","msg":"hi [REDACTED]","u":"é","z":1}',
        )

    def test_empty_object_and_surrounding_whitespace(self) -> None:
        self.assertEqual(redact_json_line("  {}\n"), "{}")

    def test_rejects_malformed_lines(self) -> None:
        cases = [
            "",
            "   \n",
            "{not json",
            "[1, 2]",
            '"text"',
            "null",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 2}}',
        ]
        for line in cases:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_rejects_non_string_line(self) -> None:
        for value in (None, b"{}", {}):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_json_line(value)

    def test_max_depth_is_forwarded(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": {"b": 1}}', max_depth=1)


if __name__ == "__main__":
    unittest.main()
