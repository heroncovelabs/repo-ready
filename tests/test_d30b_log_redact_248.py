import json
import unittest

from repo_ready.d30b_log_redact_248 import (
    DEFAULT_PLACEHOLDER,
    MAX_DEPTH,
    RULE_NAMES,
    LogRedactError,
    Redaction,
    parse_line,
    redact_line,
    redact_lines,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no literal secret exists.
AWS_KEY = "AKIA" + "ABCD" * 4
GH_TOKEN = "ghp_" + "a1B2" * 9
SK_KEY = "sk-" + "x9Y8" * 6
BEARER = "abc" + "DEF" * 5 + ".sig"


def nested(depth: int) -> dict:
    record: dict = {"leaf": 1}
    for _ in range(depth - 1):
        record = {"n": record}
    return record


class RedactTextTests(unittest.TestCase):
    def test_bearer_token(self):
        self.assertEqual(redact_text(f"Authorization: Bearer {BEARER}"), f"Authorization: Bearer {R}")

    def test_bearer_is_case_insensitive(self):
        self.assertEqual(redact_text(f"bEaReR {BEARER} ok"), f"bEaReR {R} ok")

    def test_api_keys(self):
        text = f"aws={AWS_KEY} gh {GH_TOKEN} openai {SK_KEY}"
        self.assertEqual(redact_text(text), f"aws={R} gh {R} openai {R}")

    def test_email(self):
        self.assertEqual(redact_text("mail alice.b+x@mail.example.org now"), f"mail {R} now")

    def test_credential_assignment_keeps_key(self):
        self.assertEqual(
            redact_text("login password=hunter2, pwd: hunter3; api_key=abc&x=1"),
            f"login password={R}, pwd: {R}; api_key={R}&x=1",
        )

    def test_url_credentials(self):
        self.assertEqual(
            redact_text("https://bob:hunter2@db.example.com/x"),
            f"https://{R}@db.example.com/x",
        )

    def test_plain_text_unchanged(self):
        for text in ("", "nothing to see", "AKIA too short", "bearer", "a@b"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_idempotent(self):
        once = redact_text(f"token={BEARER} Bearer {BEARER} x@example.com")
        self.assertEqual(redact_text(once), once)

    def test_custom_placeholder(self):
        self.assertEqual(redact_text("password=hunter2", placeholder="***"), "password=***")

    def test_rejects_non_string(self):
        with self.assertRaises(LogRedactError):
            redact_text(b"bytes")  # type: ignore[arg-type]


class RedactRecordTests(unittest.TestCase):
    def test_empty_record(self):
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.redactions, ())
        self.assertFalse(result.redacted)

    def test_nested_strings_and_findings(self):
        record = {
            "msg": f"user x@example.com sent Bearer {BEARER}",
            "ctx": {"keys": ["fine", AWS_KEY]},
            "n": 3,
            "ok": True,
            "none": None,
            "f": 1.5,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "ctx": {"keys": ["fine", R]},
                "f": 1.5,
                "msg": f"user {R} sent Bearer {R}",
                "n": 3,
                "none": None,
                "ok": True,
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction("/ctx/keys/1", "aws_access_key", 1),
                Redaction("/msg", "bearer_token", 1),
                Redaction("/msg", "email", 1),
            ),
        )
        self.assertTrue(result.redacted)

    def test_sensitive_keys_replace_whole_value(self):
        record = {"Password": "hunter2", "api-key": 12, "Set_Cookie": ["a", "b"], "user": "bob"}
        result = redact_record(record)
        self.assertEqual(
            result.record, {"Password": R, "Set_Cookie": R, "api-key": R, "user": "bob"}
        )
        self.assertEqual(
            [r.path for r in result.redactions], ["/Password", "/Set_Cookie", "/api-key"]
        )
        self.assertTrue(all(r.rule == "sensitive_key" for r in result.redactions))

    def test_sensitive_key_hides_nested_findings(self):
        result = redact_record({"secret": {"mail": "x@example.com"}})
        self.assertEqual(result.redactions, (Redaction("/secret", "sensitive_key", 1),))

    def test_extra_sensitive_keys(self):
        result = redact_record({"ssn": "123", "SSN_value": "4"}, sensitive_keys=["ssn", "ssn-value"])
        self.assertEqual(result.record, {"SSN_value": R, "ssn": R})

    def test_json_pointer_escaping(self):
        result = redact_record({"a/b": {"c~d": "x@example.com"}})
        self.assertEqual(result.redactions[0].path, "/a~1b/c~0d")

    def test_counts_multiple_matches(self):
        result = redact_record({"m": "a@example.com b@example.com"})
        self.assertEqual(result.redactions, (Redaction("/m", "email", 2),))

    def test_deterministic_ordering(self):
        a = redact_record({"b": "x@example.com", "a": "y@example.com"})
        b = redact_record({"a": "y@example.com", "b": "x@example.com"})
        self.assertEqual(list(a.record), ["a", "b"])
        self.assertEqual(a, b)

    def test_input_not_mutated(self):
        record = {"password": "hunter2", "list": ["x@example.com"]}
        redact_record(record)
        self.assertEqual(record, {"password": "hunter2", "list": ["x@example.com"]})

    def test_depth_boundary(self):
        redact_record(nested(MAX_DEPTH))
        with self.assertRaises(LogRedactError):
            redact_record(nested(MAX_DEPTH + 1))

    def test_list_counts_towards_depth(self):
        record: dict = {"leaf": 1}
        for _ in range(MAX_DEPTH - 1):
            record = {"n": record}
        with self.assertRaises(LogRedactError):
            redact_record({"n": [record]})

    def test_rule_names_exposed(self):
        self.assertIn("bearer_token", RULE_NAMES)
        self.assertIn("sensitive_key", RULE_NAMES)

    def test_rejects_non_mapping(self):
        for bad in (None, [], "text", 3):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_values(self):
        bad_records = (
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"x"},
            {"password": object()},
        )
        for bad in bad_records:
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record(bad)

    def test_rejects_bad_placeholder(self):
        for bad in ("", "has space", "x" * 65, "a\n", None, 5):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({}, placeholder=bad)  # type: ignore[arg-type]

    def test_placeholder_length_boundary(self):
        redact_record({}, placeholder="x" * 64)

    def test_rejects_bad_sensitive_keys(self):
        for bad in ("password", ["ok", ""], ["has space"], ["a\n"], [3], ["x" * 65], 7):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({}, sensitive_keys=bad)  # type: ignore[arg-type]


class LineTests(unittest.TestCase):
    def test_redact_line_canonical_output(self):
        line = json.dumps({"z": 1, "msg": "password=hunter2", "é": "ü"})
        self.assertEqual(redact_line(line), '{"msg":"password=[REDACTED]","z":1,"é":"ü"}')

    def test_redact_line_idempotent(self):
        once = redact_line('{"auth":"Bearer abcdef","token":"t"}')
        self.assertEqual(redact_line(once), once)

    def test_parse_line_rejects_malformed(self):
        bad_lines = (
            "",
            "   ",
            '{"a":1}\n',
            '{"a":\n1}',
            '{"a":1}\r',
            "{not json}",
            "[1, 2]",
            '"text"',
            "null",
            '{"a":1,"a":2}',
            '{"a":NaN}',
            '{"a":-Infinity}',
            '{"a":1} extra',
        )
        for bad in bad_lines:
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                parse_line(bad)

    def test_parse_line_rejects_non_string(self):
        with self.assertRaises(LogRedactError):
            parse_line(b'{"a":1}')  # type: ignore[arg-type]

    def test_redact_lines_preserves_order(self):
        lines = ['{"m":"a@example.com"}', '{"m":"plain"}', "{}"]
        self.assertEqual(redact_lines(lines), [f'{{"m":"{R}"}}', '{"m":"plain"}', "{}"])

    def test_redact_lines_empty(self):
        self.assertEqual(redact_lines([]), [])

    def test_redact_lines_reports_line_number(self):
        with self.assertRaisesRegex(LogRedactError, r"^line 2: "):
            redact_lines(["{}", "oops"])

    def test_redact_lines_rejects_string(self):
        with self.assertRaises(LogRedactError):
            redact_lines('{"a":1}')  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
