import json
import unittest

from repo_ready.d30a_log_redact_128 import (
    DEFAULT_PLACEHOLDER,
    LogRedactError,
    Redaction,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no literal secret
# appears in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234-abcd-5678"
SK_KEY = "sk" + "-" + "x9Y8" * 6


class RedactTextTests(unittest.TestCase):
    def test_plain_text_is_unchanged(self):
        self.assertEqual(redact_text("user logged in"), ("user logged in", ()))

    def test_empty_text(self):
        self.assertEqual(redact_text(""), ("", ()))

    def test_bearer_token(self):
        text, kinds = redact_text("Authorization: Bearer abc.def-ghi_jkl==")
        self.assertEqual(text, f"Authorization: Bearer {R}")
        self.assertEqual(kinds, ("bearer",))

    def test_bearer_case_is_preserved(self):
        self.assertEqual(redact_text("bearer hunter2")[0], f"bearer {R}")

    def test_api_key_formats(self):
        for key in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, SK_KEY):
            with self.subTest(key=key):
                self.assertEqual(redact_text(f"key {key} used"), (f"key {R} used", ("api_key",)))

    def test_short_lookalikes_are_not_api_keys(self):
        self.assertEqual(redact_text("AKIA123 sk-short")[1], ())

    def test_key_value_credentials(self):
        cases = {
            "password=hunter2 ok": f"password={R} ok",
            "db_password: hunter2, next": f"db_password: {R}, next",
            "?api-key=hunter2&x=1": f"?api-key={R}&x=1",
            "ACCESS_TOKEN = hunter2": f"ACCESS_TOKEN = {R}",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(redact_text(raw), (expected, ("credential",)))

    def test_token_with_bearer_is_redacted_once(self):
        self.assertEqual(redact_text("token: Bearer hunter2"), (f"token: Bearer {R}", ("bearer",)))

    def test_url_credentials(self):
        text, kinds = redact_text("connect postgres://admin:hunter2@db.local:5432/app")
        self.assertEqual(text, f"connect postgres://{R}@db.local:5432/app")
        self.assertEqual(kinds, ("url_credential",))

    def test_email(self):
        text, kinds = redact_text("contact jane.doe+ops@example.co.uk now")
        self.assertEqual(text, f"contact {R} now")
        self.assertEqual(kinds, ("email",))

    def test_email_redaction_can_be_disabled(self):
        config = RedactionConfig(redact_emails=False)
        self.assertEqual(redact_text("a@example.com", config), ("a@example.com", ()))

    def test_multiple_kinds_reported_in_rule_order(self):
        text, kinds = redact_text(f"a@example.com {AWS_KEY} Bearer hunter2 a@example.com")
        self.assertEqual(text, f"{R} {R} Bearer {R} {R}")
        self.assertEqual(kinds, ("bearer", "api_key", "email"))

    def test_custom_placeholder(self):
        config = RedactionConfig(placeholder="***")
        self.assertEqual(redact_text("password=hunter2", config)[0], "password=***")

    def test_placeholder_with_backslash_is_literal(self):
        config = RedactionConfig(placeholder=r"\1\g<0>")
        self.assertEqual(redact_text("Bearer hunter2", config)[0], r"Bearer \1\g<0>")

    def test_idempotent(self):
        once = redact_text(f"Bearer hunter2 password=x {AWS_KEY} a@example.com")[0]
        self.assertEqual(redact_text(once), (once, ()))

    def test_rejects_non_string(self):
        with self.assertRaises(LogRedactError):
            redact_text(b"bytes")  # type: ignore[arg-type]


class RedactRecordTests(unittest.TestCase):
    def test_empty_record(self):
        self.assertEqual(redact_record({}), RedactionResult(record={}, redactions=()))

    def test_sensitive_keys_replaced(self):
        result = redact_record(
            {"user": "bob", "Password": "hunter2", "Api-Key": 12345, "cookie": {"sid": "x"}}
        )
        self.assertEqual(result.record, {"Api-Key": R, "Password": R, "cookie": R, "user": "bob"})
        self.assertEqual(
            result.redactions,
            (
                Redaction("/Api-Key", "key"),
                Redaction("/Password", "key"),
                Redaction("/cookie", "key"),
            ),
        )

    def test_nested_strings_and_lists(self):
        record = {
            "msg": "login by a@example.com",
            "ctx": {"headers": ["Bearer hunter2", "Accept: */*"], "count": 2, "ok": True},
            "ratio": 0.5,
            "none": None,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "ctx": {"count": 2, "headers": [f"Bearer {R}", "Accept: */*"], "ok": True},
                "msg": f"login by {R}",
                "none": None,
                "ratio": 0.5,
            },
        )
        self.assertEqual(
            result.redactions,
            (Redaction("/ctx/headers/0", "bearer"), Redaction("/msg", "email")),
        )

    def test_output_keys_sorted_and_input_untouched(self):
        record = {"b": "a@example.com", "a": 1}
        result = redact_record(record)
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(record, {"b": "a@example.com", "a": 1})

    def test_deterministic_regardless_of_key_order(self):
        first = redact_record({"z": "Bearer x", "a": "password=y", "m": [AWS_KEY]})
        second = redact_record({"m": [AWS_KEY], "a": "password=y", "z": "Bearer x"})
        self.assertEqual(first, second)
        self.assertEqual([r.path for r in first.redactions], ["/a", "/m/0", "/z"])

    def test_pointer_escaping(self):
        result = redact_record({"a/b": {"c~d": "Bearer x"}})
        self.assertEqual(result.redactions, (Redaction("/a~1b/c~0d", "bearer"),))

    def test_custom_sensitive_keys(self):
        config = RedactionConfig(sensitive_keys=["ssn"])
        result = redact_record({"SSN": "123", "password": "plain"}, config)
        self.assertEqual(result.record, {"SSN": R, "password": "plain"})
        self.assertIsInstance(config.sensitive_keys, frozenset)

    def test_empty_sensitive_keys_disable_key_rule(self):
        result = redact_record({"token": "plain"}, RedactionConfig(sensitive_keys=()))
        self.assertEqual(result.record, {"token": "plain"})

    def test_max_depth_boundary(self):
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": [1]}}, config).record, {"a": {"b": [1]}})
        with self.assertRaisesRegex(LogRedactError, "max_depth 3 at /a/b/0"):
            redact_record({"a": {"b": [[1]]}}, config)

    def test_max_depth_applies_under_sensitive_keys(self):
        with self.assertRaises(LogRedactError):
            redact_record({"secret": {"a": {"b": 1}}}, RedactionConfig(max_depth=2))

    def test_rejects_non_mapping_root(self):
        for bad in ([], "x", None, 1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_values(self):
        bad_records = [
            {"a": float("nan")},
            {"a": float("inf")},
            {"a": [float("-inf")]},
            {"a": (1, 2)},
            {"a": b"bytes"},
            {"a": {1: "x"}},
            {1: "x"},
            {"a": object()},
            {"password": float("nan")},
            {"token": {"x": {2}}},
        ]
        for bad in bad_records:
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record(bad)  # type: ignore[arg-type]


class RedactJsonLineTests(unittest.TestCase):
    def test_canonical_output(self):
        line = json.dumps({"msg": "Bearer hunter2", "user": "é", "level": "info"})
        self.assertEqual(
            redact_json_line(line),
            '{"level":"info","msg":"Bearer [REDACTED]","user":"é"}',
        )

    def test_empty_object(self):
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_surrounding_spaces_allowed(self):
        self.assertEqual(redact_json_line('  {"password": "x"}  '), '{"password":"[REDACTED]"}')

    def test_rejects_malformed_lines(self):
        bad_lines = [
            "",
            "   ",
            "{",
            "not json",
            "[]",
            '"text"',
            "null",
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            '{"a": 1} {"b": 2}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 1}}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": [-Infinity]}',
        ]
        for bad in bad_lines:
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_rejects_non_string(self):
        with self.assertRaises(LogRedactError):
            redact_json_line(b"{}")  # type: ignore[arg-type]


class RedactionConfigTests(unittest.TestCase):
    def test_defaults(self):
        config = RedactionConfig()
        self.assertEqual(config.placeholder, R)
        self.assertIn("password", config.sensitive_keys)

    def test_max_depth_limits(self):
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionConfig(max_depth=256).max_depth, 256)
        for bad in (0, -1, 257, True, 1.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(max_depth=bad)  # type: ignore[arg-type]

    def test_invalid_placeholders(self):
        for bad in ("", "x" * 65, "a\nb", "tab\t", "a@example.com", "token=x", None, 1):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(placeholder=bad)  # type: ignore[arg-type]

    def test_placeholder_length_boundary(self):
        self.assertEqual(RedactionConfig(placeholder="x" * 64).placeholder, "x" * 64)

    def test_invalid_sensitive_keys(self):
        bad_values = [
            "password",
            None,
            5,
            [""],
            ["Password"],
            ["api-key"],
            ["_token"],
            ["token_"],
            ["a__b"],
            ["tok en"],
            ["token\n"],
            ["a" * 65],
            [1],
            [["token"]],
            {"token": 1},
        ]
        for bad in bad_values:
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(sensitive_keys=bad)  # type: ignore[arg-type]

    def test_invalid_redact_emails(self):
        for bad in (1, "yes", None):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                RedactionConfig(redact_emails=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
