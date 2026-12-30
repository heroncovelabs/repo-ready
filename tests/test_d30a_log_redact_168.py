import json
import unittest

from repo_ready.d30a_log_redact_168 import (
    DEFAULT_PLACEHOLDER,
    MAX_DEPTH_LIMIT,
    SENSITIVE_KEY_RULE,
    TEXT_RULE_NAMES,
    LogRedactError,
    Redaction,
    RedactionConfig,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

R = DEFAULT_PLACEHOLDER
# Credential-shaped values are assembled from parts so no literal secret lives in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
STRIPE_KEY = "sk_" + "test_" + "x9Y8" * 4
JWT = "eyJ" + "hbGciOi" + "." + "eyJzdWIi" + "." + "c2lnbmF0dXJl"


def nested(depth: int) -> dict:
    record: dict = {"leaf": "x"}
    for _ in range(depth - 1):
        record = {"n": record}
    return record


class TestRedactText(unittest.TestCase):
    def test_bearer_token_keeps_scheme(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-123=="), f"Authorization: Bearer {R}")
        self.assertEqual(redact_text("basic dXNlcjpwdw=="), f"basic {R}")

    def test_key_value_credentials(self) -> None:
        self.assertEqual(redact_text("password=hunter2 user=bob"), f"password={R} user=bob")
        self.assertEqual(redact_text("x-api-key: hunter2&next=1"), f"x-api-key: {R}&next=1")
        self.assertEqual(redact_text("access_token=Bearer hunter2"), f"access_token=Bearer {R}")
        self.assertEqual(redact_text("CLIENT_SECRET = hunter2"), f"CLIENT_SECRET = {R}")

    def test_api_keys(self) -> None:
        for secret in (AWS_KEY, GITHUB_TOKEN, STRIPE_KEY, JWT):
            with self.subTest(secret=secret):
                self.assertEqual(redact_text(f"using {secret} now"), f"using {R} now")

    def test_email_and_url_credentials(self) -> None:
        self.assertEqual(redact_text("from a.b+c@mail.example.org!"), f"from {R}!")
        self.assertEqual(redact_text("https://bob:hunter2@db.example.com/x"), f"https://{R}@db.example.com/x")

    def test_multiple_matches_and_plain_text(self) -> None:
        self.assertEqual(redact_text("a@b.io and c@d.io"), f"{R} and {R}")
        for text in ("", "token expired", "user=bob", "AKIA123", "not an @ email", "bearer"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_custom_placeholder(self) -> None:
        self.assertEqual(redact_text("pwd=hunter2", RedactionConfig(placeholder="***")), "pwd=***")

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"pwd=x", ["a"]):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)


class TestRedactRecord(unittest.TestCase):
    def test_happy_path_with_report(self) -> None:
        record = {
            "msg": "login ok for bob@example.com",
            "password": "hunter2",
            "headers": {"Authorization": "Bearer hunter2", "Accept": "*/*"},
            "tags": ["ok", f"key {AWS_KEY}"],
            "status": 200,
            "ok": True,
            "ratio": 0.5,
            "extra": None,
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "extra": None,
                "headers": {"Accept": "*/*", "Authorization": R},
                "msg": f"login ok for {R}",
                "ok": True,
                "password": R,
                "ratio": 0.5,
                "status": 200,
                "tags": ["ok", f"key {R}"],
            },
        )
        self.assertEqual(
            result.redactions,
            (
                Redaction(("headers", "Authorization"), SENSITIVE_KEY_RULE),
                Redaction(("msg",), "email"),
                Redaction(("password",), SENSITIVE_KEY_RULE),
                Redaction(("tags", 1), "aws_access_key"),
            ),
        )
        self.assertTrue(result.redacted)

    def test_does_not_mutate_input_and_is_deterministic(self) -> None:
        record = {"b": "pwd=hunter2", "a": {"token": [1, 2]}}
        snapshot = json.loads(json.dumps(record))
        first, second = redact_record(record), redact_record(dict(reversed(list(record.items()))))
        self.assertEqual(record, snapshot)
        self.assertEqual(first, second)
        self.assertEqual(list(first.record), ["a", "b"])

    def test_sensitive_keys_are_normalised(self) -> None:
        result = redact_record({"API-Key": {"nested": 1}, "Set-Cookie": "s=1", "user": "bob"})
        self.assertEqual(result.record, {"API-Key": R, "Set-Cookie": R, "user": "bob"})

    def test_counts_and_rule_order_within_string(self) -> None:
        result = redact_record({"m": "a@b.io pwd=x c@d.io"})
        self.assertEqual(
            result.redactions,
            (Redaction(("m",), "email", 2), Redaction(("m",), "key_value_credential", 1)),
        )

    def test_empty_record_and_containers(self) -> None:
        self.assertEqual(redact_record({}).record, {})
        self.assertFalse(redact_record({}).redacted)
        self.assertEqual(redact_record({"a": [], "b": {}, "c": ""}).record, {"a": [], "b": {}, "c": ""})

    def test_custom_config(self) -> None:
        config = RedactionConfig(placeholder="<x>", sensitive_keys=["Session-ID"])
        result = redact_record({"session_id": "abc", "password": "pwd"}, config)
        self.assertEqual(result.record, {"password": "pwd", "session_id": "<x>"})
        none = RedactionConfig(sensitive_keys=())
        self.assertEqual(redact_record({"password": "plain"}, none).record, {"password": "plain"})

    def test_max_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record(nested(3), config).record, nested(3))
        with self.assertRaises(LogRedactError):
            redact_record(nested(4), config)
        self.assertEqual(redact_record({"a": [["x"]]}, config).record, {"a": [["x"]]})
        with self.assertRaises(LogRedactError):
            redact_record({"a": [[["x"]]]}, config)

    def test_deepest_allowed_nesting(self) -> None:
        config = RedactionConfig(max_depth=MAX_DEPTH_LIMIT)
        self.assertEqual(redact_record(nested(MAX_DEPTH_LIMIT), config).record, nested(MAX_DEPTH_LIMIT))
        with self.assertRaises(LogRedactError):
            redact_record(nested(MAX_DEPTH_LIMIT + 1), config)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "text",
            {1: "x"},
            {"a": {None: 1}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"password": float("-inf")},
            {"token": object()},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config_argument(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, {"placeholder": "x"})


class TestRedactionConfig(unittest.TestCase):
    def test_boundaries_accepted(self) -> None:
        self.assertEqual(RedactionConfig(max_depth=1).max_depth, 1)
        self.assertEqual(RedactionConfig(max_depth=MAX_DEPTH_LIMIT).max_depth, MAX_DEPTH_LIMIT)
        self.assertEqual(RedactionConfig(placeholder="x" * 64).placeholder, "x" * 64)
        self.assertEqual(RedactionConfig(sensitive_keys={"A-b"}).sensitive_keys, frozenset({"a_b"}))

    def test_rejects_invalid_values(self) -> None:
        bad = [
            {"placeholder": ""},
            {"placeholder": "x" * 65},
            {"placeholder": "a\nb"},
            {"placeholder": "x\n"},
            {"placeholder": "\t"},
            {"placeholder": "a\N{LINE SEPARATOR}b"},
            {"placeholder": "a\x85b"},
            {"placeholder": None},
            {"max_depth": 0},
            {"max_depth": -1},
            {"max_depth": MAX_DEPTH_LIMIT + 1},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"sensitive_keys": "password"},
            {"sensitive_keys": None},
            {"sensitive_keys": [""]},
            {"sensitive_keys": ["a b"]},
            {"sensitive_keys": ["key\n"]},
            {"sensitive_keys": ["_lead"]},
            {"sensitive_keys": [1]},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)


class TestJsonLines(unittest.TestCase):
    def test_line_is_canonical(self) -> None:
        line = json.dumps({"z": 1, "msg": "pwd=hunter2", "user": "é"})
        self.assertEqual(redact_json_line(line), '{"msg":"pwd=' + R + '","user":"é","z":1}')

    def test_lines_preserve_order(self) -> None:
        lines = ['{"b":"a@b.io"}', '{"a":1}', '{"token":"x"}']
        self.assertEqual(redact_json_lines(lines), [f'{{"b":"{R}"}}', '{"a":1}', f'{{"token":"{R}"}}'])
        self.assertEqual(redact_json_lines([]), [])
        self.assertEqual(redact_json_lines(iter(lines)), redact_json_lines(lines))

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            "{not json",
            "[1, 2]",
            '"text"',
            "null",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": 1, "a": 2}',
            '{"a": {"b": 1, "b": 2}}',
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            '{"a": 1} trailing',
            None,
            b'{"a": 1}',
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_lines_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(LogRedactError, r"^line 2: "):
            redact_json_lines(['{"a":1}', "oops"])

    def test_rejects_non_iterable_lines(self) -> None:
        for lines in ('{"a":1}', b"{}", None, 5):
            with self.subTest(lines=lines), self.assertRaises(LogRedactError):
                redact_json_lines(lines)


class TestRuleNames(unittest.TestCase):
    def test_rule_names_are_unique(self) -> None:
        self.assertEqual(len(TEXT_RULE_NAMES), len(set(TEXT_RULE_NAMES)))
        self.assertNotIn(SENSITIVE_KEY_RULE, TEXT_RULE_NAMES)


if __name__ == "__main__":
    unittest.main()
