import json
import unittest

from repo_ready.d30a_log_redact_228 import (
    DEFAULT_MASK,
    LogRedactError,
    RedactionConfig,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Token-shaped values are assembled from parts so no full credential literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdef"
OPENAI_KEY = "sk" + "-" + "Zy9x" * 6


class TestRedactText(unittest.TestCase):
    def test_bearer_token(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-ghi=="), "Authorization: Bearer [REDACTED]")
        self.assertEqual(redact_text("bearer hunter2"), "bearer [REDACTED]")

    def test_api_key_shapes(self) -> None:
        for token in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, OPENAI_KEY):
            with self.subTest(token=token):
                self.assertEqual(redact_text(f"used {token} now"), "used [REDACTED] now")

    def test_credential_assignments(self) -> None:
        self.assertEqual(redact_text("password=hunter2 user=bob"), "password=[REDACTED] user=bob")
        self.assertEqual(redact_text("api-key: hunter2, ok"), "api-key: [REDACTED], ok")
        self.assertEqual(redact_text("?token=hunter2&page=2"), "?token=[REDACTED]&page=2")

    def test_url_credentials(self) -> None:
        self.assertEqual(
            redact_text("connect postgres://admin:hunter2@db:5432/app"),
            "connect postgres://[REDACTED]@db:5432/app",
        )

    def test_email(self) -> None:
        self.assertEqual(redact_text("from jane.doe+x@example.co.uk ok"), "from [REDACTED] ok")
        config = RedactionConfig(redact_emails=False)
        self.assertEqual(redact_text("from jane@example.com", config), "from jane@example.com")

    def test_clean_and_empty_text_unchanged(self) -> None:
        for text in ("", "user logged in", "bearer", "token count 5", "a@b"):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_is_idempotent(self) -> None:
        once = redact_text("Bearer hunter2 password=hunter2 jane@example.com")
        self.assertEqual(redact_text(once), once)

    def test_custom_mask(self) -> None:
        self.assertEqual(redact_text("Bearer hunter2", RedactionConfig(mask="***")), "Bearer ***")

    def test_rejects_bad_arguments(self) -> None:
        for value in (None, 3, b"Bearer x"):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_text(value)
        with self.assertRaises(LogRedactError):
            redact_text("x", config={"mask": "x"})


class TestRedactRecord(unittest.TestCase):
    def test_happy_path(self) -> None:
        record = {
            "level": "info",
            "msg": "login by jane@example.com",
            "headers": {"Authorization": "Bearer hunter2", "Accept": "json"},
            "Api-Key": {"nested": "anything"},
            "tags": ["ok", f"key {AWS_KEY}"],
            "count": 3,
            "ratio": 0.5,
            "ok": True,
            "none": None,
        }
        result = redact_record(record)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(
            result.record,
            {
                "level": "info",
                "msg": "login by [REDACTED]",
                "headers": {"Authorization": DEFAULT_MASK, "Accept": "json"},
                "Api-Key": DEFAULT_MASK,
                "tags": ["ok", "key [REDACTED]"],
                "count": 3,
                "ratio": 0.5,
                "ok": True,
                "none": None,
            },
        )
        self.assertEqual(result.redacted_paths, ("$.Api-Key", "$.headers.Authorization", "$.msg", "$.tags[1]"))
        self.assertEqual(result.count, 4)

    def test_input_is_not_mutated(self) -> None:
        record = {"password": "hunter2", "items": [{"token": "hunter2"}]}
        snapshot = json.loads(json.dumps(record))
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual((result.record, result.redacted_paths, result.count), ({}, (), 0))

    def test_sensitive_non_string_values_masked(self) -> None:
        result = redact_record({"secret": 1234, "cookie": None, "token": ["a", "b"]})
        self.assertEqual(result.record, {"secret": DEFAULT_MASK, "cookie": DEFAULT_MASK, "token": DEFAULT_MASK})
        self.assertEqual(result.redacted_paths, ("$.cookie", "$.secret", "$.token"))

    def test_custom_sensitive_keys(self) -> None:
        config = RedactionConfig(sensitive_keys=("ssn",))
        result = redact_record({"SSN": "123", "password": "x"}, config)
        self.assertEqual(result.record, {"SSN": DEFAULT_MASK, "password": "x"})

    def test_deterministic_ordering(self) -> None:
        a = redact_record({"z": "Bearer x", "a": "Bearer y", "m": [{"token": 1}]})
        b = redact_record({"m": [{"token": 1}], "a": "Bearer y", "z": "Bearer x"})
        self.assertEqual(a.redacted_paths, ("$.a", "$.m[0].token", "$.z"))
        self.assertEqual(a.redacted_paths, b.redacted_paths)
        self.assertEqual(a.record, b.record)

    def test_depth_boundary(self) -> None:
        config = RedactionConfig(max_depth=3)
        self.assertEqual(redact_record({"a": {"b": "x"}}, config).record, {"a": {"b": "x"}})
        with self.assertRaises(LogRedactError):
            redact_record({"a": {"b": {"c": "x"}}}, config)
        with self.assertRaises(LogRedactError):
            redact_record({"a": [["x"]]}, config)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            [],
            "{}",
            {1: "x"},
            {"a": {2: "x"}},
            {"a": float("nan")},
            {"a": [float("inf")]},
            {"a": (1, 2)},
            {"a": {1, 2}},
            {"a": b"bytes"},
            {"password": object()},
            {"token": {"x": float("-inf")}},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(LogRedactError):
                redact_record(record)

    def test_rejects_bad_config_object(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, config="strict")


class TestRedactionConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = RedactionConfig()
        self.assertEqual(config.mask, DEFAULT_MASK)
        self.assertIn("authorization", config.sensitive_keys)

    def test_boundaries_accepted(self) -> None:
        RedactionConfig(max_depth=1)
        RedactionConfig(max_depth=256)
        RedactionConfig(mask="x" * 64, sensitive_keys=())
        RedactionConfig(sensitive_keys=("k" * 64,))

    def test_rejects_invalid_settings(self) -> None:
        bad = [
            {"mask": ""},
            {"mask": "   "},
            {"mask": "x" * 65},
            {"mask": "a\nb"},
            {"mask": "[REDACTED]\n"},
            {"mask": "a\tb"},
            {"mask": "\x00x"},
            {"mask": "x\x7f"},
            {"mask": None},
            {"sensitive_keys": ["token"]},
            {"sensitive_keys": "token"},
            {"sensitive_keys": ("",)},
            {"sensitive_keys": ("a b",)},
            {"sensitive_keys": ("token\n",)},
            {"sensitive_keys": ("k" * 65,)},
            {"sensitive_keys": (3,)},
            {"redact_emails": 1},
            {"max_depth": 0},
            {"max_depth": 257},
            {"max_depth": -1},
            {"max_depth": True},
            {"max_depth": 2.0},
            {"max_depth": "8"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(LogRedactError):
                RedactionConfig(**kwargs)


class TestRedactJsonLine(unittest.TestCase):
    def test_happy_path_sorted_compact_output(self) -> None:
        line = json.dumps({"msg": "Bearer hunter2", "user": "bob", "password": "hunter2"})
        self.assertEqual(
            redact_json_line(line),
            '{"msg":"Bearer [REDACTED]","password":"[REDACTED]","user":"bob"}',
        )

    def test_is_deterministic(self) -> None:
        line = '{"b": "jane@example.com", "a": [1, 2.5, null, true]}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))
        self.assertEqual(redact_json_line(line), '{"a":[1,2.5,null,true],"b":"[REDACTED]"}')

    def test_empty_object_and_surrounding_spaces(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")
        self.assertEqual(redact_json_line('  {"a": 1}  '), '{"a":1}')

    def test_non_ascii_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"msg": "caf\\u00e9"}'), '{"msg":"café"}')

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "",
            "   ",
            '{"a": 1}\n',
            '{"a":\n1}',
            '{"a": 1}\r',
            "{not json",
            '{"a": 1} extra',
            "[1, 2]",
            '"text"',
            "null",
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"a": 1, "a": 2}',
            '{"x": {"a": 1, "a": 2}}',
            "[" * 50 + "]" * 50,
            '{"a": ' + "[" * 40 + "]" * 40 + "}",
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(LogRedactError):
                redact_json_line(line)

    def test_rejects_non_string_line(self) -> None:
        for value in (None, b"{}", {"a": 1}):
            with self.subTest(value=value), self.assertRaises(LogRedactError):
                redact_json_line(value)


if __name__ == "__main__":
    unittest.main()
