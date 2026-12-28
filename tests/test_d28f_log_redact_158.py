import dataclasses
import unittest

from repo_ready.d28f_log_redact_158 import (
    MAX_DEPTH,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

# Assembled at run time so secret scanners do not flag this file.
API_KEY = "sk-" + "a1" * 12
AWS_KEY = "AKIA" + "A" * 16


def nested(depth: int) -> dict:
    record: dict = {}
    for _ in range(depth - 1):
        record = {"a": record}
    return record


class TestText(unittest.TestCase):
    def test_patterns(self) -> None:
        cases = {
            "Bearer abc123def456": "Bearer [REDACTED:bearer_token]",
            "Authorization: Bearer abc": "Authorization: Bearer [REDACTED:bearer_token]",
            "Authorization: Basic dXNlcg==": "Authorization: Basic [REDACTED:credential]",
            f"key {API_KEY}.": "key [REDACTED:api_key].",
            AWS_KEY: "[REDACTED:api_key]",
            "password=hunter2&x=1": "password=[REDACTED:credential]&x=1",
            'DB_PASSWORD: "two words"': 'DB_PASSWORD: "[REDACTED:credential]"',
            "postgres://u:p@ss@db.local/x": "postgres://[REDACTED:url_credential]@db.local/x",
            "mail a.b+c@example.co.uk.": "mail [REDACTED:email].",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), expected)
                self.assertEqual(redact_text(expected), expected)

    def test_lookalikes_are_kept(self) -> None:
        for text in (
            "",
            "the bearer instrument",
            "Bearer authentication.",
            "icon@2x.png",
            "pkg@1.2.3",
            "task-" + "a1" * 12,
            AWS_KEY + "A",
            "max_tokens=5",
            "password_policy=strict",
            "https://example.com:8080/a@b",
        ):
            with self.subTest(text=text):
                self.assertEqual(redact_text(text), text)

    def test_non_string(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text(None)  # type: ignore[arg-type]


class TestRecord(unittest.TestCase):
    def test_nested_record_is_redacted_without_mutation(self) -> None:
        record = {"z": [{"msg": "to x@example.com"}], "Api-Key": 12345, "n": 1.5}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "Api-Key": "[REDACTED:sensitive_field]",
                "n": 1.5,
                "z": [{"msg": "to [REDACTED:email]"}],
            },
        )
        self.assertEqual(result.counts, (("email", 1), ("sensitive_field", 1)))
        self.assertEqual(result.total, 2)
        self.assertEqual(record["Api-Key"], 12345)
        self.assertEqual(redact_record(result.record).total, 0)

    def test_blank_sensitive_values_are_kept(self) -> None:
        record = {"password": "", "token": None, "secret": [], "client_secret": False}
        self.assertEqual(redact_record(record), RedactionResult(dict(sorted(record.items())), ()))

    def test_colliding_keys_are_kept_apart(self) -> None:
        result = redact_record({"b@example.com": 2, "a@example.com": 1, "[REDACTED:email]": 0})
        self.assertEqual(
            result.record,
            {"[REDACTED:email]": 0, "[REDACTED:email]#2": 1, "[REDACTED:email]#3": 2},
        )

    def test_deterministic_ordering(self) -> None:
        first = redact_record({"b": 1, "a": {"d": 2, "c": 3}})
        second = redact_record({"a": {"c": 3, "d": 2}, "b": 1})
        self.assertEqual(first.to_json(), '{"a":{"c":3,"d":2},"b":1}')
        self.assertEqual(first.to_json(), second.to_json())

    def test_empty_and_frozen(self) -> None:
        result = redact_record({})
        self.assertEqual((result.record, result.total), ({}, 0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.counts = ()  # type: ignore[misc]

    def test_depth_limit(self) -> None:
        redact_record(nested(MAX_DEPTH))
        with self.assertRaises(LogRedactError):
            redact_record(nested(MAX_DEPTH + 1))

    def test_invalid_records(self) -> None:
        cycle: dict = {}
        cycle["self"] = cycle
        for record in (
            None,
            [],
            {1: "a"},
            {"a": (1,)},
            {"a": b"x"},
            {"a": float("nan")},
            {"password": {"x": object()}},
            cycle,
        ):
            with self.subTest(kind=type(record).__name__):
                with self.assertRaises(LogRedactError):
                    redact_record(record)  # type: ignore[arg-type]


class TestJsonLines(unittest.TestCase):
    def test_happy_path(self) -> None:
        results = redact_json_lines(['{"pwd":"x"}', "{}"])
        self.assertEqual(
            [r.to_json() for r in results], ['{"pwd":"[REDACTED:sensitive_field]"}', "{}"]
        )
        self.assertEqual(redact_json_lines([]), ())

    def test_malformed_lines(self) -> None:
        for line in ("", "  ", "{", "[]", "1", '{"a":1,"a":2}', '{"a":NaN}', '{"a":1e999}',
                     "{} {}", "[" * 100000):
            with self.subTest(line=line[:20]):
                with self.assertRaises(LogRedactError):
                    redact_json_line(line)

    def test_error_names_line_without_contents(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_lines(["{}", "hunter2"])
        self.assertEqual(str(ctx.exception), "line 2: line is not valid JSON")

    def test_invalid_batch_type(self) -> None:
        for lines in ("{}", None, [b"{}"]):
            with self.subTest(lines=lines):
                with self.assertRaises(LogRedactError):
                    redact_json_lines(lines)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
