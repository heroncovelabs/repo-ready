"""Tests for the ``.env.example`` contract checker."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.env_contract_checker_m23_b00 import (
    EXTRA_KEY,
    MASK,
    MISSING_KEY,
    TYPE_MISMATCH,
    EnvParseError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
    parse_env_example_file,
)

EXAMPLE = """\
# service settings
PORT=8080  # type: int
DEBUG=false # type: bool
export BASE_URL="https://example.com/#top"  # type: url
API_KEY=changeme # type: secret
GREETING='hello # not a comment'
"""

VALID = {
    "PORT": "9000",
    "DEBUG": "Yes",
    "BASE_URL": "http://localhost:3000/api",
    "API_KEY": "s3cr3t-value",
    "GREETING": "",
}


def _summary(report):
    return [(item.kind, item.key) for item in report.diagnostics]


def _rendered(report):
    return report.format_text() + json.dumps(report.to_dict()) + repr(report)


class ParseTests(unittest.TestCase):
    def test_comments_quotes_and_annotations(self):
        entries = parse_env_example(EXAMPLE)
        self.assertEqual(
            [(e.key, e.type, e.example) for e in entries],
            [
                ("PORT", "int", "8080"),
                ("DEBUG", "bool", "false"),
                ("BASE_URL", "url", "https://example.com/#top"),
                ("API_KEY", "secret", "changeme"),
                ("GREETING", "str", "hello # not a comment"),
            ],
        )

    def test_value_edge_cases(self):
        entries = parse_env_example(
            '\ufeffA=ab#cd\r\nB= # type: int\nC=# type: bool\nD="a\\nb\\"c"\nE=x # note # type: int\n'
        )
        self.assertEqual(
            [(e.type, e.example) for e in entries],
            [("str", "ab#cd"), ("int", ""), ("bool", ""), ("str", 'a\nb"c'), ("int", "x")],
        )

    def test_errors_never_quote_content(self):
        cases = [
            "TOKEN='hunter2",
            'TOKEN="ok" hunter2',
            "hunter2",
            "TOKEN=x # type: hunter2",
            "TOKEN=hunter2 # type: int # type: bool",
            "TOKEN=a\nTOKEN=hunter2",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(EnvParseError) as caught:
                    parse_env_example(text)
                self.assertNotIn("hunter2", str(caught.exception))

    def test_file_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.example"
            path.write_text(EXAMPLE, encoding="utf-8")
            self.assertEqual(parse_env_example_file(path), parse_env_example(EXAMPLE))
            path.write_bytes(b"A=\xff")
            with self.assertRaises(EnvParseError):
                parse_env_example_file(path)


class CheckTests(unittest.TestCase):
    def test_valid_config(self):
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.format_text(), "environment contract: ok")
        self.assertEqual(report.to_dict(), {"ok": True, "diagnostics": []})

    def test_missing_and_extra_keys_are_sorted(self):
        candidate = {"ZED": "1", "ALPHA": "2", "GREETING": "hi"}
        report = check_env_contract(EXAMPLE, candidate)
        self.assertFalse(report.ok)
        self.assertEqual(
            _summary(report),
            [
                (MISSING_KEY, "API_KEY"),
                (MISSING_KEY, "BASE_URL"),
                (MISSING_KEY, "DEBUG"),
                (MISSING_KEY, "PORT"),
                (EXTRA_KEY, "ALPHA"),
                (EXTRA_KEY, "ZED"),
            ],
        )
        reversed_candidate = dict(reversed(list(candidate.items())))
        self.assertEqual(report, check_env_contract(EXAMPLE, reversed_candidate))

    def test_type_mismatches(self):
        bad = {
            "PORT": ["", "8.5", "1_000", " 1", "abc"],
            "DEBUG": ["", "maybe", "2"],
            "BASE_URL": ["", "example.com", "http://", "http://host:abc", "http://a b"],
            "API_KEY": ["", "   "],
        }
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    report = check_env_contract(EXAMPLE, {**VALID, key: value})
                    self.assertEqual(_summary(report), [(TYPE_MISMATCH, key)])

    def test_non_sensitive_mismatch_shows_value(self):
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"})
        self.assertIn("PORT: expected int, got 'eighty'", report.format_text())

    def test_non_string_value_is_a_mismatch(self):
        report = check_env_contract(EXAMPLE, {**VALID, "PORT": 80})
        self.assertEqual(_summary(report), [(TYPE_MISMATCH, "PORT")])

    def test_invalid_candidate_raises(self):
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, ["PORT"])
        with self.assertRaises(TypeError):
            check_env_contract(EXAMPLE, {1: "x"})


class MaskingTests(unittest.TestCase):
    def assert_masked(self, example, candidate, *raw):
        report = check_env_contract(example, candidate)
        self.assertFalse(report.ok)
        self.assertIn(MASK, report.format_text())
        for value in raw:
            self.assertNotIn(value, _rendered(report))

    def test_sensitive_names(self):
        for name in ("API_KEY", "DB_PASSWORD", "githubToken", "clientSecret", "PGPASSWORD", "apiKey"):
            self.assertTrue(is_sensitive_name(name), name)
        for name in ("PORT", "MONKEY_COUNT", "AUTHOR", "BASE_URL"):
            self.assertFalse(is_sensitive_name(name), name)

    def test_sensitive_name_is_masked(self):
        self.assert_masked("DB_PASSWORD=1 # type: int", {"DB_PASSWORD": "hunter2"}, "hunter2")

    def test_secret_annotation_masks_plain_name(self):
        entries = parse_env_example("BLOB=example-blob # type: secret")
        self.assertNotIn("example-blob", repr(entries))
        self.assert_masked(entries, {"BLOB": " \t "}, " \t ")

    def test_extra_values_are_masked(self):
        self.assert_masked("", {"UNKNOWN": "hunter2"}, "hunter2")

    def test_url_credentials_are_masked(self):
        self.assert_masked(
            "SERVICE=1 # type: int", {"SERVICE": "postgres://u:hunter2@db/x"}, "hunter2"
        )

    def test_secret_copied_into_plain_key_is_masked(self):
        self.assert_masked(
            "PORT=1 # type: int\nAPI_TOKEN=x # type: secret",
            {"PORT": "hunter2", "API_TOKEN": "hunter2"},
            "hunter2",
        )


if __name__ == "__main__":
    unittest.main()
