"""Tests for the ``.env.example`` runtime contract checker."""

from __future__ import annotations

import json
import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    INVALID_NAME,
    MASK,
    check_env_contract,
    parse_env_example,
)

TEMPLATE = """\
# service settings
export PORT=8080   # type: int
DEBUG="false" # type: bool
SERVICE_URL='https://example.test/#frag'  # type: url
API_TOKEN=  # type: secret
GREETING="say \\"hi\\" # not a comment"
COLOR=blue#green
"""

VALID = {
    "PORT": "-1",
    "DEBUG": "YES",
    "SERVICE_URL": "postgres://db.test:5432/app",
    "API_TOKEN": "tok-123456",
    "GREETING": "",
    "COLOR": "red",
}


def _output(report) -> str:
    return report.render() + json.dumps(report.to_dict()) + repr(report)


class ParseTests(unittest.TestCase):
    def test_comments_quotes_and_annotations(self):
        entries, problems = parse_env_example("\ufeff" + TEMPLATE.replace("\n", "\r\n"))
        self.assertEqual(problems, ())
        self.assertEqual(entries["PORT"].value, "8080")
        self.assertEqual(entries["SERVICE_URL"].value, "https://example.test/#frag")
        self.assertEqual(entries["GREETING"].value, 'say "hi" # not a comment')
        self.assertEqual(entries["COLOR"].value, "blue#green")
        self.assertEqual(entries["API_TOKEN"].value, "")
        self.assertEqual(
            [entries[k].type for k in ("PORT", "DEBUG", "SERVICE_URL", "API_TOKEN")],
            ["int", "bool", "url", "secret"],
        )

    def test_template_problems_never_echo_content(self):
        text = "hunter2 oops\nA=1 # type: hunter2\nA=2\nB=\"hunter2\nC=hunter2\n"
        entries, problems = parse_env_example(text)
        self.assertEqual(sorted(entries), ["A", "B"])
        self.assertEqual(
            sorted((p.line, p.message) for p in problems),
            [
                (1, "line is not KEY=value"),
                (2, "unknown type annotation"),
                (3, "duplicate key"),
                (4, "unterminated quote"),
            ],
        )
        self.assertNotIn("hunter2", repr(problems) + repr(entries))

    def test_multiline_quoted_value(self):
        entries, problems = parse_env_example('PRIVATE_KEY="line1\nX=line2" # type: secret\n')
        self.assertEqual(problems, ())
        self.assertEqual(list(entries), ["PRIVATE_KEY"])
        self.assertEqual(entries["PRIVATE_KEY"].type, "secret")


class CheckTests(unittest.TestCase):
    def test_valid_config(self):
        report = check_env_contract(TEMPLATE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.render(), "env contract: OK")

    def test_missing_and_extra_are_sorted_and_deterministic(self):
        env = dict(VALID, ZED="1", ALPHA="2")
        del env["PORT"], env["DEBUG"]
        report = check_env_contract(TEMPLATE, env)
        self.assertEqual(report.keys("missing"), ("DEBUG", "PORT"))
        self.assertEqual(report.keys("extra"), ("ALPHA", "ZED"))
        self.assertEqual(report, check_env_contract(TEMPLATE, dict(reversed(env.items()))))

    def test_type_errors(self):
        env = dict(VALID, PORT="80.5", DEBUG="maybe", SERVICE_URL="not-a-url", API_TOKEN=" ")
        report = check_env_contract(TEMPLATE, env)
        self.assertEqual(
            report.keys("type_mismatch"), ("API_TOKEN", "DEBUG", "PORT", "SERVICE_URL")
        )
        self.assertIn("expected int, got '80.5'", report.render())
        for url in ("http://host:abc", "http://[bad", "http://a b"):
            bad = check_env_contract(TEMPLATE, dict(VALID, SERVICE_URL=url))
            self.assertEqual(bad.keys("type_mismatch"), ("SERVICE_URL",), url)

    def test_secret_annotated_and_sensitive_names_are_masked(self):
        template = "OPAQUE= # type: secret\nOPAQUE= # type: int\nDB_PASSWORD=0 # type: int\n"
        env = {"OPAQUE": "raw-opaque", "DB_PASSWORD": "raw-password"}
        report = check_env_contract(template, env)
        output = _output(report)
        self.assertNotIn("raw-", output)
        self.assertIn(MASK, output)

    def test_secret_reused_or_embedded_elsewhere_is_masked(self):
        env = dict(VALID, PORT="x-tok-123456", DEBUG="tok-1234")
        env["tok-123456"] = "1"
        env["SERVICE_URL"] = "//user:pw-raw@host"
        report = check_env_contract(TEMPLATE, env)
        output = _output(report)
        self.assertNotIn("tok-1234", output)
        self.assertNotIn("pw-raw", output)
        self.assertEqual(report.keys("extra"), (INVALID_NAME,))

    def test_non_string_value_is_rejected_without_echo(self):
        with self.assertRaises(TypeError) as caught:
            check_env_contract(TEMPLATE, {"API_TOKEN": b"raw-bytes"})
        self.assertNotIn("raw-bytes", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
