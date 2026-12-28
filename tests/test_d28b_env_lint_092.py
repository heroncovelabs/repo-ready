import tempfile
import unittest
from pathlib import Path

from repo_ready.d28b_env_lint_092 import (
    DEFAULT_FORBIDDEN_PATTERNS,
    RULE_DUPLICATE_KEY,
    RULE_MALFORMED,
    RULE_SECRET_VALUE,
    RULE_UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    lint_env,
    lint_env_file,
)

# Secret-like stand-ins are assembled from parts so no full literal exists.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
PEM_HEADER = "-" * 5 + "BEGIN RSA " + "PRIVATE" + " KEY" + "-" * 5
BOM = chr(0xFEFF)


def rules(report):
    return [(issue.line, issue.rule) for issue in report.issues]


class ParseTests(unittest.TestCase):
    def test_happy_path_entries(self):
        report = lint_env(
            "# comment\n"
            "\n"
            "APP_NAME=demo\n"
            "export PORT=8080\n"
            'GREETING="hello world"\n'
            "PATH_HINT='a b'  # trailing comment\n"
            "EMPTY=\n"
            "URL=http://x/#frag # note\n"
        )
        self.assertTrue(report.ok)
        self.assertEqual(
            report.entries,
            (
                EnvEntry("APP_NAME", "demo", 3, False),
                EnvEntry("PORT", "8080", 4, False),
                EnvEntry("GREETING", "hello world", 5, True),
                EnvEntry("PATH_HINT", "a b", 6, True),
                EnvEntry("EMPTY", "", 7, False),
                EnvEntry("URL", "http://x/#frag", 8, False),
            ),
        )

    def test_empty_and_blank_inputs(self):
        for text in ("", "\n", "   \n\t\n", "# only a comment", BOM):
            with self.subTest(text=text):
                report = lint_env(text)
                self.assertEqual(report.entries, ())
                self.assertEqual(report.issues, ())
                self.assertTrue(report.ok)

    def test_boundary_values(self):
        report = lint_env('A=1\n_=\nB=""\nC=\'\'\nD==\n')
        self.assertTrue(report.ok)
        self.assertEqual(
            report.values(), {"A": "1", "_": "", "B": "", "C": "", "D": "="}
        )

    def test_bom_and_line_endings(self):
        report = lint_env(BOM + "A=1\r\nB=2\rC=3")
        self.assertEqual([(e.key, e.line) for e in report.entries],
                         [("A", 1), ("B", 2), ("C", 3)])
        self.assertTrue(report.ok)

    def test_whitespace_around_key_and_separator(self):
        report = lint_env("  KEY =value\n")
        self.assertEqual(report.entries, (EnvEntry("KEY", "value", 1, False),))
        self.assertTrue(report.ok)

    def test_values_last_duplicate_wins(self):
        report = lint_env("A=1\nA=2\n")
        self.assertEqual(report.values(), {"A": "2"})


class RuleTests(unittest.TestCase):
    def test_duplicate_keys_reference_first_line(self):
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, RULE_DUPLICATE_KEY, "A already defined on line 1", "A"),
                EnvIssue(4, RULE_DUPLICATE_KEY, "A already defined on line 1", "A"),
            ),
        )

    def test_export_prefix_counts_as_same_key(self):
        report = lint_env("A=1\nexport A=2\n")
        self.assertEqual(rules(report), [(2, RULE_DUPLICATE_KEY)])

    def test_unquoted_whitespace(self):
        cases = {
            "A=hello world": "hello world",
            "A= leading": "leading",
            "A=trailing ": "trailing",
            "A=tab\there": "tab\there",
        }
        for text, value in cases.items():
            with self.subTest(text=text):
                report = lint_env(text)
                self.assertEqual(rules(report), [(1, RULE_UNQUOTED_WHITESPACE)])
                self.assertEqual(report.entries[0].value, value)

    def test_inline_comment_is_not_whitespace_issue(self):
        self.assertTrue(lint_env("A=value # comment\n").ok)

    def test_quoted_whitespace_is_allowed(self):
        self.assertTrue(lint_env("A=\" padded \"\nB=' x '\n").ok)

    def test_default_secret_patterns(self):
        text = f"AWS={AWS_KEY}\nGH={GITHUB_TOKEN}\nKEY=\"{PEM_HEADER}\"\n"
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.rule, i.key) for i in report.issues],
            [
                (1, RULE_SECRET_VALUE, "AWS"),
                (2, RULE_SECRET_VALUE, "GH"),
                (3, RULE_SECRET_VALUE, "KEY"),
            ],
        )
        self.assertIn("'aws-access-key-id'", report.issues[0].message)
        for issue in report.issues:
            self.assertNotIn(AWS_KEY, issue.message)
            self.assertNotIn(GITHUB_TOKEN, issue.message)

    def test_plain_values_are_not_secrets(self):
        self.assertTrue(lint_env("PASSWORD=hunter2\nID=AKIA123\n").ok)

    def test_custom_patterns_replace_defaults(self):
        patterns = {"hunter": r"hunter\d", "any-digit": r"\d"}
        report = lint_env(f"P=hunter2\nAWS={AWS_KEY}\n", forbidden_patterns=patterns)
        # Patterns are applied in sorted name order; defaults are not used.
        self.assertEqual(
            [i.message for i in report.issues],
            [
                "P value matches forbidden pattern 'any-digit'",
                "P value matches forbidden pattern 'hunter'",
            ],
        )

    def test_empty_patterns_disable_secret_check(self):
        self.assertTrue(lint_env(f"AWS={AWS_KEY}\n", forbidden_patterns={}).ok)

    def test_issue_ordering_is_deterministic(self):
        text = f"A=1\nA={AWS_KEY} x\nbad line\n"
        report = lint_env(text)
        self.assertEqual(
            rules(report),
            [
                (2, RULE_DUPLICATE_KEY),
                (2, RULE_SECRET_VALUE),
                (2, RULE_UNQUOTED_WHITESPACE),
                (3, RULE_MALFORMED),
            ],
        )
        self.assertEqual(report, lint_env(text))


class MalformedTests(unittest.TestCase):
    def test_malformed_lines_are_reported_not_raised(self):
        cases = [
            "NOEQUALS",
            "=value",
            "1KEY=x",
            "KEY-NAME=x",
            "MY KEY=x",
            "export",
            'A="unterminated',
            "A='open",
            'A="x" junk',
        ]
        for text in cases:
            with self.subTest(text=text):
                report = lint_env(text)
                self.assertEqual(report.entries, ())
                self.assertEqual(len(report.issues), 1)
                issue = report.issues[0]
                self.assertEqual((issue.line, issue.rule, issue.key), (1, RULE_MALFORMED, None))
                self.assertFalse(report.ok)

    def test_malformed_line_does_not_stop_parsing(self):
        report = lint_env("A=1\noops\nB=2\n")
        self.assertEqual([e.key for e in report.entries], ["A", "B"])
        self.assertEqual(rules(report), [(2, RULE_MALFORMED)])


class InvalidInputTests(unittest.TestCase):
    def test_non_string_text(self):
        for value in (None, b"A=1", 42, ["A=1"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    lint_env(value)

    def test_invalid_patterns(self):
        cases = [
            ["not", "a", "mapping"],
            {"": r"x"},
            {"  ": r"x"},
            {1: r"x"},
            {"empty": ""},
            {"bytes": b"x"},
            {"broken": r"("},
        ]
        for patterns in cases:
            with self.subTest(patterns=patterns):
                with self.assertRaises(EnvLintError):
                    lint_env("A=1", forbidden_patterns=patterns)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(EnvLintError, ValueError))

    def test_default_patterns_compile(self):
        self.assertTrue(lint_env("A=1", forbidden_patterns=DEFAULT_FORBIDDEN_PATTERNS).ok)


class FileTests(unittest.TestCase):
    def test_lint_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_bytes(b"A=1\r\nA=two words\r\n")
            report = lint_env_file(path)
        self.assertEqual(
            rules(report), [(2, RULE_DUPLICATE_KEY), (2, RULE_UNQUOTED_WHITESPACE)]
        )
        self.assertEqual(report.values(), {"A": "two words"})


if __name__ == "__main__":
    unittest.main()
