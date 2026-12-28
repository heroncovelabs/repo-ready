import dataclasses
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28b_env_lint_182 import (
    DUPLICATE_KEY,
    FORBIDDEN_VALUE,
    MALFORMED,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    lint_env_file,
)

# Assembled from parts so no complete credential literal appears in source.
FAKE_AWS_KEY = "AKIA" + "ABCD" * 4
FAKE_GITHUB_TOKEN = "ghp_" + "a1B2" * 9


def codes(report: EnvLintReport) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in report.issues]


class TestParsing(unittest.TestCase):
    def test_empty_input(self) -> None:
        report = lint_env("")
        self.assertEqual(report, EnvLintReport((), ()))
        self.assertTrue(report.ok)

    def test_blank_and_comment_lines_are_skipped(self) -> None:
        report = lint_env("\n   \n# comment\n  # indented comment\n")
        self.assertEqual(report, EnvLintReport((), ()))

    def test_clean_file(self) -> None:
        text = "A=1\nexport B=two\nC='hello world'\nD=\"x y\"\nE=\n"
        report = lint_env(text)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.entries,
            (
                EnvEntry("A", "1", 1, False),
                EnvEntry("B", "two", 2, False),
                EnvEntry("C", "hello world", 3, True),
                EnvEntry("D", "x y", 4, True),
                EnvEntry("E", "", 5, False),
            ),
        )

    def test_whitespace_around_equals_and_crlf(self) -> None:
        report = lint_env("  KEY = value  \r\nOTHER=1\r\n")
        self.assertTrue(report.ok)
        self.assertEqual(
            [(e.key, e.value, e.line) for e in report.entries],
            [("KEY", "value", 1), ("OTHER", "1", 2)],
        )

    def test_inline_comments(self) -> None:
        report = lint_env("A=1 # note\nB='x # y' # note\nC=a#b\n")
        self.assertTrue(report.ok)
        self.assertEqual([e.value for e in report.entries], ["1", "x # y", "a#b"])

    def test_value_may_contain_equals(self) -> None:
        report = lint_env("URL=postgres://h/db?a=b\n")
        self.assertEqual(report.entries[0].value, "postgres://h/db?a=b")

    def test_empty_quoted_value(self) -> None:
        report = lint_env("A=''\nB=\"\"\n")
        self.assertTrue(report.ok)
        self.assertEqual([(e.value, e.quoted) for e in report.entries], [("", True), ("", True)])

    def test_report_is_frozen(self) -> None:
        report = lint_env("A=1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]


class TestIssues(unittest.TestCase):
    def test_duplicate_key(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, DUPLICATE_KEY, "A", "key already assigned on line 1"),
                EnvIssue(4, DUPLICATE_KEY, "A", "key already assigned on line 1"),
            ),
        )
        self.assertEqual(len(report.entries), 4)

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("a=1\nA=1\n").ok)

    def test_export_prefix_counts_as_same_key(self) -> None:
        self.assertEqual(codes(lint_env("A=1\nexport A=2\n")), [(2, DUPLICATE_KEY)])

    def test_unquoted_whitespace(self) -> None:
        report = lint_env("A=hello world\nB=tab\there\nC='ok now'\n")
        self.assertEqual(codes(report), [(1, UNQUOTED_WHITESPACE), (2, UNQUOTED_WHITESPACE)])
        self.assertEqual(report.issues[0].key, "A")

    def test_malformed_lines(self) -> None:
        text = "NOEQUALS\n=value\n1BAD=x\nBAD-KEY=x\nA='open\nB=\"x\"trailing\nexport\n"
        report = lint_env(text)
        self.assertEqual([issue.code for issue in report.issues], [MALFORMED] * 7)
        self.assertEqual([issue.line for issue in report.issues], list(range(1, 8)))
        self.assertEqual(report.entries, ())
        self.assertEqual(report.issues[4].key, "A")
        self.assertEqual(report.issues[0].key, "")

    def test_malformed_line_does_not_count_as_assignment(self) -> None:
        self.assertEqual(codes(lint_env("A='open\nA=1\n")), [(1, MALFORMED)])

    def test_default_forbidden_patterns(self) -> None:
        text = (
            f"AWS={FAKE_AWS_KEY}\n"
            f"GH='{FAKE_GITHUB_TOKEN}'\n"
            "KEY=\"-----BEGIN RSA " + "PRIVATE KEY-----\"\n"
            "SLACK=xoxb-" + "1234567890ab\n"
            "SAFE=hunter2\n"
        )
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.code, i.message) for i in report.issues],
            [
                (1, FORBIDDEN_VALUE, "value matches forbidden pattern 'aws-access-key-id'"),
                (2, FORBIDDEN_VALUE, "value matches forbidden pattern 'github-token'"),
                (3, FORBIDDEN_VALUE, "value matches forbidden pattern 'private-key'"),
                (4, FORBIDDEN_VALUE, "value matches forbidden pattern 'slack-token'"),
            ],
        )

    def test_messages_never_leak_values(self) -> None:
        report = lint_env(f"A={FAKE_AWS_KEY}\nA={FAKE_AWS_KEY} x\n")
        self.assertEqual(len(report.issues), 4)
        for issue in report.issues:
            self.assertNotIn(FAKE_AWS_KEY, issue.message)

    def test_custom_forbidden_patterns_replace_defaults(self) -> None:
        patterns = {"zeta": r"hunter\d", "alpha": r"^hunter"}
        report = lint_env(f"P=hunter2\nAWS={FAKE_AWS_KEY}\n", patterns)
        self.assertEqual(
            [issue.message for issue in report.issues],
            [
                "value matches forbidden pattern 'alpha'",
                "value matches forbidden pattern 'zeta'",
            ],
        )

    def test_empty_patterns_disable_secret_checks(self) -> None:
        self.assertTrue(lint_env(f"AWS={FAKE_AWS_KEY}\n", {}).ok)

    def test_multiple_issues_sorted_by_line_then_code(self) -> None:
        text = f"A={FAKE_AWS_KEY}\nB=x\nA={FAKE_AWS_KEY} tail\nbad\n"
        self.assertEqual(
            codes(lint_env(text)),
            [
                (1, FORBIDDEN_VALUE),
                (3, DUPLICATE_KEY),
                (3, UNQUOTED_WHITESPACE),
                (3, FORBIDDEN_VALUE),
                (4, MALFORMED),
            ],
        )

    def test_deterministic_results(self) -> None:
        text = "B=1\nA=x y\nB=2\nC\n"
        patterns = {"b": "2", "a": "1"}
        first = lint_env(text, patterns)
        self.assertEqual(first, lint_env(text, dict(reversed(patterns.items()))))
        self.assertEqual(first, lint_env(text, patterns))


class TestFile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_lint_file(self) -> None:
        path = self.root / ".env"
        path.write_text("A=1\nA=2\n", encoding="utf-8")
        self.assertEqual(lint_env_file(path), lint_env("A=1\nA=2\n"))
        self.assertEqual(lint_env_file(str(path)), lint_env("A=1\nA=2\n"))

    def test_missing_file(self) -> None:
        with self.assertRaisesRegex(EnvLintError, "not a readable UTF-8 file"):
            lint_env_file(self.root / "missing.env")

    def test_non_utf8_file(self) -> None:
        path = self.root / ".env"
        path.write_bytes(b"A=\xff\n")
        with self.assertRaises(EnvLintError):
            lint_env_file(path)

    def test_invalid_path_type(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env_file(123)  # type: ignore[arg-type]


class TestInvalidArguments(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        for bad in (None, b"A=1", 1, ["A=1"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(EnvLintError, "text must be a str"):
                lint_env(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvLintError, ValueError))

    def test_patterns_must_be_mapping(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env("A=1", ["x"])  # type: ignore[arg-type]

    def test_invalid_pattern_entries(self) -> None:
        for bad in ({"": "x"}, {1: "x"}, {"n": ""}, {"n": 5}, {"n": "("}):
            with self.subTest(bad=bad), self.assertRaises(EnvLintError):
                lint_env("A=1", bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
