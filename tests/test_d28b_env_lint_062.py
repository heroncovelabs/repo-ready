import dataclasses
import unittest

from repo_ready.d28b_env_lint_062 import (
    ISSUE_CODES,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    parse_env,
)

# Built from parts so no complete credential-shaped literal appears in source.
FAKE_AWS_KEY = "AKIA" + "ABCD" * 4
FAKE_GITHUB_TOKEN = "ghp_" + "a1B2" * 9
FAKE_PRIVATE_KEY_HEADER = "-" * 5 + "BEGIN RSA " + "PRIVATE KEY" + "-" * 5


class TestParse(unittest.TestCase):
    def test_empty_and_comment_only_text(self) -> None:
        self.assertEqual(parse_env(""), ())
        self.assertEqual(parse_env("\n\n   \n# just a comment\n  # indented\n"), ())

    def test_basic_assignments_in_file_order(self) -> None:
        self.assertEqual(
            parse_env("B=2\nA=1\n"),
            (EnvEntry("B", "2", 1, False), EnvEntry("A", "1", 2, False)),
        )

    def test_quoted_values(self) -> None:
        entries = parse_env("A=\"hello world\"\nB='it # is'\nC=\"\"\n")
        self.assertEqual(
            entries,
            (
                EnvEntry("A", "hello world", 1, True),
                EnvEntry("B", "it # is", 2, True),
                EnvEntry("C", "", 3, True),
            ),
        )

    def test_quoted_value_with_trailing_comment(self) -> None:
        self.assertEqual(parse_env('A="x"  # note'), (EnvEntry("A", "x", 1, True),))

    def test_unquoted_inline_comment_and_hash_in_value(self) -> None:
        self.assertEqual(
            parse_env("A=value # note\nB=a#b\n"),
            (EnvEntry("A", "value", 1, False), EnvEntry("B", "a#b", 2, False)),
        )

    def test_empty_value_and_equals_in_value(self) -> None:
        self.assertEqual(
            parse_env("A=\nB=x=y\n"),
            (EnvEntry("A", "", 1, False), EnvEntry("B", "x=y", 2, False)),
        )

    def test_export_prefix_and_crlf(self) -> None:
        self.assertEqual(
            parse_env("export A=1\r\nexport=2\r\n"),
            (EnvEntry("A", "1", 1, False), EnvEntry("export", "2", 2, False)),
        )

    def test_line_numbers_count_skipped_lines(self) -> None:
        self.assertEqual(parse_env("# c\n\nKEY=v")[0].line, 3)

    def test_entries_are_frozen(self) -> None:
        entry = parse_env("A=1")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_malformed(self, text: str, message: str) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env(text)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_missing_equals(self) -> None:
        self.assert_malformed("A=1\nhunter2\n", "line 2: expected KEY=value")

    def test_invalid_keys(self) -> None:
        for text in ("=1", "1A=1", "MY-KEY=1", "A B=1", "export =1"):
            with self.subTest(text=text):
                self.assert_malformed(text, "line 1: invalid key")

    def test_unterminated_quote(self) -> None:
        self.assert_malformed("A=\"hunter2", "line 1: unterminated quoted value")
        self.assert_malformed("A='x\"", "line 1: unterminated quoted value")

    def test_text_after_closing_quote(self) -> None:
        self.assert_malformed("A=\"x\"hunter2", "line 1: unexpected text after quoted value")

    def test_error_does_not_leak_contents(self) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env("PASSWORD='hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_input(self) -> None:
        for value in (None, b"A=1", ["A=1"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_env(value)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    lint_env(value)  # type: ignore[arg-type]


class TestLint(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("A=1\nB=\"two words\"\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_input(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport((), ()))
        self.assertTrue(lint_env("").ok)

    def test_duplicate_keys(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, "duplicate-key", "A", "A already defined on line 1"),
                EnvIssue(4, "duplicate-key", "A", "A already defined on line 1"),
            ),
        )
        self.assertEqual([e.value for e in report.entries if e.key == "A"], ["1", "3", "4"])

    def test_unquoted_whitespace(self) -> None:
        text = "A=two words\nB= leading\nC=trailing  \nD=tab\tbed\nE=ok # comment\n"
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.code, i.key) for i in report.issues],
            [
                (1, "unquoted-whitespace", "A"),
                (2, "unquoted-whitespace", "B"),
                (3, "unquoted-whitespace", "C"),
                (4, "unquoted-whitespace", "D"),
            ],
        )
        self.assertEqual(report.entries[2].value, "trailing")

    def test_quoted_whitespace_is_allowed(self) -> None:
        self.assertTrue(lint_env("A=' padded '\nB= \"x\"\n").ok)

    def test_secret_values(self) -> None:
        text = f"AWS={FAKE_AWS_KEY}\nGH=\"{FAKE_GITHUB_TOKEN}\"\nKEY='{FAKE_PRIVATE_KEY_HEADER}'\n"
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.code, i.key, i.message) for i in report.issues],
            [
                (1, "secret-value", "AWS", "AWS value looks like a aws-access-key-id"),
                (2, "secret-value", "GH", "GH value looks like a github-token"),
                (3, "secret-value", "KEY", "KEY value looks like a private-key"),
            ],
        )
        for issue in report.issues:
            self.assertNotIn(FAKE_AWS_KEY, issue.message)
            self.assertNotIn(FAKE_GITHUB_TOKEN, issue.message)

    def test_secret_pattern_boundaries(self) -> None:
        too_short = "AKIA" + "ABCD" * 3 + "ABC"
        too_long = FAKE_AWS_KEY + "X"
        self.assertTrue(lint_env(f"A={too_short}\nB={too_long}\nC=hunter2\n").ok)

    def test_custom_and_disabled_patterns(self) -> None:
        text = "PASSWORD=hunter2\n"
        report = lint_env(text, secret_patterns={"weak-password": r"^hunter\d$"})
        self.assertEqual(
            report.issues,
            (EnvIssue(1, "secret-value", "PASSWORD", "PASSWORD value looks like a weak-password"),),
        )
        self.assertTrue(lint_env(f"A={FAKE_AWS_KEY}", secret_patterns={}).ok)

    def test_issues_sorted_by_line_then_code(self) -> None:
        text = f"A=1\nA={FAKE_AWS_KEY} x\nB=y z\n"
        report = lint_env(text, secret_patterns={"z": "AKIA", "a": "x"})
        self.assertEqual(
            [(i.line, i.code, i.message) for i in report.issues],
            [
                (2, "duplicate-key", "A already defined on line 1"),
                (2, "unquoted-whitespace", "A has an unquoted value containing whitespace"),
                (2, "secret-value", "A value looks like a a"),
                (2, "secret-value", "A value looks like a z"),
                (3, "unquoted-whitespace", "B has an unquoted value containing whitespace"),
            ],
        )
        self.assertEqual({i.code for i in report.issues}, set(ISSUE_CODES))

    def test_deterministic_results(self) -> None:
        text = f"B=1 2\nA={FAKE_AWS_KEY}\nB=3\n"
        self.assertEqual(lint_env(text), lint_env(text))

    def test_report_is_frozen(self) -> None:
        report = lint_env("")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]


class TestLintOptionErrors(unittest.TestCase):
    def test_patterns_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            lint_env("A=1", secret_patterns=["x"])  # type: ignore[arg-type]

    def test_invalid_pattern_entries(self) -> None:
        cases = {
            "secret pattern names must be non-empty strings": ({"": "x"}, {1: "x"}),
            "secret pattern 'p' must be a non-empty string": ({"p": ""}, {"p": 3}),
            "secret pattern 'p' is not a valid regular expression": ({"p": "("},),
        }
        for message, options in cases.items():
            for patterns in options:
                with self.subTest(patterns=patterns):
                    with self.assertRaises(EnvLintError) as ctx:
                        lint_env("A=1", secret_patterns=patterns)  # type: ignore[arg-type]
                    self.assertEqual(str(ctx.exception), message)

    def test_options_validated_before_parsing(self) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            lint_env("not valid", secret_patterns={"p": "("})
        self.assertIn("regular expression", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
