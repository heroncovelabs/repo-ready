import unittest

from repo_ready.d28b_env_lint_032 import (
    DEFAULT_FORBIDDEN_PATTERNS,
    DUPLICATE_KEY,
    SECRET_VALUE,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    lint_env,
    parse_env,
)

# Secret-shaped values are assembled from parts so no full literal is in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
PRIVATE_KEY = "-----BEGIN RSA " + "PRIVATE KEY-----"


class TestParseEnv(unittest.TestCase):
    def test_parses_assignments_in_file_order(self) -> None:
        text = "# comment\n\nB=2\nexport A=1\n  C='x y' # note\nD=\"q \\\" r\"\nE=\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry(line=3, key="B", value="2", quoted=False),
                EnvEntry(line=4, key="A", value="1", quoted=False),
                EnvEntry(line=5, key="C", value="x y", quoted=True),
                EnvEntry(line=6, key="D", value='q \\" r', quoted=True),
                EnvEntry(line=7, key="E", value="", quoted=False),
            ),
        )

    def test_inline_comments_on_unquoted_values(self) -> None:
        entries = parse_env("A=1 # one\nB=a#b\nC= # empty\n")
        self.assertEqual([entry.value for entry in entries], ["1", "a#b", ""])

    def test_empty_and_comment_only_text(self) -> None:
        for text in ("", "\n\n", "   \n# only\n\t# indented comment\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_env(text), ())

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_env("A=1\r\nB=2\r\n"), (EnvEntry(1, "A", "1", False), EnvEntry(2, "B", "2", False)))

    def test_rejects_malformed_lines(self) -> None:
        cases = {
            "no equals": "A=1\nJUST_TEXT\n",
            "bad key": "1A=x\n",
            "dashed key": "MY-KEY=x\n",
            "empty key": "=x\n",
            "unterminated double": 'A="open\n',
            "unterminated single": "A='open\n",
            "trailing text": 'A="x" y\n',
        }
        for name, text in cases.items():
            with self.subTest(name=name), self.assertRaises(EnvLintError):
                parse_env(text)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(EnvLintError, r"^line 3: "):
            parse_env("A=1\n\nbroken\n")

    def test_rejects_non_string_text(self) -> None:
        for text in (None, b"A=1", ["A=1"], 3):
            with self.subTest(text=text), self.assertRaises(TypeError):
                parse_env(text)


class TestLintEnv(unittest.TestCase):
    def test_clean_file_is_ok(self) -> None:
        report = lint_env("A=1\nB='two words'\nC=\"also fine\"\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 3)

    def test_empty_text_is_ok(self) -> None:
        report = lint_env("")
        self.assertTrue(report.ok)
        self.assertEqual((report.entries, report.issues), ((), ()))

    def test_duplicate_keys_flag_each_repeat(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nexport A=4\n")
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, DUPLICATE_KEY, "A", "A already assigned on line 1"),
                EnvIssue(4, DUPLICATE_KEY, "A", "A already assigned on line 1"),
            ),
        )

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("a=1\nA=1\n").ok)

    def test_unquoted_whitespace(self) -> None:
        report = lint_env("A=two words\nB= leading\nC=trailing \nD=tab\there\nE=fine # comment\n")
        self.assertEqual(
            [(issue.line, issue.code) for issue in report.issues],
            [(line, UNQUOTED_WHITESPACE) for line in (1, 2, 3, 4)],
        )

    def test_quoted_whitespace_is_allowed(self) -> None:
        self.assertTrue(lint_env("A=' padded '\nB=\"tab\there\"\n").ok)

    def test_secret_values_are_flagged_without_echoing(self) -> None:
        text = f"AWS={AWS_KEY}\nGH='{GITHUB_TOKEN}'\nKEY=\"{PRIVATE_KEY}\"\nSAFE=hunter2\n"
        report = lint_env(text)
        self.assertEqual(
            [(issue.line, issue.code, issue.key) for issue in report.issues],
            [(1, SECRET_VALUE, "AWS"), (2, SECRET_VALUE, "GH"), (3, SECRET_VALUE, "KEY")],
        )
        self.assertIn("aws-access-key-id", report.issues[0].message)
        self.assertIn("github-token", report.issues[1].message)
        self.assertIn("private-key", report.issues[2].message)
        for issue in report.issues:
            self.assertNotIn(AWS_KEY, issue.message)
            self.assertNotIn(GITHUB_TOKEN, issue.message)

    def test_secret_pattern_boundaries(self) -> None:
        too_short = "AKIA" + "ABCD" * 3 + "ABC"
        lowercase = "akia" + "abcd" * 4
        self.assertTrue(lint_env(f"A={too_short}\nB={lowercase}\n").ok)

    def test_custom_forbidden_patterns_replace_defaults(self) -> None:
        report = lint_env(f"A=hunter2\nB={AWS_KEY}\n", forbidden_patterns={"stand-in": r"hunter\d"})
        self.assertEqual(
            report.issues,
            (EnvIssue(1, SECRET_VALUE, "A", "A value matches forbidden secret pattern stand-in"),),
        )

    def test_empty_forbidden_patterns_disable_secret_check(self) -> None:
        self.assertTrue(lint_env(f"A={AWS_KEY}\n", forbidden_patterns={}).ok)

    def test_multiple_patterns_report_in_name_order(self) -> None:
        report = lint_env("A=hunter2\n", forbidden_patterns={"zeta": "hunter", "alpha": r"\d"})
        self.assertEqual([issue.message.rsplit(" ", 1)[1] for issue in report.issues], ["alpha", "zeta"])

    def test_issues_are_sorted_deterministically(self) -> None:
        text = f"B=x y\nA={AWS_KEY}\nB={AWS_KEY} z\n"
        report = lint_env(text)
        self.assertEqual(
            [(issue.line, issue.code) for issue in report.issues],
            [
                (1, UNQUOTED_WHITESPACE),
                (2, SECRET_VALUE),
                (3, DUPLICATE_KEY),
                (3, SECRET_VALUE),
                (3, UNQUOTED_WHITESPACE),
            ],
        )
        self.assertEqual(report, lint_env(text))

    def test_default_patterns_are_valid_and_named(self) -> None:
        self.assertTrue(DEFAULT_FORBIDDEN_PATTERNS)
        self.assertTrue(lint_env("A=1\n", forbidden_patterns=DEFAULT_FORBIDDEN_PATTERNS).ok)

    def test_rejects_invalid_forbidden_patterns(self) -> None:
        cases = [
            {"": "x"},
            {" ": "x"},
            {3: "x"},
            {"name": ""},
            {"name": 5},
            {"name": "("},
        ]
        for patterns in cases:
            with self.subTest(patterns=patterns), self.assertRaises(EnvLintError):
                lint_env("A=1\n", forbidden_patterns=patterns)

    def test_rejects_non_mapping_patterns(self) -> None:
        for patterns in (["x"], "x", 1):
            with self.subTest(patterns=patterns), self.assertRaises(TypeError):
                lint_env("A=1\n", forbidden_patterns=patterns)

    def test_rejects_bad_text(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(None)
        with self.assertRaises(EnvLintError):
            lint_env("not an assignment\n")


if __name__ == "__main__":
    unittest.main()
