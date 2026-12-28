import unittest

from repo_ready.d28b_env_lint_132 import (
    DUPLICATE_KEY,
    FORBIDDEN_VALUE,
    MALFORMED_LINE,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    lint_env,
    parse_env,
)

# Built from parts so no realistic credential literal appears in the source.
FAKE_AWS_KEY = "AKIA" + "ABCD" * 4
FAKE_GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
FAKE_PRIVATE_KEY = "-----BEGIN RSA " + "PRIVATE KEY-----"


def codes(text: str, **kwargs) -> list[tuple[int, str, str]]:
    return [(issue.line, issue.code, issue.key) for issue in lint_env(text, **kwargs).issues]


class TestParseEnv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "# comment\nA=1\n\nexport B = two\nC=\"hello world\"\nD='x # y'\nE=\n"
        self.assertEqual(
            parse_env(text),
            [
                EnvEntry("A", "1", 2, False),
                EnvEntry("B", "two", 4, False),
                EnvEntry("C", "hello world", 5, True),
                EnvEntry("D", "x # y", 6, True),
                EnvEntry("E", "", 7, False),
            ],
        )

    def test_empty_and_blank_inputs(self) -> None:
        for text in ("", "\n\n", "   \n# only a comment\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_env(text), [])

    def test_inline_comments_and_crlf(self) -> None:
        text = "A=1 # note\r\nB=\"q\"  # note\r\nC=a#b\r\n"
        self.assertEqual(
            [(e.key, e.value) for e in parse_env(text)],
            [("A", "1"), ("B", "q"), ("C", "a#b")],
        )

    def test_boundary_keys_and_values(self) -> None:
        entries = parse_env("_=x\nK" + "9" * 200 + "=" + "v" * 5000 + "\nQ=\"\"\n")
        self.assertEqual(entries[0].key, "_")
        self.assertEqual(len(entries[1].value), 5000)
        self.assertEqual(entries[2], EnvEntry("Q", "", 3, True))

    def test_rejects_malformed_lines(self) -> None:
        bad = ["NOEQUALS", "=value", "1KEY=x", "BAD-KEY=x", "A B=x", 'A="open', "A='x' trailing", "export"]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(EnvLintError):
                parse_env(text)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(EnvLintError, r"^line 3: "):
            parse_env("A=1\n\nbroken\n")

    def test_rejects_invalid_input_types(self) -> None:
        for value in (None, b"A=1", 3, ["A=1"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_env(value)
        with self.assertRaises(EnvLintError):
            parse_env("A=1\x00")


class TestLintEnv(unittest.TestCase):
    def test_clean_file_is_ok(self) -> None:
        report = lint_env("A=1\nB=\"spaced value\"\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_input(self) -> None:
        report = lint_env("")
        self.assertTrue(report.ok)
        self.assertEqual((report.entries, report.issues), ((), ()))

    def test_duplicate_keys(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertEqual(
            list(report.issues),
            [
                EnvIssue(3, DUPLICATE_KEY, "A", "A already defined on line 1"),
                EnvIssue(4, DUPLICATE_KEY, "A", "A already defined on line 1"),
            ],
        )

    def test_keys_are_case_sensitive(self) -> None:
        self.assertEqual(codes("a=1\nA=1\n"), [])

    def test_unquoted_whitespace(self) -> None:
        self.assertEqual(codes("A=hello world\nB=tab\tsep\nC='ok ok'\nD=x # comment\n"), [
            (1, UNQUOTED_WHITESPACE, "A"),
            (2, UNQUOTED_WHITESPACE, "B"),
        ])

    def test_forbidden_default_patterns(self) -> None:
        text = f"AWS={FAKE_AWS_KEY}\nGH=\"{FAKE_GITHUB_TOKEN}\"\nPEM='{FAKE_PRIVATE_KEY}'\nSAFE=hunter2\n"
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.code, i.key) for i in report.issues],
            [(1, FORBIDDEN_VALUE, "AWS"), (2, FORBIDDEN_VALUE, "GH"), (3, FORBIDDEN_VALUE, "PEM")],
        )
        self.assertIn("aws-access-key-id", report.issues[0].message)
        for issue in report.issues:
            self.assertNotIn(FAKE_AWS_KEY, issue.message)
            self.assertNotIn(FAKE_GITHUB_TOKEN, issue.message)

    def test_custom_patterns_replace_defaults(self) -> None:
        text = f"A=hunter2\nB={FAKE_AWS_KEY}\n"
        self.assertEqual(codes(text, forbidden_patterns={"weak": r"hunter\d"}), [(1, FORBIDDEN_VALUE, "A")])
        self.assertEqual(codes(text, forbidden_patterns={}), [])

    def test_malformed_lines_are_reported_not_raised(self) -> None:
        report = lint_env("A=1\nnope\nB=\"open\n")
        self.assertEqual([(i.line, i.code) for i in report.issues], [(2, MALFORMED_LINE), (3, MALFORMED_LINE)])
        self.assertEqual([e.key for e in report.entries], ["A"])

    def test_deterministic_ordering(self) -> None:
        text = f"A=1\nA=x y\nZ={FAKE_AWS_KEY} tail\nbad\n"
        expected = [
            (2, DUPLICATE_KEY, "A"),
            (2, UNQUOTED_WHITESPACE, "A"),
            (3, FORBIDDEN_VALUE, "Z"),
            (3, UNQUOTED_WHITESPACE, "Z"),
            (4, MALFORMED_LINE, ""),
        ]
        self.assertEqual(codes(text), expected)
        self.assertEqual(lint_env(text), lint_env(text))

    def test_multiple_pattern_matches_sorted_by_name(self) -> None:
        report = lint_env("A=abc\n", forbidden_patterns={"zeta": "a", "alpha": "b"})
        self.assertEqual(
            [i.message for i in report.issues],
            ["A value matches forbidden pattern alpha", "A value matches forbidden pattern zeta"],
        )

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(None)
        with self.assertRaises(TypeError):
            lint_env("A=1", forbidden_patterns=["a"])
        for patterns in ({"": "a"}, {3: "a"}, {"x": ""}, {"x": 5}, {"x": "("}):
            with self.subTest(patterns=patterns), self.assertRaises(EnvLintError):
                lint_env("A=1", forbidden_patterns=patterns)


if __name__ == "__main__":
    unittest.main()
