import dataclasses
import unittest

from repo_ready.d28b_env_lint_002 import (
    DEFAULT_SECRET_PATTERNS,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    parse_env,
)

AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890-abcdef"


def codes(report: EnvLintReport) -> list[tuple[int, str, str]]:
    return [(issue.line, issue.code, issue.key) for issue in report.issues]


class TestParse(unittest.TestCase):
    def test_empty_and_blank_inputs(self) -> None:
        self.assertEqual(parse_env(""), ())
        self.assertEqual(parse_env("\n  \n\t\n"), ())
        self.assertEqual(parse_env("# only a comment\n   # indented\n"), ())

    def test_simple_assignments_in_file_order(self) -> None:
        entries = parse_env("B=2\n\n# note\nA=1\n")
        self.assertEqual(
            entries,
            (
                EnvEntry("B", "2", 1, False, "2"),
                EnvEntry("A", "1", 4, False, "1"),
            ),
        )

    def test_quoted_values(self) -> None:
        entries = parse_env("A=\"hello world\"\nB='x # y'\nC=\"\"\nD= 'pad' \n")
        self.assertEqual(
            [(e.key, e.value, e.quoted) for e in entries],
            [("A", "hello world", True), ("B", "x # y", True), ("C", "", True), ("D", "pad", True)],
        )

    def test_empty_value_and_equals_in_value(self) -> None:
        entries = parse_env("EMPTY=\nURL=postgres://h/db?a=b\n")
        self.assertEqual([(e.key, e.value) for e in entries], [("EMPTY", ""), ("URL", "postgres://h/db?a=b")])

    def test_export_prefix_and_key_whitespace(self) -> None:
        entries = parse_env("export  NAME=x\n  INDENT =y\nexport=z\n")
        self.assertEqual([e.key for e in entries], ["NAME", "INDENT", "export"])

    def test_crlf_line_endings(self) -> None:
        entries = parse_env("A=1\r\nB=2\r\n")
        self.assertEqual([(e.key, e.value, e.line) for e in entries], [("A", "1", 1), ("B", "2", 2)])

    def test_entries_are_frozen(self) -> None:
        entry = parse_env("A=1")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, message: str) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env(text)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_missing_equals(self) -> None:
        self.assert_error("A=1\nJUSTAKEY\n", "line 2: expected KEY=value")

    def test_invalid_keys(self) -> None:
        for text in ("=value", "1A=x", "MY-KEY=x", "A B=x", "export A B=x"):
            with self.subTest(text=text):
                self.assert_error(text, "line 1: invalid key")

    def test_malformed_quotes(self) -> None:
        for text in ('A="open', "A='", "A='mixed\"", 'A="a"b"', 'A="x" trailing'):
            with self.subTest(text=text):
                self.assert_error(text, "line 1: unterminated or malformed quoted value")

    def test_error_does_not_leak_value(self) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env('TOKEN="hunter2')
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_input(self) -> None:
        for bad in (None, b"A=1", ["A=1"], 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_env(bad)  # type: ignore[arg-type]


class TestLint(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("A=1\nB=\"two words\"\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_input(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport((), ()))

    def test_duplicate_keys(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertFalse(report.ok)
        self.assertEqual(codes(report), [(3, "duplicate-key", "A"), (4, "duplicate-key", "A")])
        self.assertEqual(report.issues[1].message, "A is already defined on line 1")

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("a=1\nA=1\n").ok)

    def test_unquoted_whitespace(self) -> None:
        report = lint_env("A=two words\nB= lead\nC=trail \nD=tab\there\nE=ok\nF=\n")
        self.assertEqual(
            codes(report),
            [
                (1, "unquoted-whitespace", "A"),
                (2, "unquoted-whitespace", "B"),
                (3, "unquoted-whitespace", "C"),
                (4, "unquoted-whitespace", "D"),
            ],
        )

    def test_inline_comment_counts_as_whitespace(self) -> None:
        self.assertEqual(codes(lint_env("A=1 # note")), [(1, "unquoted-whitespace", "A")])

    def test_quoted_whitespace_is_allowed(self) -> None:
        self.assertTrue(lint_env("A=\" spaced \"\nB='a b'\nC= \"x\"\n").ok)

    def test_default_secret_patterns(self) -> None:
        text = f"AWS={AWS_KEY}\nGH=\"{GITHUB_TOKEN}\"\nSLACK={SLACK_TOKEN}\nSAFE=hunter2\n"
        report = lint_env(text)
        self.assertEqual(
            codes(report),
            [(1, "secret-value", "AWS"), (2, "secret-value", "GH"), (3, "secret-value", "SLACK")],
        )
        self.assertEqual(report.issues[0].message, "AWS looks like a secret (aws-access-key-id)")

    def test_secret_messages_do_not_leak_values(self) -> None:
        report = lint_env(f"AWS={AWS_KEY}\n")
        self.assertNotIn(AWS_KEY, repr(report.issues))

    def test_secret_boundaries(self) -> None:
        too_short = "AKIA" + "ABC" * 5
        too_long_word = AWS_KEY + "X"
        self.assertTrue(lint_env(f"A={too_short}\nB={too_long_word}\n").ok)

    def test_custom_patterns_and_sorted_rule_names(self) -> None:
        report = lint_env("PW=hunter2\n", {"zeta": r"hunter\d", "alpha": r"^hun"})
        self.assertEqual(report.issues, (EnvIssue(1, "secret-value", "PW", "PW looks like a secret (alpha, zeta)"),))

    def test_empty_patterns_disable_secret_check(self) -> None:
        self.assertTrue(lint_env(f"AWS={AWS_KEY}\n", {}).ok)

    def test_issue_ordering_by_line_then_code(self) -> None:
        text = f"K={AWS_KEY} x\nA=1\nK=2\n"
        report = lint_env(text)
        self.assertEqual(
            codes(report),
            [
                (1, "unquoted-whitespace", "K"),
                (1, "secret-value", "K"),
                (3, "duplicate-key", "K"),
            ],
        )

    def test_all_issue_kinds_on_one_line(self) -> None:
        report = lint_env(f"K=1\nK={AWS_KEY} \n")
        self.assertEqual(
            [issue.code for issue in report.issues],
            ["duplicate-key", "unquoted-whitespace", "secret-value"],
        )

    def test_deterministic(self) -> None:
        text = f"B=x y\nA={AWS_KEY}\nB=1\n"
        self.assertEqual(lint_env(text), lint_env(text))

    def test_report_is_frozen(self) -> None:
        report = lint_env("")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]

    def test_defaults_are_used_when_none(self) -> None:
        self.assertEqual(lint_env(f"A={AWS_KEY}", None), lint_env(f"A={AWS_KEY}", DEFAULT_SECRET_PATTERNS))


class TestLintErrors(unittest.TestCase):
    def test_parse_errors_propagate(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env("NOPE\n")

    def test_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(None)  # type: ignore[arg-type]

    def test_patterns_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            lint_env("A=1", [("rule", "x")])  # type: ignore[arg-type]

    def test_invalid_pattern_entries(self) -> None:
        cases = [
            ({"": "x"}, "secret pattern names must be non-empty strings"),
            ({1: "x"}, "secret pattern names must be non-empty strings"),
            ({"rule": ""}, "secret pattern 'rule' must be a non-empty regex string"),
            ({"rule": 5}, "secret pattern 'rule' must be a non-empty regex string"),
            ({"rule": "("}, "secret pattern 'rule' is not a valid regex"),
        ]
        for patterns, message in cases:
            with self.subTest(patterns=patterns):
                with self.assertRaises(EnvLintError) as ctx:
                    lint_env("A=1", patterns)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


if __name__ == "__main__":
    unittest.main()
