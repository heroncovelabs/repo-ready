import dataclasses
import re
import unittest

from repo_ready.d28b_env_lint_102 import (
    DEFAULT_SECRET_PATTERNS,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    parse_env,
)

# Built from parts so no full credential-shaped literal appears in the source.
FAKE_AWS_KEY = "AKIA" + "ABCD" * 4
FAKE_GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9


def codes(report: EnvLintReport) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in report.issues]


class TestParseEnv(unittest.TestCase):
    def test_basic_assignments_in_file_order(self) -> None:
        text = "B=2\nA=1\nexport C=three\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry("B", "2", 1, False),
                EnvEntry("A", "1", 2, False),
                EnvEntry("C", "three", 3, False),
            ),
        )

    def test_empty_and_comment_only_inputs(self) -> None:
        self.assertEqual(parse_env(""), ())
        self.assertEqual(parse_env("\n  \n# comment\n   # indented comment\n"), ())

    def test_line_numbers_count_skipped_lines(self) -> None:
        entries = parse_env("# header\n\nKEY=value")
        self.assertEqual(entries, (EnvEntry("KEY", "value", 3, False),))

    def test_quoted_values_are_literal(self) -> None:
        entries = parse_env("A=\"hello world\"\nB='x # y'\nC=\"a\\nb\"\nD=\"\"")
        self.assertEqual(
            [(e.key, e.value, e.quoted) for e in entries],
            [("A", "hello world", True), ("B", "x # y", True), ("C", "a\\nb", True), ("D", "", True)],
        )

    def test_quoted_value_with_trailing_comment(self) -> None:
        self.assertEqual(parse_env('A="v"  # note')[0].value, "v")

    def test_unquoted_inline_comment_and_hash_in_value(self) -> None:
        entries = parse_env("A=v # note\nB=v#not-a-comment")
        self.assertEqual([e.value for e in entries], ["v", "v#not-a-comment"])

    def test_empty_value_and_spaces_around_key(self) -> None:
        entries = parse_env("EMPTY=\n  SPACED =x\nURL=a=b=c")
        self.assertEqual(
            [(e.key, e.value) for e in entries], [("EMPTY", ""), ("SPACED", "x"), ("URL", "a=b=c")]
        )

    def test_bom_and_crlf_line_endings(self) -> None:
        entries = parse_env("\N{ZERO WIDTH NO-BREAK SPACE}A=1\r\nB=2\r\n")
        self.assertEqual([(e.key, e.value, e.line) for e in entries], [("A", "1", 1), ("B", "2", 2)])

    def test_key_boundaries(self) -> None:
        entries = parse_env("_=1\na=2\nK9_X=3\nexport_KEY=4")
        self.assertEqual([e.key for e in entries], ["_", "a", "K9_X", "export_KEY"])

    def test_malformed_lines_raise_with_line_number(self) -> None:
        cases = {
            "NO_EQUALS": "line 1: expected KEY=value",
            "=value": "line 1: invalid key name",
            "9KEY=x": "line 1: invalid key name",
            "BAD-KEY=x": "line 1: invalid key name",
            "export =x": "line 1: invalid key name",
            "A=\"open": "line 1: unterminated quoted value",
            "A='open\"": "line 1: unterminated quoted value",
            "A=\"v\"trailing": "line 1: unexpected text after quoted value",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaises(EnvLintError) as ctx:
                parse_env(text)
            self.assertEqual(str(ctx.exception), message)
            self.assertIsInstance(ctx.exception, ValueError)

    def test_reports_first_malformed_line(self) -> None:
        with self.assertRaisesRegex(EnvLintError, r"^line 3: "):
            parse_env("A=1\n\nbroken\nalso broken")

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, b"A=1", ["A=1"], 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_env(bad)  # type: ignore[arg-type]


class TestLintEnv(unittest.TestCase):
    def test_clean_file_is_ok(self) -> None:
        report = lint_env('A=1\nB="two words"\n# comment\n')
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_input_is_ok(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport((), ()))
        self.assertTrue(lint_env("").ok)

    def test_duplicate_keys_reference_first_occurrence(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nexport A=4")
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, "duplicate-key", "A", "A already assigned on line 1"),
                EnvIssue(4, "duplicate-key", "A", "A already assigned on line 1"),
            ),
        )
        self.assertEqual([e.value for e in report.entries], ["1", "2", "3", "4"])

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("key=1\nKEY=2").ok)

    def test_unquoted_whitespace(self) -> None:
        report = lint_env("A=hello world\nB= lead\nC=trail \nD=tab\there\nE=ok # comment")
        self.assertEqual(
            codes(report),
            [(1, "unquoted-whitespace"), (2, "unquoted-whitespace"),
             (3, "unquoted-whitespace"), (4, "unquoted-whitespace")],
        )
        self.assertEqual(report.issues[0].message, "unquoted value of A contains whitespace")

    def test_quoted_whitespace_is_allowed(self) -> None:
        self.assertTrue(lint_env("A=\"hello world\"\nB=' padded '\nC= \"x\"").ok)

    def test_default_secret_patterns(self) -> None:
        values = [
            FAKE_AWS_KEY,
            FAKE_GITHUB_TOKEN,
            "xox" + "b-" + "1234567890-abc",
            "-----BEGIN " + "RSA PRIVATE KEY-----",
        ]
        text = "\n".join(f"K{i}=\"{v}\"" for i, v in enumerate(values))
        report = lint_env(text)
        self.assertEqual(codes(report), [(i + 1, "secret-value") for i in range(len(values))])

    def test_secret_messages_do_not_leak_values(self) -> None:
        report = lint_env(f"AWS_KEY=prefix{FAKE_AWS_KEY}")
        self.assertEqual(
            report.issues, (EnvIssue(1, "secret-value", "AWS_KEY", "value of AWS_KEY looks like a secret"),)
        )
        self.assertNotIn(FAKE_AWS_KEY, repr(report.issues))

    def test_near_miss_values_are_not_secrets(self) -> None:
        self.assertTrue(lint_env("A=AKIA123\nB=hunter2\nC=ghp_short").ok)

    def test_custom_patterns_replace_defaults(self) -> None:
        text = f"A=hunter2\nB={FAKE_AWS_KEY}"
        report = lint_env(text, secret_patterns=["hunter[0-9]", re.compile("^nope$")])
        self.assertEqual(codes(report), [(1, "secret-value")])

    def test_empty_pattern_sequence_disables_secret_check(self) -> None:
        self.assertTrue(lint_env(f"A={FAKE_AWS_KEY}", secret_patterns=()).ok)

    def test_malformed_lines_are_reported_not_raised(self) -> None:
        report = lint_env("A=1\nbroken\nB=\"open\n9X=1")
        self.assertEqual(
            report.issues,
            (
                EnvIssue(2, "malformed", None, "expected KEY=value"),
                EnvIssue(3, "malformed", None, "unterminated quoted value"),
                EnvIssue(4, "malformed", None, "invalid key name"),
            ),
        )
        self.assertEqual([e.key for e in report.entries], ["A"])

    def test_multiple_issues_sorted_by_line_then_code(self) -> None:
        text = f"A=1\nA=x {FAKE_AWS_KEY}\nbad"
        self.assertEqual(
            codes(lint_env(text)),
            [(2, "duplicate-key"), (2, "secret-value"), (2, "unquoted-whitespace"), (3, "malformed")],
        )

    def test_deterministic_results(self) -> None:
        text = f"Z=1\nA=two words\nZ={FAKE_AWS_KEY}\nnope"
        self.assertEqual(lint_env(text), lint_env(text))

    def test_results_are_frozen(self) -> None:
        report = lint_env("A=1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.entries[0].value = "2"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(b"A=1")  # type: ignore[arg-type]

    def test_rejects_invalid_pattern_containers(self) -> None:
        for bad in ("AKIA", b"AKIA", None, {"AKIA"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lint_env("A=1", secret_patterns=bad)  # type: ignore[arg-type]

    def test_rejects_invalid_pattern_items(self) -> None:
        for bad in ([1], [b"x"], [re.compile(b"x")]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lint_env("A=1", secret_patterns=bad)  # type: ignore[arg-type]
        with self.assertRaisesRegex(EnvLintError, r"secret_patterns\[1\] must not be empty"):
            lint_env("A=1", secret_patterns=["x", ""])
        with self.assertRaisesRegex(EnvLintError, r"secret_patterns\[0\] is not a valid regex"):
            lint_env("A=1", secret_patterns=["("])

    def test_default_patterns_are_valid(self) -> None:
        self.assertTrue(all(re.compile(p) for p in DEFAULT_SECRET_PATTERNS))


if __name__ == "__main__":
    unittest.main()
