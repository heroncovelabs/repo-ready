import dataclasses
import re
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28b_env_lint_122 import (
    DUPLICATE_KEY,
    FORBIDDEN_VALUE,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    lint_env_file,
    parse_env,
)

# Built from parts so no realistic credential literal appears in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
PRIVATE_KEY = "-----BEGIN RSA " + "PRIVATE KEY-----"


class TestParse(unittest.TestCase):
    def test_empty_and_comment_only_input(self) -> None:
        self.assertEqual(parse_env(""), ())
        self.assertEqual(parse_env("\n  \n# comment\n   # indented\n"), ())

    def test_basic_assignments(self) -> None:
        text = "A=1\nexport B=two\n_C=\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry(1, "A", "1", False),
                EnvEntry(2, "B", "two", False),
                EnvEntry(3, "_C", "", False),
            ),
        )

    def test_quoted_values(self) -> None:
        text = "A=\"hello world\"\nB='x # y'\nC=\"\"\nD=\"v\"  # trailing\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry(1, "A", "hello world", True),
                EnvEntry(2, "B", "x # y", True),
                EnvEntry(3, "C", "", True),
                EnvEntry(4, "D", "v", True),
            ),
        )

    def test_inline_comments_on_unquoted_values(self) -> None:
        entries = parse_env("A=value # note\nB=#only comment\nC=a#b\n")
        self.assertEqual([e.value for e in entries], ["value", "", "a#b"])

    def test_line_numbers_skip_blank_lines_and_crlf(self) -> None:
        entries = parse_env("\r\n# c\r\nA=1\r\n\r\nB=2\r\n")
        self.assertEqual([(e.line, e.key, e.value) for e in entries], [(3, "A", "1"), (5, "B", "2")])

    def test_surrounding_whitespace_is_stripped(self) -> None:
        self.assertEqual(parse_env("   KEY=v   \n"), (EnvEntry(1, "KEY", "v", False),))

    def test_malformed_lines(self) -> None:
        cases = {
            "no equals": "JUST_TEXT",
            "space before equals": "A =1",
            "digit start": "1A=x",
            "bad character": "A-B=x",
            "empty key": "=x",
            "export only": "export",
        }
        for label, line in cases.items():
            with self.subTest(label), self.assertRaises(EnvLintError) as ctx:
                parse_env(f"OK=1\n{line}\n")
            self.assertEqual(str(ctx.exception), "line 2: expected KEY=value")

    def test_unterminated_quote(self) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env("A=\"open\n")
        self.assertEqual(str(ctx.exception), "line 1: unterminated quoted value")

    def test_text_after_closing_quote(self) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env("A='x'y\n")
        self.assertEqual(str(ctx.exception), "line 1: unexpected text after closing quote")

    def test_errors_do_not_echo_content(self) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env("hunter2 is the password\n")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, b"A=1", 3, ["A=1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_env(bad)  # type: ignore[arg-type]

    def test_entries_are_frozen(self) -> None:
        entry = parse_env("A=1")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]


class TestLint(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("A=1\nB=\"two words\"\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_input_is_clean(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport((), ()))

    def test_duplicate_keys(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, "A", DUPLICATE_KEY, "duplicate key A (first defined on line 1)"),
                EnvIssue(4, "A", DUPLICATE_KEY, "duplicate key A (first defined on line 1)"),
            ),
        )

    def test_export_prefix_counts_as_same_key(self) -> None:
        report = lint_env("A=1\nexport A=1\n")
        self.assertEqual([i.code for i in report.issues], [DUPLICATE_KEY])

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("a=1\nA=1\n").ok)

    def test_unquoted_whitespace(self) -> None:
        report = lint_env("A=two words\nB=\"ok words\"\nC=tab\there\nD=fine # comment\n")
        self.assertEqual(
            report.issues,
            (
                EnvIssue(1, "A", UNQUOTED_WHITESPACE, "value of A contains whitespace and must be quoted"),
                EnvIssue(3, "C", UNQUOTED_WHITESPACE, "value of C contains whitespace and must be quoted"),
            ),
        )

    def test_leading_space_after_equals_is_flagged(self) -> None:
        report = lint_env("A= value\n")
        self.assertEqual([i.code for i in report.issues], [UNQUOTED_WHITESPACE])

    def test_forbidden_values(self) -> None:
        text = f"AWS={AWS_KEY}\nGH='{GITHUB_TOKEN}'\nPEM=\"{PRIVATE_KEY}\"\nSAFE=hunter2\n"
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.key, i.code, i.message) for i in report.issues],
            [
                (1, "AWS", FORBIDDEN_VALUE, "value of AWS looks like a secret (aws-access-key-id)"),
                (2, "GH", FORBIDDEN_VALUE, "value of GH looks like a secret (github-token)"),
                (3, "PEM", FORBIDDEN_VALUE, "value of PEM looks like a secret (private-key)"),
            ],
        )

    def test_secret_values_are_never_echoed(self) -> None:
        report = lint_env(f"AWS={AWS_KEY}\nAWS={AWS_KEY}\n")
        self.assertEqual(len(report.issues), 3)
        for issue in report.issues:
            self.assertNotIn(AWS_KEY, issue.message)

    def test_near_miss_secrets_are_not_flagged(self) -> None:
        text = "A=AKIA" + "ABC" + "\nB=ghp_short\nC='-----BEGIN PUBLIC KEY-----'\n"
        self.assertTrue(lint_env(text).ok)

    def test_custom_secret_patterns(self) -> None:
        patterns = {"hunter": re.compile(r"hunter\d")}
        report = lint_env(f"A=hunter2\nB={AWS_KEY}\n", secret_patterns=patterns)
        self.assertEqual(
            report.issues,
            (EnvIssue(1, "A", FORBIDDEN_VALUE, "value of A looks like a secret (hunter)"),),
        )
        self.assertTrue(lint_env(f"B={AWS_KEY}\n", secret_patterns={}).ok)

    def test_multiple_issues_ordered_by_line_then_code(self) -> None:
        patterns = {"z": re.compile("x"), "a": re.compile("x")}
        report = lint_env("K=x\nK=x y\n", secret_patterns=patterns)
        self.assertEqual(
            [(i.line, i.code, i.message.rsplit(" ", 1)[-1]) for i in report.issues],
            [
                (1, FORBIDDEN_VALUE, "(a)"),
                (1, FORBIDDEN_VALUE, "(z)"),
                (2, DUPLICATE_KEY, "1)"),
                (2, FORBIDDEN_VALUE, "(a)"),
                (2, FORBIDDEN_VALUE, "(z)"),
                (2, UNQUOTED_WHITESPACE, "quoted"),
            ],
        )

    def test_deterministic_results(self) -> None:
        text = f"B=1\nA=a b\nB={AWS_KEY}\n"
        self.assertEqual(lint_env(text), lint_env(text))

    def test_invalid_secret_patterns(self) -> None:
        with self.assertRaises(TypeError):
            lint_env("A=1", secret_patterns=[re.compile("x")])  # type: ignore[arg-type]
        bad_mappings = [
            {"": re.compile("x")},
            {1: re.compile("x")},
            {"name": "x"},
            {"name": re.compile(b"x")},
        ]
        for bad in bad_mappings:
            with self.subTest(bad=bad), self.assertRaises(EnvLintError):
                lint_env("A=1", secret_patterns=bad)  # type: ignore[arg-type]

    def test_malformed_input_propagates(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env("not an assignment")

    def test_report_is_frozen(self) -> None:
        report = lint_env("")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.issues = ()  # type: ignore[misc]


class TestLintFile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_reads_file(self) -> None:
        path = self.root / ".env"
        path.write_text("A=1\nA=2\n", encoding="utf-8")
        report = lint_env_file(path)
        self.assertEqual([i.code for i in report.issues], [DUPLICATE_KEY])

    def test_rejects_string_path(self) -> None:
        with self.assertRaises(TypeError):
            lint_env_file(str(self.root / ".env"))  # type: ignore[arg-type]

    def test_unreadable_files(self) -> None:
        bad_utf8 = self.root / "bad.env"
        bad_utf8.write_bytes(b"A=\xff\n")
        for path in (self.root / "missing.env", self.root, bad_utf8):
            with self.subTest(path=path), self.assertRaises(EnvLintError) as ctx:
                lint_env_file(path)
            self.assertEqual(str(ctx.exception), f"{path} is not a readable UTF-8 file")


if __name__ == "__main__":
    unittest.main()
