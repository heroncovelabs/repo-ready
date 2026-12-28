import dataclasses
import unittest

from repo_ready.d28b_env_lint_082 import (
    EnvEntry,
    EnvFinding,
    EnvLintError,
    EnvLintReport,
    lint_env,
    parse_env,
)

# Credential-shaped values are assembled from parts so no literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
SLACK_TOKEN = "xoxb" + "-" + "1234567890-abc"
PRIVATE_KEY = "-----BEGIN RSA " + "PRIVATE KEY-----"
DB_URL = "postgres://admin:" + "hunter2" + "@db.local/app"


def rules(text: str) -> list[tuple[int, str, str]]:
    return [(f.line, f.key, f.rule) for f in lint_env(text).findings]


class TestParse(unittest.TestCase):
    def test_basic_assignments(self) -> None:
        self.assertEqual(
            parse_env("A=1\nB_2=two\n_C=\n"),
            (
                EnvEntry("A", "1", 1, False),
                EnvEntry("B_2", "two", 2, False),
                EnvEntry("_C", "", 3, False),
            ),
        )

    def test_empty_and_comment_only_input(self) -> None:
        self.assertEqual(parse_env(""), ())
        self.assertEqual(parse_env("\n   \n# just a comment\n  # indented\n"), ())

    def test_line_numbers_skip_blank_and_comment_lines(self) -> None:
        entries = parse_env("# header\n\nA=1\n\n# note\nB=2")
        self.assertEqual([(e.key, e.line) for e in entries], [("A", 3), ("B", 6)])

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_env("A=1\r\nB=2\r\n"), (EnvEntry("A", "1", 1, False), EnvEntry("B", "2", 2, False)))

    def test_quoted_values(self) -> None:
        entries = parse_env("A=\"hello world\"\nB='x = y'\nC=\"\"\nD=\"a # b\"")
        self.assertEqual(
            [(e.value, e.quoted) for e in entries],
            [("hello world", True), ("x = y", True), ("", True), ("a # b", True)],
        )

    def test_whitespace_around_equals_and_value_is_trimmed(self) -> None:
        self.assertEqual(parse_env("  KEY =   value  "), (EnvEntry("KEY", "value", 1, False),))

    def test_export_prefix(self) -> None:
        self.assertEqual(parse_env("export TOKEN=abc"), (EnvEntry("TOKEN", "abc", 1, False),))

    def test_key_named_export_is_still_a_key(self) -> None:
        self.assertEqual(parse_env("export=1"), (EnvEntry("export", "1", 1, False),))

    def test_inline_comments(self) -> None:
        entries = parse_env("A=1 # one\nB='two'   # two\nC=#empty\nD=a#b")
        self.assertEqual([e.value for e in entries], ["1", "two", "", "a#b"])

    def test_value_may_contain_equals(self) -> None:
        self.assertEqual(parse_env("URL=a=b=c")[0].value, "a=b=c")

    def test_entries_are_frozen(self) -> None:
        entry = parse_env("A=1")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_malformed(self, text: str, line: int, reason: str) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env(text)
        self.assertEqual((ctx.exception.line, ctx.exception.reason), (line, reason))
        self.assertEqual(str(ctx.exception), f"line {line}: {reason}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_missing_equals(self) -> None:
        self.assert_malformed("A=1\nJUSTAKEY", 2, "missing '='")

    def test_invalid_keys(self) -> None:
        self.assert_malformed("=value", 1, "invalid key ''")
        self.assert_malformed("1A=x", 1, "invalid key '1A'")
        self.assert_malformed("MY-KEY=x", 1, "invalid key 'MY-KEY'")
        self.assert_malformed("MY KEY=x", 1, "invalid key 'MY KEY'")

    def test_unterminated_quotes(self) -> None:
        self.assert_malformed('A="open', 1, 'unterminated " quote')
        self.assert_malformed("A='open", 1, "unterminated ' quote")

    def test_text_after_closing_quote(self) -> None:
        self.assert_malformed('A="x"y', 1, "unexpected text after closing quote")
        self.assert_malformed('A="x"#c', 1, "unexpected text after closing quote")

    def test_nul_character(self) -> None:
        self.assert_malformed("A=1\nB=\x00", 2, "NUL character")

    def test_non_string_input(self) -> None:
        for bad in (None, b"A=1", ["A=1"], 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_env(bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lint_env(b"A=1")  # type: ignore[arg-type]


class TestLint(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("A=1\nB='two words'\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_input(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport((), ()))
        self.assertTrue(lint_env("").ok)

    def test_duplicate_keys_flag_each_repeat(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nexport A=4")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.findings,
            (
                EnvFinding(3, "A", "duplicate-key", "A already assigned on line 1"),
                EnvFinding(4, "A", "duplicate-key", "A already assigned on line 1"),
            ),
        )

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("key=1\nKEY=2").ok)

    def test_unquoted_whitespace(self) -> None:
        self.assertEqual(rules("A=hello world\nB=tab\there\nC=\"ok fine\"\nD=x # c"), [
            (1, "A", "unquoted-whitespace"),
            (2, "B", "unquoted-whitespace"),
        ])

    def test_secret_values(self) -> None:
        text = "\n".join(
            [
                f"AWS={AWS_KEY}",
                f"GH='{GITHUB_TOKEN}'",
                f"SLACK={SLACK_TOKEN}",
                f'KEY="{PRIVATE_KEY}"',
                f"DATABASE_URL={DB_URL}",
            ]
        )
        findings = lint_env(text).findings
        self.assertEqual([(f.line, f.rule) for f in findings], [(n, "secret-value") for n in range(1, 6)])
        self.assertEqual(
            [f.message for f in findings],
            [
                "AWS holds a secret-like value (AWS access key id)",
                "GH holds a secret-like value (GitHub token)",
                "SLACK holds a secret-like value (Slack token)",
                "KEY holds a secret-like value (private key)",
                "DATABASE_URL holds a secret-like value (URL with embedded password)",
            ],
        )

    def test_secret_values_are_never_echoed(self) -> None:
        for value in (AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN, DB_URL):
            with self.subTest(value=value):
                (finding,) = lint_env(f"X={value}").findings
                self.assertNotIn(value, finding.message)

    def test_secret_boundaries(self) -> None:
        self.assertTrue(lint_env("A=" + "AKIA" + "ABC" * 5).ok)  # 15 chars after prefix
        self.assertFalse(lint_env("A=" + "AKIA" + "Z" * 16).ok)
        self.assertTrue(lint_env("A=" + "ghp_" + "a" * 35).ok)
        self.assertFalse(lint_env("A=" + "ghp_" + "a" * 36).ok)
        self.assertTrue(lint_env("URL=https://db.local/app\nPLAIN=hunter2").ok)

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = f"A=1\nA={AWS_KEY} x\nB=c d"
        self.assertEqual(rules(text), [
            (2, "A", "duplicate-key"),
            (2, "A", "secret-value"),
            (2, "A", "unquoted-whitespace"),
            (3, "B", "unquoted-whitespace"),
        ])

    def test_malformed_input_raises(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env("A=1\nnot an assignment")

    def test_deterministic(self) -> None:
        text = f"B=1\nA=x y\nB={AWS_KEY}\n"
        self.assertEqual(lint_env(text), lint_env(text))
        self.assertEqual(lint_env(text).entries, parse_env(text))


if __name__ == "__main__":
    unittest.main()
