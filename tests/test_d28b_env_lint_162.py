import dataclasses
import unittest

from repo_ready.d28b_env_lint_162 import (
    EnvEntry,
    EnvFinding,
    EnvLintError,
    EnvLintReport,
    lint_env,
    parse_env,
)

# Credential-shaped values are assembled from parts so no full literal appears in source.
AWS_KEY_ID = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890-abc"
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"


def codes(text: str) -> list[tuple[int, str, str]]:
    return [(f.line, f.key, f.code) for f in lint_env(text).findings]


class TestParse(unittest.TestCase):
    def test_basic_assignments(self) -> None:
        self.assertEqual(
            parse_env("A=1\nB=two\n"),
            (EnvEntry("A", "1", 1, False), EnvEntry("B", "two", 2, False)),
        )

    def test_empty_and_comment_only_inputs(self) -> None:
        self.assertEqual(parse_env(""), ())
        self.assertEqual(parse_env("\n\n   \n# only a comment\n  # indented\n"), ())

    def test_line_numbers_count_skipped_lines(self) -> None:
        self.assertEqual(parse_env("# header\n\nKEY=v")[0].line, 3)

    def test_export_prefix_and_spaces_around_key(self) -> None:
        self.assertEqual(parse_env("export  NAME=x\n  OTHER =y"), (
            EnvEntry("NAME", "x", 1, False),
            EnvEntry("OTHER", "y", 2, False),
        ))

    def test_empty_values(self) -> None:
        self.assertEqual(
            parse_env("A=\nB=''\nC=\"\"\nD=   # note"),
            (
                EnvEntry("A", "", 1, False),
                EnvEntry("B", "", 2, True),
                EnvEntry("C", "", 3, True),
                EnvEntry("D", "", 4, False),
            ),
        )

    def test_quoted_values(self) -> None:
        entries = parse_env(
            "S='a b # not comment'\n"
            'D="x \\"y\\" \\\\ z\\n"\n'
            "L='no \\n escapes'\n"
            'C="v"   # trailing comment\n'
            'P= "padded"\n'
        )
        self.assertEqual(
            [(e.key, e.value, e.quoted) for e in entries],
            [
                ("S", "a b # not comment", True),
                ("D", 'x "y" \\ z\n', True),
                ("L", "no \\n escapes", True),
                ("C", "v", True),
                ("P", "padded", True),
            ],
        )

    def test_unquoted_inline_comment_and_hash_in_value(self) -> None:
        entries = parse_env("A=value # comment\nB=abc#def\nC=x=y")
        self.assertEqual([e.value for e in entries], ["value", "abc#def", "x=y"])

    def test_crlf_and_bom(self) -> None:
        self.assertEqual(
            parse_env("\N{BYTE ORDER MARK}A=1\r\nB=2\r\n"),
            (EnvEntry("A", "1", 1, False), EnvEntry("B", "2", 2, False)),
        )

    def test_single_character_key_and_underscore_key(self) -> None:
        self.assertEqual([e.key for e in parse_env("a=1\n_=2\n_K9=3")], ["a", "_", "_K9"])

    def test_entries_are_frozen(self) -> None:
        entry = parse_env("A=1")[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, reason: str) -> None:
        with self.assertRaises(EnvLintError) as ctx:
            parse_env(text)
        self.assertEqual((ctx.exception.line, ctx.exception.reason), (line, reason))
        self.assertEqual(str(ctx.exception), f"line {line}: {reason}")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_missing_separator(self) -> None:
        self.assert_error("A=1\nJUSTAKEY", 2, "expected KEY=VALUE")

    def test_invalid_keys(self) -> None:
        self.assert_error("1ABC=x", 1, "invalid key '1ABC'")
        self.assert_error("MY-KEY=x", 1, "invalid key 'MY-KEY'")
        self.assert_error("=x", 1, "invalid key ''")
        self.assert_error("MY KEY=x", 1, "invalid key 'MY KEY'")

    def test_unterminated_quotes(self) -> None:
        self.assert_error("A='open", 1, "unterminated quoted value")
        self.assert_error('A="ends with escape\\"', 1, "unterminated quoted value")

    def test_text_after_closing_quote(self) -> None:
        self.assert_error('A="x" y', 1, "unexpected text after closing quote")

    def test_non_string_input(self) -> None:
        for bad in (None, b"A=1", 42, ["A=1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_env(bad)  # type: ignore[arg-type]
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lint_env(bad)  # type: ignore[arg-type]

    def test_lint_propagates_parse_errors(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env("A=1\nbroken")


class TestLint(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("# app\nexport HOST=localhost\nPORT=8080\nGREETING='hello world'\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.entries), 3)

    def test_empty_input(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport((), ()))
        self.assertTrue(lint_env("").ok)

    def test_duplicate_keys_flag_each_repeat(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.findings,
            (
                EnvFinding(3, "A", "duplicate-key", "A already set on line 1"),
                EnvFinding(4, "A", "duplicate-key", "A already set on line 1"),
            ),
        )

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("key=1\nKEY=2").ok)

    def test_export_does_not_hide_duplicates(self) -> None:
        self.assertEqual(codes("A=1\nexport A=2"), [(2, "A", "duplicate-key")])

    def test_unquoted_whitespace(self) -> None:
        self.assertEqual(
            codes("A=hello world\nB= leading\nC=tab\there\nD='quoted ok'\nE=fine # comment\nF=   "),
            [
                (1, "A", "unquoted-whitespace"),
                (2, "B", "unquoted-whitespace"),
                (3, "C", "unquoted-whitespace"),
            ],
        )

    def test_secret_values(self) -> None:
        text = "\n".join(
            [
                f"AWS={AWS_KEY_ID}",
                f"GH='{GITHUB_TOKEN}'",
                f'SLACK="{SLACK_TOKEN}"',
                f'KEY="{PRIVATE_KEY_HEADER}\\nabc"',
                "PASSWORD=hunter2",
            ]
        )
        report = lint_env(text)
        self.assertEqual(
            [(f.line, f.code, f.message) for f in report.findings],
            [
                (1, "secret-value", "AWS looks like an AWS access key id"),
                (2, "secret-value", "GH looks like a GitHub token"),
                (3, "secret-value", "SLACK looks like a Slack token"),
                (4, "secret-value", "KEY looks like a private key"),
            ],
        )

    def test_secret_embedded_in_longer_value(self) -> None:
        self.assertEqual(codes(f"URL=https://host/?k={AWS_KEY_ID}"), [(1, "URL", "secret-value")])

    def test_near_miss_secret_shapes_are_not_flagged(self) -> None:
        text = "\n".join(["A=AKIA" + "ABCD" * 3, "B=ghp_short", "C=xoxb-123", "D='-----BEGIN PUBLIC KEY-----'"])
        self.assertTrue(lint_env(text).ok)

    def test_findings_never_contain_values(self) -> None:
        report = lint_env(f"A={AWS_KEY_ID}\nA={GITHUB_TOKEN}\nB=hunter2 spaced")
        for finding in report.findings:
            for value in (AWS_KEY_ID, GITHUB_TOKEN, "hunter2"):
                self.assertNotIn(value, finding.message)

    def test_findings_sorted_by_line_then_code(self) -> None:
        text = f"B=x\nA=1\nB={AWS_KEY_ID} y"
        self.assertEqual(
            codes(text),
            [
                (3, "B", "duplicate-key"),
                (3, "B", "secret-value"),
                (3, "B", "unquoted-whitespace"),
            ],
        )

    def test_deterministic(self) -> None:
        text = f"A=1\nA= 2\nS={AWS_KEY_ID}\n"
        self.assertEqual(lint_env(text), lint_env(text))

    def test_report_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            lint_env("").findings = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
