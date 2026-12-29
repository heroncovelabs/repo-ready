import unittest

from repo_ready.d28b_env_lint_052 import (
    ISSUE_CODES,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    lint_env,
    parse_env,
)

AWS_KEY = "AKIA" + "A" * 16
GH_TOKEN = "ghp_" + "a" * 20
SLACK_TOKEN = "xoxb-" + "1" * 12
SK_TOKEN = "sk-" + "b" * 20
PEM_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"


def codes(text: str) -> list[str]:
    return [issue.code for issue in lint_env(text)]


class TestParseEnv(unittest.TestCase):
    def test_empty_text_gives_no_entries(self) -> None:
        self.assertEqual(parse_env(""), ())

    def test_blank_and_comment_lines_are_skipped(self) -> None:
        self.assertEqual(parse_env("\n   \n# note\n  # indented\n"), ())

    def test_simple_assignment(self) -> None:
        self.assertEqual(parse_env("FOO=bar\n"), (EnvEntry(1, "FOO", "bar", False),))

    def test_export_prefix_and_spaces_around_equals(self) -> None:
        entries = parse_env("export FOO = bar\n")
        self.assertEqual(entries, (EnvEntry(1, "FOO", "bar", False),))

    def test_double_and_single_quotes_are_stripped(self) -> None:
        entries = parse_env("A=\"one two\"\nB='x y'\n")
        self.assertEqual(entries, (EnvEntry(1, "A", "one two", True), EnvEntry(2, "B", "x y", True)))

    def test_quoted_value_allows_trailing_comment(self) -> None:
        self.assertEqual(parse_env('A="v" # c\n'), (EnvEntry(1, "A", "v", True),))

    def test_unquoted_value_drops_inline_comment(self) -> None:
        self.assertEqual(parse_env("A=v # c\n"), (EnvEntry(1, "A", "v", False),))

    def test_hash_inside_unquoted_value_is_kept(self) -> None:
        self.assertEqual(parse_env("A=v#c\n"), (EnvEntry(1, "A", "v#c", False),))

    def test_empty_value(self) -> None:
        self.assertEqual(parse_env("A=\nB=\"\"\n"), (EnvEntry(1, "A", "", False), EnvEntry(2, "B", "", True)))

    def test_entries_keep_file_order_and_line_numbers(self) -> None:
        entries = parse_env("# head\nZ=1\n\nA=2\n")
        self.assertEqual([(e.line, e.key) for e in entries], [(2, "Z"), (4, "A")])

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_env("A=1\r\nB=2\r\n"), (EnvEntry(1, "A", "1", False), EnvEntry(2, "B", "2", False)))

    def test_malformed_lines_are_skipped_by_parse(self) -> None:
        self.assertEqual(parse_env("1BAD=x\nno equals\nC='open\nD=\"a\"junk\nOK=1\n"), (EnvEntry(5, "OK", "1", False),))

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"A=1", 1, ["A=1"], ("A=1",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_env(bad)  # type: ignore[arg-type]

    def test_nul_character_raises_lint_error(self) -> None:
        with self.assertRaises(EnvLintError):
            parse_env("A=1\x00")
        with self.assertRaises(EnvLintError):
            lint_env("A=1\x00")

    def test_non_str_text_to_lint_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(None)  # type: ignore[arg-type]


class TestLintEnv(unittest.TestCase):
    def test_clean_file_has_no_issues(self) -> None:
        self.assertEqual(lint_env("# c\nA=1\nB=\"two words\"\n"), ())

    def test_empty_text_has_no_issues(self) -> None:
        self.assertEqual(lint_env(""), ())

    def test_duplicate_key_reported_on_each_later_occurrence(self) -> None:
        issues = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertEqual([(i.line, i.code, i.key) for i in issues], [(3, "duplicate-key", "A"), (4, "duplicate-key", "A")])

    def test_duplicate_key_is_case_sensitive(self) -> None:
        self.assertEqual(codes("a=1\nA=2\n"), [])

    def test_unquoted_whitespace_flagged(self) -> None:
        issues = lint_env("A=one two\n")
        self.assertEqual([(i.line, i.code, i.key) for i in issues], [(1, "unquoted-whitespace", "A")])

    def test_quoted_whitespace_not_flagged(self) -> None:
        self.assertEqual(codes('A="one two"\n'), [])

    def test_tab_in_unquoted_value_flagged(self) -> None:
        self.assertEqual(codes("A=one\ttwo\n"), ["unquoted-whitespace"])

    def test_secret_prefixes_flagged(self) -> None:
        text = f"A={AWS_KEY}\nB={GH_TOKEN}\nC={SLACK_TOKEN}\nD={SK_TOKEN}\n"
        issues = lint_env(text)
        self.assertEqual([(i.line, i.code, i.key) for i in issues], [
            (1, "secret-value", "A"),
            (2, "secret-value", "B"),
            (3, "secret-value", "C"),
            (4, "secret-value", "D"),
        ])

    def test_quoted_secret_flagged(self) -> None:
        self.assertEqual(codes(f'A="{GH_TOKEN}"\n'), ["secret-value"])

    def test_private_key_header_flagged(self) -> None:
        self.assertEqual(codes(f'KEY="{PEM_HEADER}"\n'), ["secret-value"])

    def test_secret_value_is_not_echoed(self) -> None:
        for issue in lint_env(f"A={GH_TOKEN}\n"):
            self.assertNotIn(GH_TOKEN, issue.message)
            self.assertNotIn("ghp_", issue.message)

    def test_secret_prefix_must_be_at_start(self) -> None:
        self.assertEqual(codes(f"A=x{GH_TOKEN}\n"), [])

    def test_malformed_line_reported_without_key(self) -> None:
        issues = lint_env("ok=1\nnot valid\n")
        self.assertEqual([(i.line, i.code, i.key) for i in issues], [(2, "malformed", None)])

    def test_unterminated_quote_is_malformed(self) -> None:
        self.assertEqual(codes("A=\"open\n"), ["malformed"])

    def test_text_after_closing_quote_is_malformed(self) -> None:
        self.assertEqual(codes('A="x" y\n'), ["malformed"])

    def test_issues_sorted_by_line_then_code_then_key(self) -> None:
        text = f"B=x y\nA={AWS_KEY}\nA=2\n"
        self.assertEqual(
            [(i.line, i.code, i.key) for i in lint_env(text)],
            [(1, "unquoted-whitespace", "B"), (2, "secret-value", "A"), (3, "duplicate-key", "A")],
        )

    def test_lint_is_deterministic(self) -> None:
        text = "A=1\nA=2\nB=x y\nC=" + GH_TOKEN + "\n"
        self.assertEqual(lint_env(text), lint_env(text))

    def test_issue_codes_are_documented(self) -> None:
        self.assertEqual(ISSUE_CODES, ("malformed", "duplicate-key", "unquoted-whitespace", "secret-value"))


class TestRecordValidation(unittest.TestCase):
    def test_entry_rejects_bad_line(self) -> None:
        for bad in (0, -1, True, "1", 1.0):
            with self.subTest(bad=bad), self.assertRaises(EnvLintError):
                EnvEntry(bad, "A", "v", False)  # type: ignore[arg-type]

    def test_entry_rejects_bad_key(self) -> None:
        for bad in ("", "1A", "A-B", None, 3):
            with self.subTest(bad=bad), self.assertRaises(EnvLintError):
                EnvEntry(1, bad, "v", False)  # type: ignore[arg-type]

    def test_entry_rejects_bad_value_and_quoted(self) -> None:
        with self.assertRaises(EnvLintError):
            EnvEntry(1, "A", None, False)  # type: ignore[arg-type]
        with self.assertRaises(EnvLintError):
            EnvEntry(1, "A", "v", 0)  # type: ignore[arg-type]

    def test_issue_rejects_unknown_code(self) -> None:
        with self.assertRaises(EnvLintError):
            EnvIssue(1, "nope", None, "m")

    def test_issue_rejects_bad_fields(self) -> None:
        with self.assertRaises(EnvLintError):
            EnvIssue(0, "malformed", None, "m")
        with self.assertRaises(EnvLintError):
            EnvIssue(1, "malformed", 5, "m")  # type: ignore[arg-type]
        with self.assertRaises(EnvLintError):
            EnvIssue(1, "malformed", None, None)  # type: ignore[arg-type]

    def test_issue_accepts_none_key(self) -> None:
        self.assertEqual(EnvIssue(1, "malformed", None, "m").key, None)


if __name__ == "__main__":
    unittest.main()
