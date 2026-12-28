import dataclasses
import unittest

from repo_ready.d28b_env_lint_142 import (
    ISSUE_CODES,
    EnvEntry,
    EnvLintIssue,
    EnvLintReport,
    lint_env,
)

# Secret-shaped values are assembled at run time so no credential literal appears in this file.
AWS_KEY = "AKIA" + "A" * 16
GITHUB_TOKEN = "ghp_" + "a" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
PRIVATE_KEY_HEADER = "-----BEGIN " + "RSA " + "PRIVATE KEY-----"


def codes(report: EnvLintReport) -> list[str]:
    return [issue.code for issue in report.issues]


class TestHappyPath(unittest.TestCase):
    def test_simple_assignments_are_parsed_in_order(self) -> None:
        report = lint_env("A=1\nB=two\n")
        self.assertEqual(
            report.entries,
            (EnvEntry("A", "1", 1, False), EnvEntry("B", "two", 2, False)),
        )
        self.assertEqual(report.issues, ())
        self.assertTrue(report.ok)

    def test_quoted_values_are_unwrapped(self) -> None:
        report = lint_env("A=\"hello world\"\nB='x y'\n")
        self.assertEqual([e.value for e in report.entries], ["hello world", "x y"])
        self.assertTrue(all(e.quoted for e in report.entries))
        self.assertEqual(report.issues, ())

    def test_export_prefix_is_accepted(self) -> None:
        report = lint_env("export TOKEN_TTL=3600\n")
        self.assertEqual(report.entries, (EnvEntry("TOKEN_TTL", "3600", 1, False),))

    def test_trailing_comment_is_dropped_from_unquoted_value(self) -> None:
        report = lint_env("A=value # note\nB=plain#not-a-comment\n")
        self.assertEqual([e.value for e in report.entries], ["value", "plain#not-a-comment"])
        self.assertEqual(report.issues, ())

    def test_comment_after_closing_quote_is_allowed(self) -> None:
        report = lint_env("A=\"v\"  # note\n")
        self.assertEqual(report.entries[0].value, "v")
        self.assertTrue(report.ok)

    def test_crlf_line_endings(self) -> None:
        report = lint_env("A=1\r\nB=2\r\n")
        self.assertEqual([(e.key, e.line) for e in report.entries], [("A", 1), ("B", 2)])


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_text_gives_empty_clean_report(self) -> None:
        report = lint_env("")
        self.assertEqual(report, EnvLintReport((), ()))
        self.assertTrue(report.ok)

    def test_only_blank_lines_and_comments(self) -> None:
        report = lint_env("\n   \n# comment\n\t# indented comment\n")
        self.assertEqual(report.entries, ())
        self.assertEqual(report.issues, ())

    def test_empty_value_is_allowed(self) -> None:
        report = lint_env("A=\nB=''\nC=\"\"\n")
        self.assertEqual([e.value for e in report.entries], ["", "", ""])
        self.assertTrue(report.ok)

    def test_value_containing_equals_sign(self) -> None:
        report = lint_env("A=b=c\n")
        self.assertEqual(report.entries[0].value, "b=c")

    def test_no_trailing_newline(self) -> None:
        report = lint_env("A=1")
        self.assertEqual(report.entries, (EnvEntry("A", "1", 1, False),))

    def test_single_character_key(self) -> None:
        self.assertEqual(lint_env("_=1\n").entries[0].key, "_")

    def test_quoted_value_with_escaped_quote_is_kept_verbatim(self) -> None:
        report = lint_env('A="say \\"hi\\""\n')
        self.assertEqual(report.entries[0].value, 'say \\"hi\\"')
        self.assertEqual(report.issues, ())

    def test_large_input_is_linted(self) -> None:
        text = "".join(f"K{i}=v\n" for i in range(2000))
        report = lint_env(text)
        self.assertEqual(len(report.entries), 2000)
        self.assertEqual(report.issues, ())


class TestDuplicateKeys(unittest.TestCase):
    def test_duplicate_key_is_flagged_on_second_occurrence(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\n")
        self.assertEqual(codes(report), ["duplicate-key"])
        issue = report.issues[0]
        self.assertEqual((issue.line, issue.key), (3, "A"))
        self.assertIn("line 1", issue.message)

    def test_every_later_duplicate_is_flagged(self) -> None:
        report = lint_env("A=1\nA=2\nA=3\n")
        self.assertEqual([i.line for i in report.issues], [2, 3])

    def test_duplicate_entries_are_still_recorded(self) -> None:
        report = lint_env("A=1\nA=2\n")
        self.assertEqual([e.value for e in report.entries], ["1", "2"])

    def test_keys_are_case_sensitive(self) -> None:
        self.assertEqual(lint_env("a=1\nA=2\n").issues, ())


class TestUnquotedWhitespace(unittest.TestCase):
    def test_unquoted_space_is_flagged(self) -> None:
        report = lint_env("A=hello world\n")
        self.assertEqual(codes(report), ["unquoted-whitespace"])
        self.assertEqual(report.issues[0].key, "A")

    def test_unquoted_tab_is_flagged(self) -> None:
        self.assertEqual(codes(lint_env("A=a\tb\n")), ["unquoted-whitespace"])

    def test_quoted_whitespace_is_not_flagged(self) -> None:
        self.assertEqual(lint_env('A="a b"\n').issues, ())

    def test_surrounding_whitespace_is_not_flagged(self) -> None:
        report = lint_env("A =   value  \n")
        self.assertEqual(report.entries[0].value, "value")
        self.assertEqual(report.issues, ())


class TestSecretValues(unittest.TestCase):
    def assert_secret_flagged(self, value: str) -> None:
        report = lint_env(f"TOKEN={value}\n")
        self.assertIn("secret-value", codes(report))
        for issue in report.issues:
            self.assertNotIn(value, issue.message)

    def test_aws_access_key_id(self) -> None:
        self.assert_secret_flagged(AWS_KEY)

    def test_github_token(self) -> None:
        self.assert_secret_flagged(GITHUB_TOKEN)

    def test_slack_token(self) -> None:
        self.assert_secret_flagged(SLACK_TOKEN)

    def test_private_key_header(self) -> None:
        report = lint_env(f'KEY="{PRIVATE_KEY_HEADER}"\n')
        self.assertEqual(codes(report), ["secret-value"])

    def test_secret_inside_quoted_value_is_flagged(self) -> None:
        report = lint_env(f'TOKEN="prefix {GITHUB_TOKEN}"\n')
        self.assertEqual(codes(report), ["secret-value"])

    def test_secret_value_and_unquoted_whitespace_both_reported(self) -> None:
        report = lint_env(f"TOKEN={AWS_KEY} extra\n")
        self.assertEqual(codes(report), ["secret-value", "unquoted-whitespace"])

    def test_one_secret_issue_per_line(self) -> None:
        report = lint_env(f"TOKEN={AWS_KEY} {GITHUB_TOKEN}\n")
        self.assertEqual(codes(report).count("secret-value"), 1)

    def test_placeholder_is_not_flagged(self) -> None:
        self.assertEqual(lint_env("TOKEN=<api-token>\nAWS=AKIA_SHORT\n").issues, ())

    def test_short_github_prefix_is_not_flagged(self) -> None:
        self.assertEqual(lint_env("TOKEN=ghp_short\n").issues, ())


class TestMalformedLines(unittest.TestCase):
    def assert_malformed(self, text: str) -> EnvLintIssue:
        report = lint_env(text)
        self.assertEqual(report.entries, ())
        self.assertEqual(codes(report), ["malformed-line"])
        return report.issues[0]

    def test_line_without_equals(self) -> None:
        issue = self.assert_malformed("JUSTAWORD\n")
        self.assertEqual((issue.line, issue.key), (1, ""))

    def test_invalid_key_with_dash(self) -> None:
        self.assert_malformed("BAD-KEY=1\n")

    def test_key_starting_with_digit(self) -> None:
        self.assert_malformed("1KEY=1\n")

    def test_empty_key(self) -> None:
        self.assert_malformed("=value\n")

    def test_key_with_space_inside(self) -> None:
        self.assert_malformed("A B=1\n")

    def test_unclosed_double_quote(self) -> None:
        self.assert_malformed('A="open\n')

    def test_unclosed_single_quote(self) -> None:
        self.assert_malformed("A='open\n")

    def test_text_after_closing_quote(self) -> None:
        self.assert_malformed('A="x" y\n')

    def test_trailing_backslash_inside_double_quote(self) -> None:
        self.assert_malformed('A="abc\\"\n')

    def test_malformed_line_does_not_stop_later_lines(self) -> None:
        report = lint_env("BAD LINE\nGOOD=1\n")
        self.assertEqual([e.key for e in report.entries], ["GOOD"])
        self.assertEqual(codes(report), ["malformed-line"])

    def test_malformed_line_does_not_count_as_key_for_duplicates(self) -> None:
        report = lint_env("A=\"open\nA=1\n")
        self.assertEqual(codes(report), ["malformed-line"])
        self.assertEqual(len(report.entries), 1)


class TestOrderingAndDeterminism(unittest.TestCase):
    SAMPLE = "B=x y\nA=1\nA=2\nC=\"open\n" + f"D={AWS_KEY}\n"

    def test_issues_sorted_by_line(self) -> None:
        report = lint_env(self.SAMPLE)
        lines = [i.line for i in report.issues]
        self.assertEqual(lines, sorted(lines))
        self.assertEqual([(i.line, i.code) for i in report.issues], [
            (1, "unquoted-whitespace"),
            (3, "duplicate-key"),
            (4, "malformed-line"),
            (5, "secret-value"),
        ])

    def test_same_line_issues_sorted_by_code(self) -> None:
        report = lint_env(f"A={AWS_KEY} x\n")
        self.assertEqual(codes(report), ["secret-value", "unquoted-whitespace"])

    def test_repeated_calls_are_identical(self) -> None:
        self.assertEqual(lint_env(self.SAMPLE), lint_env(self.SAMPLE))

    def test_entries_keep_file_order(self) -> None:
        report = lint_env("Z=1\nA=2\nM=3\n")
        self.assertEqual([e.key for e in report.entries], ["Z", "A", "M"])


class TestInvalidInputs(unittest.TestCase):
    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(None)  # type: ignore[arg-type]

    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(b"A=1\n")  # type: ignore[arg-type]

    def test_list_of_lines_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(["A=1"])  # type: ignore[arg-type]

    def test_int_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(0)  # type: ignore[arg-type]


class TestDataclassValidation(unittest.TestCase):
    def test_entry_is_frozen(self) -> None:
        entry = EnvEntry("A", "1", 1, False)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.value = "2"  # type: ignore[misc]

    def test_entry_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            EnvEntry(1, "1", 1, False)  # type: ignore[arg-type]

    def test_entry_rejects_non_str_value(self) -> None:
        with self.assertRaises(TypeError):
            EnvEntry("A", ["1"], 1, False)  # type: ignore[arg-type]

    def test_entry_rejects_bool_line(self) -> None:
        with self.assertRaises(TypeError):
            EnvEntry("A", "1", True, False)  # type: ignore[arg-type]

    def test_entry_rejects_zero_line(self) -> None:
        with self.assertRaises(ValueError):
            EnvEntry("A", "1", 0, False)

    def test_entry_rejects_non_bool_quoted(self) -> None:
        with self.assertRaises(TypeError):
            EnvEntry("A", "1", 1, 0)  # type: ignore[arg-type]

    def test_issue_rejects_unknown_code(self) -> None:
        with self.assertRaises(ValueError):
            EnvLintIssue(1, "made-up", "A", "msg")

    def test_issue_rejects_non_int_line(self) -> None:
        with self.assertRaises(TypeError):
            EnvLintIssue("1", "duplicate-key", "A", "msg")  # type: ignore[arg-type]

    def test_issue_codes_are_documented_set(self) -> None:
        self.assertEqual(
            ISSUE_CODES,
            ("duplicate-key", "malformed-line", "secret-value", "unquoted-whitespace"),
        )

    def test_report_rejects_list_entries(self) -> None:
        with self.assertRaises(TypeError):
            EnvLintReport([], ())  # type: ignore[arg-type]

    def test_report_rejects_wrong_element_type(self) -> None:
        with self.assertRaises(TypeError):
            EnvLintReport(("A",), ())  # type: ignore[arg-type]

    def test_report_rejects_wrong_issue_type(self) -> None:
        with self.assertRaises(TypeError):
            EnvLintReport((), ("x",))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
