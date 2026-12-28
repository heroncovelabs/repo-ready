import unittest

from repo_ready.d28b_env_lint_012 import (
    DUPLICATE_KEY,
    MALFORMED_LINE,
    SECRET_VALUE,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    lint_env,
    parse_env,
)

# Credential-shaped values are assembled from parts so no literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
PEM_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"


def codes(text: str, **kwargs) -> list[tuple[int, str, str]]:
    return [(issue.line, issue.code, issue.key) for issue in lint_env(text, **kwargs)]


class TestParseEnv(unittest.TestCase):
    def test_empty_and_comment_only_inputs(self) -> None:
        self.assertEqual(parse_env(""), ())
        self.assertEqual(parse_env("\n  \n# comment\n"), ())

    def test_simple_assignments_in_order(self) -> None:
        self.assertEqual(
            parse_env("B=2\nexport A = 1\n"),
            (EnvEntry(1, "B", "2", False), EnvEntry(2, "A", "1", False)),
        )

    def test_quoted_values_keep_content(self) -> None:
        entries = parse_env("A=\"hello # world\"\nB='  padded  ' # note\nC=\"\"\n")
        self.assertEqual(
            entries,
            (
                EnvEntry(1, "A", "hello # world", True),
                EnvEntry(2, "B", "  padded  ", True),
                EnvEntry(3, "C", "", True),
            ),
        )

    def test_unquoted_inline_comment_is_dropped(self) -> None:
        entries = parse_env("URL=http://x/#frag # the url\nEMPTY=\nHASH=#only\n")
        self.assertEqual([entry.value for entry in entries], ["http://x/#frag", "", ""])

    def test_crlf_and_duplicates_are_kept(self) -> None:
        entries = parse_env("A=1\r\nA=2\r\n")
        self.assertEqual([(entry.line, entry.value) for entry in entries], [(1, "1"), (2, "2")])

    def test_malformed_lines_raise_with_line_number(self) -> None:
        for text in ("A=1\nnot an assignment\n", "A=1\n1BAD=x\n", "A=1\n=x\n", 'A=1\nB="open\n', "A=1\nB='x' tail\n"):
            with self.subTest(text=text), self.assertRaisesRegex(EnvLintError, r"^line 2: "):
                parse_env(text)

    def test_rejects_non_string_text(self) -> None:
        for value in (None, b"A=1", ["A=1"], 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_env(value)


class TestLintEnv(unittest.TestCase):
    def test_clean_and_empty_inputs_have_no_issues(self) -> None:
        self.assertEqual(lint_env(""), ())
        self.assertEqual(lint_env("A=1\nB=\"two words\"\nC=\n# x\n"), ())

    def test_duplicate_keys_point_to_first_definition(self) -> None:
        issues = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertEqual(
            issues,
            (
                EnvIssue(3, DUPLICATE_KEY, "A", "A already defined on line 1"),
                EnvIssue(4, DUPLICATE_KEY, "A", "A already defined on line 1"),
            ),
        )

    def test_keys_are_case_sensitive(self) -> None:
        self.assertEqual(lint_env("a=1\nA=1\n"), ())

    def test_unquoted_whitespace(self) -> None:
        self.assertEqual(
            codes("A=hello world\nB=tab\there\nC=trimmed   \nD='ok then'\nE=x # comment\n"),
            [(1, UNQUOTED_WHITESPACE, "A"), (2, UNQUOTED_WHITESPACE, "B")],
        )

    def test_builtin_secret_shapes(self) -> None:
        text = f"AWS={AWS_KEY}\nGH=\"{GITHUB_TOKEN}\"\nPEM='{PEM_HEADER}'\nSAFE=hunter2\n"
        self.assertEqual(codes(text), [(1, SECRET_VALUE, "AWS"), (2, SECRET_VALUE, "GH"), (3, SECRET_VALUE, "PEM")])

    def test_near_miss_secret_shapes_are_not_flagged(self) -> None:
        text = f"SHORT={AWS_KEY[:-1]}\nLOWER={AWS_KEY.lower()}\n"
        self.assertEqual(lint_env(text), ())

    def test_forbidden_values_match_exactly(self) -> None:
        text = "PASSWORD=hunter2\nOTHER=hunter22\nEMPTY=\n"
        self.assertEqual(codes(text, forbidden_values=["hunter2"]), [(1, SECRET_VALUE, "PASSWORD")])
        self.assertEqual(codes(text, forbidden_values=iter(("hunter2",))), [(1, SECRET_VALUE, "PASSWORD")])

    def test_secret_messages_never_echo_values(self) -> None:
        (issue,) = lint_env("PASSWORD=hunter2\n", forbidden_values=("hunter2",))
        self.assertEqual(issue.message, "value of PASSWORD looks like a secret")
        self.assertNotIn("hunter2", issue.message)

    def test_malformed_lines_are_reported_not_raised(self) -> None:
        text = 'junk\nA="open\nB=1\n'
        self.assertEqual(codes(text), [(1, MALFORMED_LINE, ""), (2, MALFORMED_LINE, "")])
        self.assertEqual(lint_env(text)[0].message, "expected KEY=value")

    def test_ordering_is_by_line_then_code(self) -> None:
        text = f"A=1\nA=two words {AWS_KEY}\nbad\n"
        self.assertEqual(
            codes(text),
            [(2, DUPLICATE_KEY, "A"), (2, SECRET_VALUE, "A"), (2, UNQUOTED_WHITESPACE, "A"), (3, MALFORMED_LINE, "")],
        )
        self.assertEqual(lint_env(text), lint_env(text))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(None)
        for bad in ("hunter2", b"x", 5, [1]):
            with self.subTest(forbidden_values=bad), self.assertRaises(TypeError):
                lint_env("A=1\n", forbidden_values=bad)
        with self.assertRaises(EnvLintError):
            lint_env("A=1\n", forbidden_values=[""])

    def test_results_are_immutable(self) -> None:
        (issue,) = lint_env("A=1\nA=2\n")
        with self.assertRaises(AttributeError):
            issue.line = 9  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
