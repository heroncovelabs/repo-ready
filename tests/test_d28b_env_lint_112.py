import re
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28b_env_lint_112 import (
    DEFAULT_FORBIDDEN_PATTERNS,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintResult,
    lint_env,
    lint_env_file,
)

# Secret-like values are assembled from parts so no full literal is in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
PRIVATE_KEY_HEADER = "-----BEGIN " + "RSA PRIVATE" + " KEY-----"
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2


def codes(result: EnvLintResult) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in result.issues]


class TestParsing(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = (
            "# settings\n"
            "\n"
            "APP_NAME=demo\n"
            "export PORT=8080\n"
            "  DEBUG =true\n"
            "GREETING=\"hello world\"\n"
            "LITERAL='a $b \\n c'\n"
            "EMPTY=\n"
        )
        result = lint_env(text)
        self.assertTrue(result.ok)
        self.assertEqual(result.issues, ())
        self.assertEqual(
            result.entries,
            (
                EnvEntry("APP_NAME", "demo", 3, quoted=False),
                EnvEntry("PORT", "8080", 4, quoted=False),
                EnvEntry("DEBUG", "true", 5, quoted=False),
                EnvEntry("GREETING", "hello world", 6, quoted=True),
                EnvEntry("LITERAL", "a $b \\n c", 7, quoted=True),
                EnvEntry("EMPTY", "", 8, quoted=False),
            ),
        )

    def test_empty_and_comment_only_inputs(self) -> None:
        for text in ("", "\n", "   \n\t\n", "# only a comment\n  # indented\n"):
            with self.subTest(text=text):
                self.assertEqual(lint_env(text), EnvLintResult((), ()))

    def test_double_quoted_escapes(self) -> None:
        result = lint_env('A="line1\\nline2\\t\\"q\\" \\\\"\n')
        self.assertEqual(result.entries[0].value, 'line1\nline2\t"q" \\')
        self.assertTrue(result.ok)

    def test_inline_comments(self) -> None:
        text = "A=1 # note\nB='x y'   # note\nC=#not-a-comment\nD= # only comment\n"
        result = lint_env(text)
        self.assertTrue(result.ok)
        self.assertEqual(
            [(entry.key, entry.value) for entry in result.entries],
            [("A", "1"), ("B", "x y"), ("C", "#not-a-comment"), ("D", "")],
        )

    def test_value_may_contain_equals(self) -> None:
        result = lint_env("URL=postgres://db?a=1&b=2\n")
        self.assertEqual(result.entries[0].value, "postgres://db?a=1&b=2")

    def test_crlf_line_endings(self) -> None:
        result = lint_env("A=1\r\nB=2\r\n")
        self.assertTrue(result.ok)
        self.assertEqual([(e.key, e.value, e.line) for e in result.entries], [("A", "1", 1), ("B", "2", 2)])

    def test_boundary_keys(self) -> None:
        result = lint_env("_=1\nA=2\nexport=3\nK" + "X" * 200 + "=4\n")
        self.assertTrue(result.ok)
        self.assertEqual([entry.key for entry in result.entries][:3], ["_", "A", "export"])


class TestMalformed(unittest.TestCase):
    def test_malformed_lines_are_reported(self) -> None:
        cases = {
            "NO_EQUALS": "expected KEY=VALUE",
            "=value": "invalid key ''",
            "1ABC=x": "invalid key '1ABC'",
            "MY-KEY=x": "invalid key 'MY-KEY'",
            "export ": "expected KEY=VALUE",
            'A="open': 'unterminated " quoted value',
            "A='open": "unterminated ' quoted value",
            'A="trailing\\': 'unterminated " quoted value',
            'A="x"y': "unexpected text after quoted value of 'A'",
            'A="\\q"': "unknown escape sequence '\\q'",
        }
        for line, message in cases.items():
            with self.subTest(line=line):
                result = lint_env(line)
                self.assertEqual(result.entries, ())
                self.assertEqual(result.issues, (EnvIssue(1, "malformed", message),))

    def test_malformed_line_does_not_stop_parsing(self) -> None:
        result = lint_env("A=1\ngarbage\nB=2\n")
        self.assertEqual([entry.key for entry in result.entries], ["A", "B"])
        self.assertEqual(codes(result), [(2, "malformed")])
        self.assertFalse(result.ok)


class TestDuplicateKeys(unittest.TestCase):
    def test_every_repeat_names_first_line(self) -> None:
        result = lint_env("A=1\nB=2\nA=3\nexport A=4\n")
        self.assertEqual(
            [(issue.line, issue.key, issue.message) for issue in result.issues],
            [
                (3, "A", "duplicate key 'A' (first defined on line 1)"),
                (4, "A", "duplicate key 'A' (first defined on line 1)"),
            ],
        )
        self.assertEqual(len(result.entries), 4)

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("path=1\nPATH=2\n").ok)


class TestUnquotedWhitespace(unittest.TestCase):
    def test_flags_internal_leading_and_trailing_whitespace(self) -> None:
        for line in ("A=hello world", "A= value", "A = value", "A=value ", "A=tab\there", "A=a b # c", "A=cr\r\r"):
            with self.subTest(line=line):
                result = lint_env(line)
                self.assertEqual(codes(result), [(1, "unquoted_whitespace")])
                self.assertEqual(result.issues[0].key, "A")

    def test_quoted_and_comment_whitespace_is_fine(self) -> None:
        for line in ('A="hello world"', "A='  padded  '", 'A= "x"', "A=value   # comment", "A=  # comment"):
            with self.subTest(line=line):
                self.assertTrue(lint_env(line).ok)


class TestForbiddenValues(unittest.TestCase):
    def test_default_patterns(self) -> None:
        cases = {
            "aws_access_key_id": AWS_KEY,
            "github_token": GITHUB_TOKEN,
            "private_key": PRIVATE_KEY_HEADER,
            "slack_token": SLACK_TOKEN,
        }
        self.assertEqual(sorted(DEFAULT_FORBIDDEN_PATTERNS), sorted(cases))
        for name, value in cases.items():
            with self.subTest(name=name):
                result = lint_env(f'SECRET="{value}"\n')
                self.assertEqual(
                    result.issues,
                    (EnvIssue(1, "forbidden_value", f"value of 'SECRET' matches forbidden pattern {name!r}", "SECRET"),),
                )
                self.assertNotIn(value, result.issues[0].message)

    def test_plain_values_are_allowed(self) -> None:
        self.assertTrue(lint_env("PASSWORD=hunter2\nAWS_KEY=AKIA123\nTOKEN=ghp_short\n").ok)

    def test_custom_patterns_replace_defaults(self) -> None:
        patterns = {"zeta": r"hunter\d", "alpha": re.compile("hunt")}
        result = lint_env(f"PASSWORD=hunter2\nKEY={AWS_KEY}\n", forbidden_patterns=patterns)
        self.assertEqual(
            [issue.message for issue in result.issues],
            [
                "value of 'PASSWORD' matches forbidden pattern 'alpha'",
                "value of 'PASSWORD' matches forbidden pattern 'zeta'",
            ],
        )

    def test_empty_mapping_disables_check(self) -> None:
        self.assertTrue(lint_env(f"KEY={AWS_KEY}\n", forbidden_patterns={}).ok)


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_issues_sorted_by_line_then_code(self) -> None:
        text = f"B=x\nbad line\nA={AWS_KEY} x\nB=1\nA=2\n"
        result = lint_env(text)
        self.assertEqual(
            codes(result),
            [
                (2, "malformed"),
                (3, "forbidden_value"),
                (3, "unquoted_whitespace"),
                (4, "duplicate_key"),
                (5, "duplicate_key"),
            ],
        )
        self.assertEqual(result, lint_env(text))


class TestInvalidArguments(unittest.TestCase):
    def test_rejects_non_string_text(self) -> None:
        for text in (None, b"A=1", ["A=1"], 3):
            with self.subTest(text=text), self.assertRaises(TypeError):
                lint_env(text)

    def test_rejects_bad_patterns(self) -> None:
        type_errors = [["x"], {1: "x"}, {"name": 3}, {"name": re.compile(b"x")}]
        for patterns in type_errors:
            with self.subTest(patterns=patterns), self.assertRaises(TypeError):
                lint_env("", forbidden_patterns=patterns)
        for patterns in ({"": "x"}, {"  ": "x"}, {"bad": "("}):
            with self.subTest(patterns=patterns), self.assertRaises(EnvLintError):
                lint_env("", forbidden_patterns=patterns)


class TestLintEnvFile(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_reads_file(self) -> None:
        path = self.root / ".env"
        path.write_bytes(b"A=1\r\nA=2\r\n")
        for arg in (path, str(path)):
            with self.subTest(arg=arg):
                self.assertEqual(lint_env_file(arg), lint_env("A=1\nA=2\n"))

    def test_unreadable_files(self) -> None:
        bad = self.root / "bad.env"
        bad.write_bytes(b"A=\xff\n")
        for path in (self.root / "missing.env", bad, self.root):
            with self.subTest(path=path), self.assertRaises(EnvLintError):
                lint_env_file(path)

    def test_rejects_non_path(self) -> None:
        with self.assertRaises(TypeError):
            lint_env_file(42)


if __name__ == "__main__":
    unittest.main()
