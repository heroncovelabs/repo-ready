import dataclasses
import unittest

from repo_ready.d28b_env_lint_072 import (
    DUPLICATE_KEY,
    FORBIDDEN_SECRET,
    SECRET_PATTERNS,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    lint_env,
    parse_env,
)

# Secret-like values are assembled from parts so no full literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234567890-abc"
PRIVATE_KEY = "-----BEGIN " + "RSA PRIVATE" + " KEY-----"
DB_URL = "postgres://admin:" + "hunter2" + "@db.local/app"


class TestParseEnv(unittest.TestCase):
    def test_parses_assignments_in_order(self) -> None:
        text = "# header\n\nB=2\nexport A = 1\nC='single # kept'\nD=\"double\"  # note\nE=plain # dropped\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry(3, "B", "2", quoted=False),
                EnvEntry(4, "A", "1", quoted=False),
                EnvEntry(5, "C", "single # kept", quoted=True),
                EnvEntry(6, "D", "double", quoted=True),
                EnvEntry(7, "E", "plain", quoted=False),
            ),
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n# only a comment\n", chr(0xFEFF)):
            with self.subTest(text=text):
                self.assertEqual(parse_env(text), ())

    def test_boundary_values(self) -> None:
        entries = parse_env(chr(0xFEFF) + "_=\r\nK=''\r\nX=#not-a-comment\r\nexport=1\r\nY= #comment\r\n")
        self.assertEqual(
            [(entry.line, entry.key, entry.value, entry.quoted) for entry in entries],
            [(1, "_", "", False), (2, "K", "", True), (3, "X", "#not-a-comment", False),
             (4, "export", "1", False), (5, "Y", "", False)],
        )

    def test_keeps_duplicates_and_equals_in_values(self) -> None:
        entries = parse_env("A=1\nA=x=y\n")
        self.assertEqual([entry.value for entry in entries], ["1", "x=y"])

    def test_value_is_hidden_from_repr(self) -> None:
        (entry,) = parse_env("TOKEN=hunter2\n")
        self.assertNotIn("hunter2", repr(entry))

    def test_entries_are_frozen(self) -> None:
        (entry,) = parse_env("A=1\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.key = "B"  # type: ignore[misc]

    def test_rejects_malformed_lines(self) -> None:
        cases = {
            "A=1\nJUSTTEXT\n": "line 2: expected KEY=value",
            "export FOO\n": "line 1: expected KEY=value",
            "=value\n": "line 1: invalid key ''",
            "1A=x\n": "invalid key '1A'",
            "MY KEY=x\n": "invalid key 'MY KEY'",
            "A-B=x\n": "invalid key 'A-B'",
            "A=\"open\n": 'unterminated " quote',
            "A='open\n": "unterminated ' quote",
            "A='x' y\n": "unexpected text after closing quote",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaises(EnvLintError) as ctx:
                parse_env(text)
            self.assertIn(message, str(ctx.exception))

    def test_rejects_non_string_text(self) -> None:
        for value in (None, b"A=1", ["A=1"], 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_env(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvLintError, ValueError))


class TestLintEnv(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("A=1\nB='two words'\nC=\"x y\"\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 3)

    def test_empty_file_is_clean(self) -> None:
        report = lint_env("")
        self.assertTrue(report.ok)
        self.assertEqual((report.entries, report.issues), ((), ()))

    def test_duplicate_keys(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\na=4\nA=5\n")
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, "A", DUPLICATE_KEY, "A is already defined on line 1"),
                EnvIssue(5, "A", DUPLICATE_KEY, "A is already defined on line 1"),
            ),
        )
        self.assertFalse(report.ok)

    def test_unquoted_whitespace(self) -> None:
        report = lint_env("A=two words\nB=tab\there\nC=trailing   \nD=ok # comment here\n")
        self.assertEqual([(issue.line, issue.code) for issue in report.issues],
                         [(1, UNQUOTED_WHITESPACE), (2, UNQUOTED_WHITESPACE)])
        self.assertEqual(report.issues[0].message, "A has an unquoted value containing whitespace")

    def test_builtin_secret_patterns(self) -> None:
        values = {
            "aws-access-key-id": AWS_KEY,
            "github-token": GITHUB_TOKEN,
            "private-key": PRIVATE_KEY,
            "slack-token": SLACK_TOKEN,
            "url-credentials": DB_URL,
        }
        self.assertEqual(sorted(SECRET_PATTERNS), sorted(values))
        for name, value in values.items():
            with self.subTest(name=name):
                (issue,) = lint_env(f"VALUE='{value}'\n").issues
                self.assertEqual((issue.code, issue.pattern, issue.key), (FORBIDDEN_SECRET, name, "VALUE"))
                self.assertNotIn(value, issue.message)

    def test_placeholders_are_not_secrets(self) -> None:
        report = lint_env("AWS_KEY=AKIA\nTOKEN=changeme\nDB=postgres://db.local/app\nPASSWORD=\n")
        self.assertTrue(report.ok)

    def test_extra_patterns(self) -> None:
        report = lint_env("PASSWORD=hunter2\nOTHER=fine\n", extra_patterns={"stand-in": r"hunter\d"})
        self.assertEqual(
            report.issues,
            (EnvIssue(1, "PASSWORD", FORBIDDEN_SECRET, "PASSWORD holds a value matching the stand-in pattern",
                      "stand-in"),),
        )

    def test_deterministic_ordering(self) -> None:
        text = f"A=x\nA=two words\nB={AWS_KEY}\nC='{AWS_KEY} hunter2'\n"
        report = lint_env(text, extra_patterns={"zz-stand-in": "hunter2", "aa-stand-in": "hunter"})
        self.assertEqual(
            [(issue.line, issue.code, issue.pattern) for issue in report.issues],
            [
                (2, DUPLICATE_KEY, ""),
                (2, UNQUOTED_WHITESPACE, ""),
                (3, FORBIDDEN_SECRET, "aws-access-key-id"),
                (4, FORBIDDEN_SECRET, "aa-stand-in"),
                (4, FORBIDDEN_SECRET, "aws-access-key-id"),
                (4, FORBIDDEN_SECRET, "zz-stand-in"),
            ],
        )
        self.assertEqual(report, lint_env(text, extra_patterns={"aa-stand-in": "hunter", "zz-stand-in": "hunter2"}))

    def test_malformed_text_raises(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env("A=1\nnot an assignment\n")

    def test_rejects_invalid_extra_patterns(self) -> None:
        cases = [
            {"": "x"},
            {"Upper": "x"},
            {"trailing-": "x"},
            {3: "x"},
            {"aws-access-key-id": "x"},
            {"bad-regex": "("},
            {"empty": ""},
            {"matches-empty": "a*"},
            {"not-string": 5},
        ]
        for extra in cases:
            with self.subTest(extra=extra), self.assertRaises(EnvLintError):
                lint_env("A=1\n", extra_patterns=extra)  # type: ignore[arg-type]

    def test_rejects_non_mapping_extra_patterns(self) -> None:
        with self.assertRaises(TypeError):
            lint_env("A=1\n", extra_patterns=[("name", "x")])  # type: ignore[arg-type]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
