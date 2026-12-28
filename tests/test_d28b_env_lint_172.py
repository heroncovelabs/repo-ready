import unittest

from repo_ready.d28b_env_lint_172 import (
    DEFAULT_SECRET_PATTERNS,
    DUPLICATE_KEY,
    SECRET_VALUE,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    parse_env,
)

# Secret-shaped values are assembled from parts so no full literal is in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp" + "_" + "a1B2" * 9
PRIVATE_KEY_HEADER = "-" * 5 + "BEGIN RSA " + "PRIVATE KEY" + "-" * 5


class TestParseEnv(unittest.TestCase):
    def test_happy_path(self) -> None:
        text = "# comment\nexport APP_NAME=demo\n\nPORT=8080 # inline\nGREETING='hi there'\nPATH_X=\"a b\"\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry(line=2, key="APP_NAME", value="demo", quoted=False),
                EnvEntry(line=4, key="PORT", value="8080", quoted=False),
                EnvEntry(line=5, key="GREETING", value="hi there", quoted=True),
                EnvEntry(line=6, key="PATH_X", value="a b", quoted=True),
            ),
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n\t\n", "# only a comment\n", chr(0xFEFF)):
            with self.subTest(text=text):
                self.assertEqual(parse_env(text), ())

    def test_boundary_values(self) -> None:
        entries = parse_env("A=\n_=x\nK=''\nH=a#b\nC=#comment\nD=\"say \\\"hi\\\"\"\n")
        self.assertEqual(
            [(e.key, e.value, e.quoted) for e in entries],
            [
                ("A", "", False),
                ("_", "x", False),
                ("K", "", True),
                ("H", "a#b", False),
                ("C", "", False),
                ("D", 'say \\"hi\\"', True),
            ],
        )

    def test_crlf_bom_and_indentation(self) -> None:
        entries = parse_env(chr(0xFEFF) + "A=1\r\n  B='2' # note\r\n")
        self.assertEqual(entries, (EnvEntry(1, "A", "1", False), EnvEntry(2, "B", "2", True)))

    def test_malformed_lines_raise(self) -> None:
        cases = {
            "no equals sign": "JUST_A_WORD",
            "digit-leading key": "1KEY=x",
            "dashed key": "MY-KEY=x",
            "empty key": "=value",
            "unterminated double": 'A="open',
            "unterminated single": "A='open",
            "trailing junk": "A='x' y",
            "mismatched quotes": "A=\"x'",
        }
        for label, line in cases.items():
            with self.subTest(label=label), self.assertRaisesRegex(EnvLintError, r"^line 2: "):
                parse_env("OK=1\n" + line + "\n")

    def test_rejects_non_string(self) -> None:
        for value in (None, b"A=1", ["A=1"], 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_env(value)


class TestLintEnv(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("A=1\nB='two words'\n")
        self.assertIsInstance(report, EnvLintReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_file(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport(entries=(), issues=()))

    def test_duplicate_keys_reported_per_repeat(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertFalse(report.ok)
        self.assertEqual(
            report.issues,
            (
                EnvIssue(3, DUPLICATE_KEY, "A", "A already assigned on line 1"),
                EnvIssue(4, DUPLICATE_KEY, "A", "A already assigned on line 1"),
            ),
        )

    def test_export_prefix_counts_as_same_key(self) -> None:
        codes = [issue.code for issue in lint_env("export A=1\nA=2\n").issues]
        self.assertEqual(codes, [DUPLICATE_KEY])

    def test_unquoted_whitespace(self) -> None:
        text = "A=two words\nB= leading\nC=trailing \nD=tab\there\nE='quoted ok'\nF=ok # comment\n"
        report = lint_env(text)
        self.assertEqual([(i.line, i.key) for i in report.issues], [(1, "A"), (2, "B"), (3, "C"), (4, "D")])
        self.assertTrue(all(issue.code == UNQUOTED_WHITESPACE for issue in report.issues))

    def test_secret_values_detected_without_echoing(self) -> None:
        text = f"AWS={AWS_KEY}\nGH='{GITHUB_TOKEN}'\nPEM=\"{PRIVATE_KEY_HEADER}\"\nSAFE=hunter2\n"
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.code, i.key) for i in report.issues],
            [(1, SECRET_VALUE, "AWS"), (2, SECRET_VALUE, "GH"), (3, SECRET_VALUE, "PEM")],
        )
        self.assertIn("'aws-access-key-id'", report.issues[0].message)
        self.assertIn("'github-token'", report.issues[1].message)
        self.assertIn("'private-key'", report.issues[2].message)
        for issue in report.issues:
            for secret in (AWS_KEY, GITHUB_TOKEN, PRIVATE_KEY_HEADER):
                self.assertNotIn(secret, issue.message)

    def test_near_miss_secrets_are_not_flagged(self) -> None:
        text = f"SHORT={AWS_KEY[:-1]}\nLOWER={AWS_KEY.lower()}\nEMBEDDED=X{AWS_KEY}\n"
        self.assertTrue(lint_env(text).ok)

    def test_custom_and_disabled_patterns(self) -> None:
        text = f"A=hunter2\nB={AWS_KEY}\n"
        custom = lint_env(text, secret_patterns={"weak-password": r"^hunter\d$"})
        self.assertEqual([(i.line, i.key) for i in custom.issues], [(1, "A")])
        self.assertTrue(lint_env(text, secret_patterns={}).ok)

    def test_multiple_patterns_reported_in_name_order(self) -> None:
        report = lint_env("A=hunter2\n", secret_patterns={"zeta": "hunter", "alpha": r"\d"})
        self.assertEqual(
            [i.message for i in report.issues],
            [
                "A value matches forbidden secret pattern 'alpha'",
                "A value matches forbidden secret pattern 'zeta'",
            ],
        )

    def test_issues_are_ordered_and_deterministic(self) -> None:
        text = f"B=x\nA={AWS_KEY} y\nB=again here\n"
        report = lint_env(text)
        self.assertEqual(
            [(i.line, i.code) for i in report.issues],
            [(2, SECRET_VALUE), (2, UNQUOTED_WHITESPACE), (3, DUPLICATE_KEY), (3, UNQUOTED_WHITESPACE)],
        )
        self.assertEqual(report, lint_env(text))

    def test_default_patterns_compile(self) -> None:
        self.assertTrue(lint_env("A=1\n", secret_patterns=dict(DEFAULT_SECRET_PATTERNS)).ok)

    def test_rejects_invalid_patterns(self) -> None:
        cases = [
            ["not", "a", "mapping"],
            {"": "x"},
            {"  ": "x"},
            {3: "x"},
            {"name": ""},
            {"name": None},
            {"name": "("},
        ]
        for patterns in cases:
            with self.subTest(patterns=patterns), self.assertRaises(EnvLintError):
                lint_env("A=1\n", secret_patterns=patterns)

    def test_malformed_text_raises(self) -> None:
        with self.assertRaisesRegex(EnvLintError, r"^line 1: expected KEY=value$"):
            lint_env("not an assignment\n")
        with self.assertRaises(TypeError):
            lint_env(None)

    def test_results_are_immutable(self) -> None:
        report = lint_env("A=1\n")
        with self.assertRaises(AttributeError):
            report.entries[0].value = "2"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
