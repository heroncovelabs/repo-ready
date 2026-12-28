import unittest

from repo_ready.d28b_env_lint_192 import (
    DEFAULT_SECRET_PATTERNS,
    EnvEntry,
    EnvFinding,
    EnvLintError,
    lint_env,
    parse_env,
)

# Secret-shaped values are assembled from parts so no full literal appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"


def rules(text: str, **kwargs) -> list[tuple[int, str, str]]:
    return [(f.line, f.rule, f.key) for f in lint_env(text, **kwargs).findings]


class TestParseEnv(unittest.TestCase):
    def test_parses_entries_in_file_order(self) -> None:
        text = "# comment\n\nB=2\nexport A='one two'\nC=\"x\"\nD=\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry(3, "B", "2", quoted=False, has_unquoted_whitespace=False),
                EnvEntry(4, "A", "one two", quoted=True, has_unquoted_whitespace=False),
                EnvEntry(5, "C", "x", quoted=True, has_unquoted_whitespace=False),
                EnvEntry(6, "D", "", quoted=False, has_unquoted_whitespace=False),
            ),
        )

    def test_empty_and_comment_only_inputs(self) -> None:
        for text in ("", "\n\n", "   \n# only a comment\n  # indented\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_env(text), ())

    def test_crlf_and_spacing_around_key(self) -> None:
        entries = parse_env("  KEY =value\r\nOTHER=1\r\n")
        self.assertEqual([(e.line, e.key, e.value) for e in entries], [(1, "KEY", "value"), (2, "OTHER", "1")])

    def test_unquoted_whitespace_is_recorded_and_value_stripped(self) -> None:
        (entry,) = parse_env("KEY= spaced value \n")
        self.assertEqual(entry.value, "spaced value")
        self.assertFalse(entry.quoted)
        self.assertTrue(entry.has_unquoted_whitespace)

    def test_hash_in_unquoted_value_is_literal(self) -> None:
        (entry,) = parse_env("COLOR=#fff\n")
        self.assertEqual(entry.value, "#fff")

    def test_quoted_values_keep_inner_text(self) -> None:
        entries = parse_env("A='  padded  '\nB=\"it's\"\nC=''\n")
        self.assertEqual([e.value for e in entries], ["  padded  ", "it's", ""])

    def test_export_as_key_name(self) -> None:
        (entry,) = parse_env("export=1\n")
        self.assertEqual(entry.key, "export")

    def test_rejects_malformed_lines(self) -> None:
        bad = [
            "NO_EQUALS\n",
            "export ONLY\n",
            "=value\n",
            "1KEY=x\n",
            "BAD-KEY=x\n",
            "SP ACE=x\n",
            "A='unterminated\n",
            'A="x"trailing\n',
            "A='x' 'y'\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(EnvLintError):
                parse_env(text)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(EnvLintError, r"^line 3: "):
            parse_env("A=1\n\nbroken\n")

    def test_rejects_non_string_input(self) -> None:
        for value in (None, b"A=1", ["A=1"], 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_env(value)


class TestLintEnv(unittest.TestCase):
    def test_clean_file_is_ok(self) -> None:
        report = lint_env("A=1\nB='two words'\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(len(report.entries), 2)

    def test_empty_input_is_ok(self) -> None:
        report = lint_env("")
        self.assertEqual((report.entries, report.findings, report.ok), ((), (), True))

    def test_duplicate_keys_flag_every_repeat(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertEqual(
            report.findings,
            (
                EnvFinding(3, "duplicate-key", "A", "A is already defined on line 1"),
                EnvFinding(4, "duplicate-key", "A", "A is already defined on line 1"),
            ),
        )

    def test_keys_are_case_sensitive(self) -> None:
        self.assertEqual(rules("key=1\nKEY=2\n"), [])

    def test_unquoted_whitespace(self) -> None:
        text = "A=two words\nB= leading\nC=trailing \nD='quoted ok'\nE=tab\tinside\nF =fine\n"
        self.assertEqual(
            rules(text),
            [
                (1, "unquoted-whitespace", "A"),
                (2, "unquoted-whitespace", "B"),
                (3, "unquoted-whitespace", "C"),
                (5, "unquoted-whitespace", "E"),
            ],
        )

    def test_default_secret_patterns(self) -> None:
        text = f"AWS={AWS_KEY}\nGH='{GITHUB_TOKEN}'\nPEM=\"{PRIVATE_KEY_HEADER}\"\nSAFE=hunter2\n"
        report = lint_env(text)
        self.assertEqual(
            [(f.line, f.rule, f.key) for f in report.findings],
            [(1, "secret-value", "AWS"), (2, "secret-value", "GH"), (3, "secret-value", "PEM")],
        )
        self.assertIn("aws-access-key-id", report.findings[0].message)
        for finding in report.findings:
            self.assertNotIn(AWS_KEY, finding.message)
            self.assertNotIn(GITHUB_TOKEN, finding.message)

    def test_near_miss_secret_shapes_are_not_flagged(self) -> None:
        text = f"SHORT={AWS_KEY[:-1]}\nLOWER={AWS_KEY.lower()}\nGH={GITHUB_TOKEN[:20]}\n"
        self.assertEqual(rules(text), [])

    def test_custom_patterns_replace_defaults_and_list_sorted_names(self) -> None:
        text = f"PASSWORD=hunter2\nAWS={AWS_KEY}\n"
        report = lint_env(text, secret_patterns={"weak": r"hunter\d", "any-hunter": r"^hunter"})
        self.assertEqual([(f.line, f.key) for f in report.findings], [(1, "PASSWORD")])
        self.assertEqual(report.findings[0].message, "PASSWORD looks like a secret (any-hunter, weak)")

    def test_empty_pattern_mapping_disables_secret_rule(self) -> None:
        self.assertEqual(rules(f"AWS={AWS_KEY}\n", secret_patterns={}), [])

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = f"A=1\nA=x {AWS_KEY}\n"
        self.assertEqual(
            rules(text),
            [(2, "duplicate-key", "A"), (2, "secret-value", "A"), (2, "unquoted-whitespace", "A")],
        )

    def test_is_deterministic(self) -> None:
        text = f"A=1\nB=x y\nA={AWS_KEY}\n"
        self.assertEqual(lint_env(text), lint_env(text))

    def test_default_patterns_are_valid(self) -> None:
        self.assertTrue(DEFAULT_SECRET_PATTERNS)
        lint_env("A=1\n", secret_patterns=DEFAULT_SECRET_PATTERNS)

    def test_rejects_bad_secret_patterns(self) -> None:
        bad = [
            ["not", "a", "mapping"],
            "regex",
            {"": r"x"},
            {"  ": r"x"},
            {3: r"x"},
            {"name": ""},
            {"name": 5},
            {"name": "(unclosed"},
        ]
        for patterns in bad:
            with self.subTest(patterns=patterns), self.assertRaises(EnvLintError):
                lint_env("A=1\n", secret_patterns=patterns)

    def test_malformed_text_raises(self) -> None:
        with self.assertRaises(EnvLintError):
            lint_env("A=1\nnot an assignment\n")
        with self.assertRaises(TypeError):
            lint_env(None)


if __name__ == "__main__":
    unittest.main()
