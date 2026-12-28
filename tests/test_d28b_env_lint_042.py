import dataclasses
import unittest

from repo_ready.d28b_env_lint_042 import (
    DEFAULT_FORBIDDEN_PATTERNS,
    DUPLICATE_KEY,
    FORBIDDEN_VALUE,
    MALFORMED_LINE,
    UNQUOTED_WHITESPACE,
    EnvEntry,
    EnvIssue,
    EnvLintReport,
    lint_env,
)

# Secret-shaped values are assembled from parts so no full literal is in the source.
AWS_KEY_ID = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
SLACK_TOKEN = "xoxb-" + "1234-abcd" * 2
PRIVATE_KEY = "-----BEGIN " + "RSA PRIVATE KEY-----"
BOM = chr(0xFEFF)


def codes(report: EnvLintReport) -> list[tuple[int, str]]:
    return [(issue.line, issue.code) for issue in report.issues]


class TestParsing(unittest.TestCase):
    def test_clean_file(self) -> None:
        text = "# comment\n\nexport HOST=localhost\nPORT=8080\nNAME='my app'\nGREETING=\"hi there\"\n"
        report = lint_env(text)
        self.assertTrue(report.ok)
        self.assertEqual(
            report.entries,
            (
                EnvEntry("HOST", "localhost", 3, False),
                EnvEntry("PORT", "8080", 4, False),
                EnvEntry("NAME", "my app", 5, True),
                EnvEntry("GREETING", "hi there", 6, True),
            ),
        )

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "   \n# only comments\n", BOM):
            with self.subTest(text=text):
                self.assertEqual(lint_env(text), EnvLintReport((), ()))

    def test_empty_values(self) -> None:
        report = lint_env("A=\nB=''\nC=\"\"\n")
        self.assertTrue(report.ok)
        self.assertEqual([(e.key, e.value, e.quoted) for e in report.entries], [("A", "", False), ("B", "", True), ("C", "", True)])

    def test_inline_comments(self) -> None:
        report = lint_env("A=value # note\nB='quoted' # note\nC=a#b\n")
        self.assertTrue(report.ok)
        self.assertEqual([e.value for e in report.entries], ["value", "quoted", "a#b"])

    def test_quoted_values_are_literal(self) -> None:
        report = lint_env("A='x = \"y\" # z'\nB=\"a\\nb\"\n")
        self.assertEqual([e.value for e in report.entries], ['x = "y" # z', "a\\nb"])

    def test_value_may_contain_equals(self) -> None:
        self.assertEqual(lint_env("URL=a=b=c").entries, (EnvEntry("URL", "a=b=c", 1, False),))

    def test_bom_crlf_and_indentation(self) -> None:
        report = lint_env(BOM + "A=1\r\n  B=2\r\n")
        self.assertTrue(report.ok)
        self.assertEqual([(e.key, e.line) for e in report.entries], [("A", 1), ("B", 2)])

    def test_key_boundaries(self) -> None:
        report = lint_env("_=1\na=2\nA_1=3\nexport=4\n")
        self.assertTrue(report.ok)
        self.assertEqual([e.key for e in report.entries], ["_", "a", "A_1", "export"])

    def test_results_are_frozen(self) -> None:
        report = lint_env("A=1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.entries[0].value = "2"  # type: ignore[misc]


class TestMalformed(unittest.TestCase):
    def assert_malformed(self, line: str, message: str) -> None:
        report = lint_env(f"OK=1\n{line}\n")
        self.assertEqual(report.issues, (EnvIssue(2, MALFORMED_LINE, "", message),))
        self.assertEqual([e.key for e in report.entries], ["OK"])

    def test_missing_equals(self) -> None:
        self.assert_malformed("JUSTAKEY", "expected KEY=value")

    def test_invalid_keys(self) -> None:
        for line in ("=value", "1KEY=x", "MY-KEY=x", "MY KEY=x", "export 1A=x"):
            with self.subTest(line=line):
                self.assert_malformed(line, "invalid key name")

    def test_unterminated_quote(self) -> None:
        self.assert_malformed("A='open", "unterminated quoted value")
        self.assert_malformed('A="open\'', "unterminated quoted value")

    def test_text_after_quote(self) -> None:
        self.assert_malformed("A='x'y", "unexpected text after quoted value")


class TestDuplicates(unittest.TestCase):
    def test_duplicates_reference_first_definition(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nA=4\n")
        self.assertEqual(codes(report), [(3, DUPLICATE_KEY), (4, DUPLICATE_KEY)])
        self.assertEqual(report.issues[1].message, "duplicate key 'A' (first defined on line 1)")
        self.assertEqual(len(report.entries), 4)

    def test_export_prefix_counts_as_same_key(self) -> None:
        self.assertEqual(codes(lint_env("export A=1\nA=2\n")), [(2, DUPLICATE_KEY)])

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("a=1\nA=2\n").ok)


class TestWhitespace(unittest.TestCase):
    def assert_whitespace(self, line: str, message: str, value: str) -> None:
        report = lint_env(line)
        self.assertEqual(report.issues, (EnvIssue(1, UNQUOTED_WHITESPACE, "A", message),))
        self.assertEqual(report.entries[0].value, value)

    def test_whitespace_around_equals(self) -> None:
        self.assert_whitespace("A =1", "whitespace before '='", "1")
        self.assert_whitespace("A = 1", "whitespace before '='", "1")
        self.assert_whitespace("A= 'x'", "whitespace after '='", "x")

    def test_unquoted_value_whitespace(self) -> None:
        self.assert_whitespace("A=hello world", "unquoted value contains whitespace", "hello world")
        self.assert_whitespace("A= 1", "unquoted value contains whitespace", "1")
        self.assert_whitespace("A=1 ", "unquoted value contains whitespace", "1")
        self.assert_whitespace("A=a\tb", "unquoted value contains whitespace", "a\tb")

    def test_quoted_whitespace_is_fine(self) -> None:
        self.assertTrue(lint_env("A=' padded '  \nB=\"x y\"\t# c\n").ok)


class TestForbiddenValues(unittest.TestCase):
    def test_default_patterns(self) -> None:
        cases = {
            "aws-access-key-id": AWS_KEY_ID,
            "github-token": GITHUB_TOKEN,
            "private-key": PRIVATE_KEY,
            "slack-token": SLACK_TOKEN,
        }
        self.assertEqual(sorted(DEFAULT_FORBIDDEN_PATTERNS), sorted(cases))
        for rule, value in cases.items():
            with self.subTest(rule=rule):
                report = lint_env(f"SECRET='{value}'")
                self.assertEqual(
                    report.issues,
                    (EnvIssue(1, FORBIDDEN_VALUE, "SECRET", f"value of 'SECRET' matches forbidden pattern {rule!r}"),),
                )
                self.assertNotIn(value, report.issues[0].message)

    def test_harmless_values_pass(self) -> None:
        self.assertTrue(lint_env("PASSWORD=hunter2\nKEY=AKIA\nTOKEN=ghp_short\n").ok)

    def test_custom_patterns_replace_defaults(self) -> None:
        report = lint_env(f"A=hunter2\nB={AWS_KEY_ID}\n", forbidden_patterns={"stand-in": r"hunter\d"})
        self.assertEqual(codes(report), [(1, FORBIDDEN_VALUE)])
        self.assertIn("'stand-in'", report.issues[0].message)

    def test_rules_tried_in_name_order(self) -> None:
        report = lint_env("A=hunter2", forbidden_patterns={"zeta": "hunter", "alpha": r"\d"})
        self.assertIn("'alpha'", report.issues[0].message)

    def test_empty_pattern_mapping_disables_check(self) -> None:
        self.assertTrue(lint_env(f"A={AWS_KEY_ID}", forbidden_patterns={}).ok)


class TestOrdering(unittest.TestCase):
    def test_issues_sorted_by_line_then_code(self) -> None:
        text = f"A=1\nbad line\nA = {AWS_KEY_ID}\nB=x y\n"
        report = lint_env(text)
        self.assertEqual(
            codes(report),
            [
                (2, MALFORMED_LINE),
                (3, DUPLICATE_KEY),
                (3, FORBIDDEN_VALUE),
                (3, UNQUOTED_WHITESPACE),
                (4, UNQUOTED_WHITESPACE),
            ],
        )
        self.assertFalse(report.ok)

    def test_deterministic(self) -> None:
        text = "B=2\nA=1\nB=3\nnope\n"
        self.assertEqual(lint_env(text), lint_env(text))


class TestInvalidInput(unittest.TestCase):
    def test_text_must_be_str(self) -> None:
        for value in (None, b"A=1", 42, ["A=1"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "text must be a str"):
                    lint_env(value)  # type: ignore[arg-type]

    def test_patterns_must_be_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a mapping"):
            lint_env("A=1", forbidden_patterns=["x"])  # type: ignore[arg-type]

    def test_pattern_entries_must_be_strings(self) -> None:
        with self.assertRaisesRegex(TypeError, "str rule names to str patterns"):
            lint_env("A=1", forbidden_patterns={"rule": 1})  # type: ignore[dict-item]
        with self.assertRaisesRegex(TypeError, "str rule names to str patterns"):
            lint_env("A=1", forbidden_patterns={1: "x"})  # type: ignore[dict-item]

    def test_empty_names_and_patterns_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "names must be non-empty"):
            lint_env("A=1", forbidden_patterns={" ": "x"})
        with self.assertRaisesRegex(ValueError, "'rule' must be non-empty"):
            lint_env("A=1", forbidden_patterns={"rule": ""})

    def test_invalid_regex_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "'rule' is not a valid regular expression"):
            lint_env("A=1", forbidden_patterns={"rule": "("})


if __name__ == "__main__":
    unittest.main()
