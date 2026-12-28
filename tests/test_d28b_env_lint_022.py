import dataclasses
import re
import unittest

from repo_ready.d28b_env_lint_022 import (
    DEFAULT_FORBIDDEN_PATTERNS,
    EnvEntry,
    EnvIssue,
    EnvLintError,
    EnvLintReport,
    lint_env,
    parse_env,
)

# Secret-shaped values are assembled from parts so no full credential appears in source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_TOKEN = "ghp_" + "a1B2" * 9
PRIVATE_KEY_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"


def codes(report: EnvLintReport) -> list[tuple[int, str, str]]:
    return [(issue.line, issue.code, issue.key) for issue in report.issues]


class TestParseEnv(unittest.TestCase):
    def test_basic_assignments(self) -> None:
        text = "A=1\nexport B=two\nC='single quoted'\nD=\"double # not comment\"\n"
        self.assertEqual(
            parse_env(text),
            (
                EnvEntry("A", "1", 1, False),
                EnvEntry("B", "two", 2, False),
                EnvEntry("C", "single quoted", 3, True),
                EnvEntry("D", "double # not comment", 4, True),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_env(""), ())

    def test_blank_and_comment_lines_are_skipped(self) -> None:
        self.assertEqual(parse_env("\n   \n# comment\n  # indented\n"), ())

    def test_empty_and_inline_comment_values(self) -> None:
        self.assertEqual(
            parse_env("A=\nB=x # note\nC=\"\"\nD=a#b\n"),
            (
                EnvEntry("A", "", 1, False),
                EnvEntry("B", "x", 2, False),
                EnvEntry("C", "", 3, True),
                EnvEntry("D", "a#b", 4, False),
            ),
        )

    def test_value_keeps_later_equals_signs(self) -> None:
        self.assertEqual(parse_env("URL=a=b=c"), (EnvEntry("URL", "a=b=c", 1, False),))

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_env("A=1\r\nB=2\r\n"), (EnvEntry("A", "1", 1, False), EnvEntry("B", "2", 2, False)))

    def test_single_character_key_and_underscore_key(self) -> None:
        self.assertEqual([e.key for e in parse_env("_=1\nx=2\n_A9=3")], ["_", "x", "_A9"])

    def test_malformed_lines_raise_with_line_number(self) -> None:
        cases = {
            "A=1\nNOEQUALS": "line 2: expected KEY=VALUE",
            "9KEY=1": "line 1: invalid key '9KEY'",
            "KEY =1": "line 1: invalid key 'KEY '",
            "=1": "line 1: invalid key ''",
            "MY-KEY=1": "line 1: invalid key 'MY-KEY'",
            "A=\"open": "line 1: unterminated \" quote for A",
            "A='x' trailing": "line 1: unexpected text after closing quote for A",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaises(EnvLintError) as ctx:
                parse_env(text)
            self.assertEqual(str(ctx.exception), message)

    def test_quoted_value_may_be_followed_by_comment(self) -> None:
        self.assertEqual(parse_env("A='x'   # note"), (EnvEntry("A", "x", 1, True),))

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"A=1", ["A=1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_env(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(EnvLintError, ValueError))


class TestLintEnv(unittest.TestCase):
    def test_clean_file(self) -> None:
        report = lint_env("# app\nHOST=localhost\nPORT=8080\nGREETING='hello world'\n")
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(len(report.entries), 3)

    def test_empty_input(self) -> None:
        self.assertEqual(lint_env(""), EnvLintReport((), ()))
        self.assertTrue(lint_env("").ok)

    def test_duplicate_keys_flag_every_repeat(self) -> None:
        report = lint_env("A=1\nB=2\nA=3\nexport A=4\n")
        self.assertEqual(codes(report), [(3, "duplicate-key", "A"), (4, "duplicate-key", "A")])
        self.assertEqual(report.issues[1].message, "A is already defined on line 1")
        self.assertEqual([e.value for e in report.entries], ["1", "2", "3", "4"])

    def test_keys_are_case_sensitive(self) -> None:
        self.assertTrue(lint_env("a=1\nA=1\n").ok)

    def test_unquoted_whitespace(self) -> None:
        text = "A=hello world\nB= lead\nC=trail \nD=tab\there\nE=ok # comment\nF='quoted ok'\n"
        report = lint_env(text)
        self.assertEqual(
            codes(report),
            [
                (1, "unquoted-whitespace", "A"),
                (2, "unquoted-whitespace", "B"),
                (3, "unquoted-whitespace", "C"),
                (4, "unquoted-whitespace", "D"),
            ],
        )
        self.assertEqual(report.issues[0].message, "value of A contains unquoted whitespace")
        self.assertEqual(report.entries[0].value, "hello world")

    def test_forbidden_values(self) -> None:
        text = (
            f"AWS={AWS_KEY}\n"
            f"GH='{GITHUB_TOKEN}'\n"
            f"KEY=\"{PRIVATE_KEY_HEADER}\"\n"
            "DB=postgres://user:hunter2@db/app\n"
            "SAFE=postgres://db/app\n"
        )
        report = lint_env(text)
        self.assertEqual(
            codes(report),
            [
                (1, "forbidden-value", "AWS"),
                (2, "forbidden-value", "GH"),
                (3, "forbidden-value", "KEY"),
                (4, "forbidden-value", "DB"),
            ],
        )
        self.assertEqual(report.issues[0].message, "value of AWS matches forbidden pattern: AWS access key id")

    def test_messages_never_leak_values(self) -> None:
        report = lint_env(f"A={AWS_KEY}\nB=postgres://u:hunter2@h/d\nC='{AWS_KEY}' junk\n")
        self.assertEqual(len(report.issues), 3)
        for issue in report.issues:
            self.assertNotIn(AWS_KEY, issue.message)
            self.assertNotIn("hunter2", issue.message)

    def test_aws_boundary_lengths(self) -> None:
        too_short = "AKIA" + "A" * 15
        too_long = "AKIA" + "A" * 17
        self.assertTrue(lint_env(f"A={too_short}\nB={too_long}\n").ok)

    def test_malformed_lines_are_reported_not_raised(self) -> None:
        report = lint_env("GOOD=1\nBROKEN\nBAD KEY=2\nQ='open\nGOOD=2\n")
        self.assertEqual(
            codes(report),
            [(2, "malformed", ""), (3, "malformed", ""), (4, "malformed", ""), (5, "duplicate-key", "GOOD")],
        )
        self.assertEqual(report.issues[0].message, "line 2: expected KEY=VALUE")
        self.assertEqual([e.line for e in report.entries], [1, 5])

    def test_multiple_issues_on_one_line_follow_rule_order(self) -> None:
        report = lint_env(f"A=1\nA={AWS_KEY} extra\n")
        self.assertEqual(
            codes(report),
            [(2, "duplicate-key", "A"), (2, "unquoted-whitespace", "A"), (2, "forbidden-value", "A")],
        )

    def test_custom_patterns_replace_defaults(self) -> None:
        patterns = {"zeta": r"hunter\d", "alpha": re.compile(r"hunter")}
        report = lint_env(f"PW=hunter2\nAWS={AWS_KEY}\n", forbidden_patterns=patterns)
        self.assertEqual(codes(report), [(1, "forbidden-value", "PW")])
        self.assertEqual(report.issues[0].message, "value of PW matches forbidden pattern: alpha")

    def test_empty_patterns_disable_secret_check(self) -> None:
        self.assertTrue(lint_env(f"AWS={AWS_KEY}\n", forbidden_patterns={}).ok)

    def test_default_patterns_all_compile(self) -> None:
        for pattern in DEFAULT_FORBIDDEN_PATTERNS.values():
            re.compile(pattern)
        with self.assertRaises(TypeError):
            DEFAULT_FORBIDDEN_PATTERNS["extra"] = "x"  # type: ignore[index]

    def test_invalid_pattern_arguments(self) -> None:
        value_errors = [{"": "x"}, {"  ": "x"}, {"label": ""}, {"label": "("}]
        for patterns in value_errors:
            with self.subTest(patterns=patterns), self.assertRaises(EnvLintError):
                lint_env("A=1", forbidden_patterns=patterns)
        type_errors = [["x"], "x", {"label": 5}]
        for patterns in type_errors:
            with self.subTest(patterns=patterns), self.assertRaises(TypeError):
                lint_env("A=1", forbidden_patterns=patterns)  # type: ignore[arg-type]
        with self.assertRaises(EnvLintError):
            lint_env("A=1", forbidden_patterns={1: "x"})  # type: ignore[dict-item]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TypeError):
            lint_env(b"A=1")  # type: ignore[arg-type]

    def test_deterministic_and_frozen(self) -> None:
        text = f"B=x y\nA=1\nB=2\nC={AWS_KEY}\nbroken\n"
        first = lint_env(text)
        self.assertEqual(first, lint_env(text))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.issues = ()  # type: ignore[misc]
        self.assertIsInstance(first.issues[0], EnvIssue)


if __name__ == "__main__":
    unittest.main()
