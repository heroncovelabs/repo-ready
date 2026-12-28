import dataclasses
import string
import unittest

from repo_ready.d28d_secret_scan_018 import (
    DEFAULT_RULES,
    EntropyRule,
    Finding,
    LineReport,
    PrefixRule,
    ScanReport,
    SecretScanError,
    redaction_marker,
    scan_lines,
    shannon_entropy,
)

# Credential-shaped values are assembled at runtime so no literal is in the source.
AWS_KEY = "AKIA" + "ABCD" * 4
GITHUB_PAT = "ghp_" + "aB3d" * 9
HIGH_ENTROPY = string.ascii_letters[:24]


class TestHappyPath(unittest.TestCase):
    def test_prefix_token_is_redacted(self) -> None:
        report = scan_lines([f"aws_key = {AWS_KEY}  # prod"])
        self.assertEqual(
            report,
            ScanReport(
                (
                    LineReport(
                        1,
                        "aws_key = [REDACTED:aws_access_key]  # prod",
                        (Finding(1, 11, "aws_access_key", 20),),
                    ),
                ),
                0,
            ),
        )
        self.assertFalse(report.clean)

    def test_entropy_token_is_redacted(self) -> None:
        report = scan_lines([f"token: {HIGH_ENTROPY}"])
        self.assertEqual(report.lines[0].text, "token: [REDACTED:high_entropy]")
        self.assertEqual(report.findings, (Finding(1, 8, "high_entropy", 24),))

    def test_multiple_findings_per_line_in_column_order(self) -> None:
        report = scan_lines([f"{GITHUB_PAT} and {AWS_KEY}"])
        self.assertEqual(
            [(f.column, f.rule) for f in report.findings],
            [(1, "github_pat"), (46, "aws_access_key")],
        )
        self.assertEqual(
            report.lines[0].text, "[REDACTED:github_pat] and [REDACTED:aws_access_key]"
        )

    def test_clean_lines_are_omitted(self) -> None:
        report = scan_lines(["nothing here", AWS_KEY, "still nothing"])
        self.assertEqual([line.line_number for line in report.lines], [2])

    def test_raw_secret_never_in_report(self) -> None:
        report = scan_lines([f"a={AWS_KEY}", f"b={GITHUB_PAT}", f"c={HIGH_ENTROPY}"])
        self.assertEqual(len(report.findings), 3)
        for secret in (AWS_KEY, GITHUB_PAT, HIGH_ENTROPY):
            self.assertNotIn(secret, repr(report))

    def test_first_matching_rule_wins(self) -> None:
        rules = (EntropyRule("entropy", 8, 1.0), PrefixRule("aws", "AKIA", 4))
        self.assertEqual(scan_lines([AWS_KEY], rules).findings[0].rule, "entropy")
        self.assertEqual(scan_lines([AWS_KEY], rules[::-1]).findings[0].rule, "aws")

    def test_custom_rules(self) -> None:
        rules = [PrefixRule("demo", "tok-", 3)]
        report = scan_lines(["use tok-abc not tok-ab"], rules)
        self.assertEqual(report.lines[0].text, "use [REDACTED:demo] not tok-ab")

    def test_redaction_marker(self) -> None:
        self.assertEqual(redaction_marker("x"), "[REDACTED:x]")


class TestAllowlist(unittest.TestCase):
    def test_allowlisted_fixture_is_counted_not_reported(self) -> None:
        report = scan_lines([AWS_KEY, f"x {AWS_KEY}"], allowlist={AWS_KEY})
        self.assertEqual(report, ScanReport((), 2))
        self.assertTrue(report.clean)

    def test_allowlist_is_exact_match(self) -> None:
        report = scan_lines([AWS_KEY + "X"], allowlist=[AWS_KEY])
        self.assertEqual(report.allowlisted, 0)
        self.assertEqual(len(report.findings), 1)

    def test_allowlist_entries_that_match_nothing_are_not_counted(self) -> None:
        report = scan_lines(["hunter2 hunter2"], allowlist=("hunter2",))
        self.assertEqual(report, ScanReport((), 0))

    def test_allowlist_accepts_generator(self) -> None:
        report = scan_lines([AWS_KEY], allowlist=(k for k in [AWS_KEY]))
        self.assertEqual(report.allowlisted, 1)


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(scan_lines([]), ScanReport((), 0))
        self.assertEqual(scan_lines(["", "   "]), ScanReport((), 0))

    def test_prefix_body_length_boundary(self) -> None:
        rules = [PrefixRule("aws", "AKIA", 16)]
        self.assertEqual(len(scan_lines([AWS_KEY], rules).findings), 1)
        self.assertEqual(scan_lines([AWS_KEY[:-1]], rules).findings, ())
        self.assertEqual(scan_lines(["AKIA"], rules).findings, ())

    def test_entropy_threshold_boundary(self) -> None:
        sixteen = string.ascii_lowercase[:16]
        self.assertEqual(shannon_entropy(sixteen), 4.0)
        self.assertEqual(len(scan_lines([sixteen], [EntropyRule("e", 16, 4.0)]).findings), 1)
        self.assertEqual(scan_lines([sixteen[:-1]], [EntropyRule("e", 15, 4.0)]).findings, ())
        self.assertEqual(scan_lines([sixteen], [EntropyRule("e", 17, 1.0)]).findings, ())

    def test_low_entropy_long_token_is_ignored(self) -> None:
        self.assertTrue(scan_lines(["a" * 64]).clean)

    def test_shannon_entropy(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertEqual(shannon_entropy("ab"), 1.0)

    def test_token_boundaries_split_on_punctuation(self) -> None:
        report = scan_lines([f'"{AWS_KEY}",{AWS_KEY};'])
        self.assertEqual([f.column for f in report.findings], [2, 24])
        self.assertEqual(
            report.lines[0].text, '"[REDACTED:aws_access_key]",[REDACTED:aws_access_key];'
        )

    def test_equals_padding_stays_with_token(self) -> None:
        report = scan_lines([f"key={HIGH_ENTROPY}=="])
        self.assertEqual(report.findings, (Finding(1, 5, "high_entropy", 26),))
        self.assertEqual(report.lines[0].text, "key=[REDACTED:high_entropy]")

    def test_deterministic_and_tuple_input(self) -> None:
        lines = (f"a {AWS_KEY}", HIGH_ENTROPY, "plain", GITHUB_PAT)
        first = scan_lines(lines)
        self.assertEqual(first, scan_lines(list(lines)))
        self.assertEqual([line.line_number for line in first.lines], [1, 2, 4])

    def test_default_rules_and_results_are_frozen(self) -> None:
        self.assertIsInstance(DEFAULT_RULES, tuple)
        report = scan_lines([AWS_KEY])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.allowlisted = 5  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            DEFAULT_RULES[0].name = "x"  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, message: str, *args: object, **kwargs: object) -> None:
        with self.assertRaises(SecretScanError) as ctx:
            scan_lines(*args, **kwargs)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_lines_must_be_sequence_of_strings(self) -> None:
        self.assert_invalid("lines must be a sequence", "single string")
        self.assert_invalid("lines must be a sequence", b"bytes")
        self.assert_invalid("lines must be a sequence", None)
        self.assert_invalid("lines must be a sequence", iter(["a"]))

    def test_malformed_line_records(self) -> None:
        self.assert_invalid("line 2 is not a string", ["ok", 3])
        self.assert_invalid("line 1 is not a string", [None])
        self.assert_invalid("line 2 contains a line break", ["ok", "a\nb"])
        self.assert_invalid("line 1 contains a line break", ["a\r"])

    def test_rules_validation(self) -> None:
        self.assert_invalid("at least one rule", ["x"], [])
        self.assert_invalid("rules must be a sequence", ["x"], "rule")
        self.assert_invalid("rules must be a sequence", ["x"], [object()])
        self.assert_invalid(
            "duplicate rule name: a",
            ["x"],
            [PrefixRule("a", "p", 1), EntropyRule("a", 1, 1.0)],
        )

    def test_allowlist_validation(self) -> None:
        self.assert_invalid("allowlist must be an iterable", ["x"], allowlist=AWS_KEY)
        self.assert_invalid("allowlist must be an iterable", ["x"], allowlist=5)
        self.assert_invalid("allowlist entries", ["x"], allowlist=[""])
        self.assert_invalid("allowlist entries", ["x"], allowlist=["has space"])
        self.assert_invalid("allowlist entries", ["x"], allowlist=[7])

    def test_prefix_rule_validation(self) -> None:
        for kwargs in (
            {"name": "", "prefix": "p", "min_body_length": 1},
            {"name": "Bad", "prefix": "p", "min_body_length": 1},
            {"name": 3, "prefix": "p", "min_body_length": 1},
            {"name": "ok", "prefix": "", "min_body_length": 1},
            {"name": "ok", "prefix": "a b", "min_body_length": 1},
            {"name": "ok", "prefix": "p", "min_body_length": 0},
            {"name": "ok", "prefix": "p", "min_body_length": True},
            {"name": "ok", "prefix": "p", "min_body_length": 1.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(SecretScanError):
                PrefixRule(**kwargs)  # type: ignore[arg-type]

    def test_entropy_rule_validation(self) -> None:
        for kwargs in (
            {"name": "ok", "min_length": 0, "min_entropy": 1.0},
            {"name": "ok", "min_length": False, "min_entropy": 1.0},
            {"name": "ok", "min_length": 4, "min_entropy": 0},
            {"name": "ok", "min_length": 4, "min_entropy": -1.0},
            {"name": "ok", "min_length": 4, "min_entropy": 8.5},
            {"name": "ok", "min_length": 4, "min_entropy": float("nan")},
            {"name": "ok", "min_length": 4, "min_entropy": True},
            {"name": "ok", "min_length": 4, "min_entropy": "4"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(SecretScanError):
                EntropyRule(**kwargs)  # type: ignore[arg-type]
        self.assertEqual(EntropyRule("ok", 1, 8).min_entropy, 8)


if __name__ == "__main__":
    unittest.main()
