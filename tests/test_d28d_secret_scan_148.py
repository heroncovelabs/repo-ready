import unittest

from repo_ready.d28d_secret_scan_148 import (
    DEFAULT_PATTERNS,
    REDACTION_MASK,
    Finding,
    LineReport,
    SecretScanError,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

# Credential-shaped values are assembled from parts so no literal appears in source.
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GITHUB_TOKEN = "ghp_" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1dF2gH4"
DEMO = TokenPattern("demo", "tok_", 12, 2.0)
DEMO_TOKEN = "tok_" + "a1b2c3d4"


class TestShannonEntropy(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertEqual(shannon_entropy("ab"), 1.0)
        self.assertEqual(shannon_entropy("abcd"), 2.0)


class TestTokenPattern(unittest.TestCase):
    def test_matches_on_prefix_length_and_entropy(self) -> None:
        self.assertTrue(DEMO.matches(DEMO_TOKEN))
        self.assertFalse(DEMO.matches("xok_" + "a1b2c3d4"))
        self.assertFalse(DEMO.matches("tok_" + "a1b2c3d"))
        self.assertFalse(DEMO.matches("tok_" + "aaaaaaaa"))

    def test_boundary_length_and_entropy_are_inclusive(self) -> None:
        pattern = TokenPattern("edge", "p_", 6, 2.0)
        self.assertTrue(pattern.matches("p_abcd"))
        self.assertFalse(pattern.matches("p_abc"))
        self.assertTrue(TokenPattern("zero", "p_", 3).matches("p_aaaa"))

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            {"name": ""},
            {"name": "Bad Name"},
            {"name": 7},
            {"prefix": ""},
            {"prefix": "has space"},
            {"prefix": None},
            {"min_length": 4},
            {"min_length": True},
            {"min_length": 12.0},
            {"min_entropy": -0.1},
            {"min_entropy": 8.5},
            {"min_entropy": float("nan")},
            {"min_entropy": True},
            {"min_entropy": "3"},
        ]
        for overrides in bad:
            kwargs = {"name": "demo", "prefix": "tok_", "min_length": 12, "min_entropy": 2.0}
            kwargs.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(SecretScanError):
                TokenPattern(**kwargs)


class TestScanLines(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_lines([]), [])
        self.assertEqual(scan_lines(["", "   "]), [])
        self.assertEqual(scan_lines(("nothing to see",), [DEMO]), [])

    def test_default_patterns_report_redacted_lines(self) -> None:
        lines = ["config:", f"aws = {AWS_KEY}", f"token={GITHUB_TOKEN};"]
        reports = scan_lines(lines)
        self.assertEqual(
            reports,
            [
                LineReport(2, "aws = AKIA" + REDACTION_MASK, (Finding("aws_access_key", 7, 20, "AKIA****"),)),
                LineReport(3, "token=ghp_****;", (Finding("github_pat", 7, 40, "ghp_****"),)),
            ],
        )
        for report in reports:
            self.assertNotIn(AWS_KEY, report.redacted_line)
            self.assertNotIn(GITHUB_TOKEN, report.redacted_line)

    def test_multiple_findings_ordered_by_column(self) -> None:
        other = "tok_" + "z9y8x7w6"
        reports = scan_lines([f"{other} and {DEMO_TOKEN} end"], [DEMO])
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].redacted_line, "tok_**** and tok_**** end")
        self.assertEqual([f.column for f in reports[0].findings], [1, 18])

    def test_low_entropy_and_short_tokens_are_ignored(self) -> None:
        lines = ["tok_" + "aaaaaaaa", "tok_" + "ab", "prefix_tok_" + "a1b2c3d4"]
        self.assertEqual(scan_lines(lines, [DEMO]), [])

    def test_allowlisted_fixtures_are_skipped(self) -> None:
        other = "tok_" + "q1w2e3r4"
        reports = scan_lines([f"{DEMO_TOKEN} {other}"], [DEMO], allowlist={DEMO_TOKEN})
        self.assertEqual(reports, [LineReport(1, f"{DEMO_TOKEN} tok_****", (Finding("demo", 14, 12, "tok_****"),))])
        self.assertEqual(scan_lines([DEMO_TOKEN], [DEMO], allowlist=iter([DEMO_TOKEN])), [])

    def test_longest_prefix_wins_deterministically(self) -> None:
        generic = TokenPattern("generic", "sk_", 10, 0.0)
        live = TokenPattern("live", "sk_live_", 12, 0.0)
        token = "sk_live_" + "abcd1234"
        for patterns in ([generic, live], [live, generic]):
            with self.subTest(order=[p.name for p in patterns]):
                (report,) = scan_lines([token], patterns)
                self.assertEqual(report.findings, (Finding("live", 1, 16, "sk_live_****"),))

    def test_equal_prefix_ties_break_by_name(self) -> None:
        beta = TokenPattern("beta", "tok_", 12)
        alpha = TokenPattern("alpha", "tok_", 12)
        (report,) = scan_lines([DEMO_TOKEN], [beta, alpha])
        self.assertEqual(report.findings[0].pattern, "alpha")

    def test_is_deterministic(self) -> None:
        lines = [f"a {DEMO_TOKEN}", "b", f"{DEMO_TOKEN} c"]
        first = scan_lines(lines, [DEMO])
        self.assertEqual(first, scan_lines(list(lines), [DEMO]))
        self.assertEqual([r.line_number for r in first], [1, 3])

    def test_rejects_malformed_lines(self) -> None:
        for lines in ("single string", b"bytes", None, 5, {"a"}, ["ok", 3], ["ok", None], ["a\nb"], ["a\rb"]):
            with self.subTest(lines=lines), self.assertRaises(SecretScanError):
                scan_lines(lines, [DEMO])

    def test_rejects_malformed_patterns(self) -> None:
        for patterns in ([], "tok_", None, [DEMO, "x"], [DEMO, TokenPattern("demo", "abc_", 8)]):
            with self.subTest(patterns=patterns), self.assertRaises(SecretScanError):
                scan_lines(["x"], patterns)

    def test_rejects_malformed_allowlist(self) -> None:
        for allowlist in ("tok_", b"x", None, 5, [""], [DEMO_TOKEN, 3]):
            with self.subTest(allowlist=allowlist), self.assertRaises(SecretScanError):
                scan_lines(["x"], [DEMO], allowlist=allowlist)

    def test_default_patterns_are_unique(self) -> None:
        names = [p.name for p in DEFAULT_PATTERNS]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
