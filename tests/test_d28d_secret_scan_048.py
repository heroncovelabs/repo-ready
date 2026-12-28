import math
import unittest

from repo_ready.d28d_secret_scan_048 import (
    DEFAULT_PATTERNS,
    REDACTION_MASK,
    Finding,
    LineReport,
    SecretScanError,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

DEMO = TokenPattern("demo_token", "tok_", 12, 2.0)
# Fixture values are assembled from parts so no full literal sits in source.
SECRET = "tok_" + "a1b2c3d4"
OTHER = "tok_" + "zyxwvuts"
LOW_ENTROPY = "tok_" + "a" * 8


class ShannonEntropyTests(unittest.TestCase):
    def test_empty_string_is_zero(self):
        self.assertEqual(shannon_entropy(""), 0.0)

    def test_single_symbol_is_zero(self):
        self.assertEqual(shannon_entropy("aaaa"), 0.0)

    def test_uniform_symbols(self):
        self.assertAlmostEqual(shannon_entropy("abcd"), 2.0)
        self.assertAlmostEqual(shannon_entropy("abcdefgh"), 3.0)


class TokenPatternTests(unittest.TestCase):
    def test_matches_requires_prefix_length_and_entropy(self):
        self.assertTrue(DEMO.matches(SECRET))
        self.assertFalse(DEMO.matches("key_" + "a1b2c3d4"))
        self.assertFalse(DEMO.matches("tok_" + "a1b2c3d"))
        self.assertFalse(DEMO.matches(LOW_ENTROPY))

    def test_boundary_length_and_entropy_are_inclusive(self):
        pattern = TokenPattern("edge", "p_", 6, 2.0)
        self.assertTrue(pattern.matches("p_" + "abcd"))
        self.assertFalse(pattern.matches("p_" + "abc"))
        self.assertFalse(pattern.matches("p_" + "abca"))

    def test_zero_entropy_floor_accepts_repetitive_body(self):
        self.assertTrue(TokenPattern("flat", "x_", 4, 0).matches("x_" + "aa"))

    def test_invalid_patterns_raise(self):
        cases = [
            ("", "tok_", 12, 2.0),
            ("Bad-Name", "tok_", 12, 2.0),
            (None, "tok_", 12, 2.0),
            ("demo", "", 12, 2.0),
            ("demo", "to k", 12, 2.0),
            ("demo", 5, 12, 2.0),
            ("demo", "tok_", 4, 2.0),
            ("demo", "tok_", 12.0, 2.0),
            ("demo", "tok_", True, 2.0),
            ("demo", "tok_", 12, -0.1),
            ("demo", "tok_", 12, math.nan),
            ("demo", "tok_", 12, math.inf),
            ("demo", "tok_", 12, "2"),
            ("demo", "tok_", 12, False),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(SecretScanError):
                TokenPattern(*args)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(SecretScanError, ValueError))


class ScanLinesTests(unittest.TestCase):
    def test_empty_input_returns_empty_tuple(self):
        self.assertEqual(scan_lines([], [DEMO]), ())
        self.assertEqual(scan_lines([""], [DEMO]), ())

    def test_clean_lines_report_nothing(self):
        self.assertEqual(scan_lines(["hello world", LOW_ENTROPY], [DEMO]), ())

    def test_single_finding_is_redacted(self):
        reports = scan_lines(["safe", f"key = {SECRET};"], [DEMO])
        redacted = "tok_" + REDACTION_MASK
        self.assertEqual(
            reports,
            (
                LineReport(
                    line_number=2,
                    redacted_line=f"key = {redacted};",
                    findings=(Finding(2, 7, "demo_token", redacted),),
                ),
            ),
        )
        self.assertNotIn(SECRET, repr(reports))

    def test_multiple_findings_are_ordered_by_column(self):
        reports = scan_lines([f"{OTHER} {SECRET}"], [DEMO])
        self.assertEqual(len(reports), 1)
        self.assertEqual([f.column for f in reports[0].findings], [1, 14])
        mask = "tok_" + REDACTION_MASK
        self.assertEqual(reports[0].redacted_line, f"{mask} {mask}")

    def test_reports_follow_line_order(self):
        reports = scan_lines([SECRET, "none", OTHER], [DEMO])
        self.assertEqual([r.line_number for r in reports], [1, 3])

    def test_allowlisted_fixture_is_skipped(self):
        reports = scan_lines([f"{SECRET} {OTHER}"], [DEMO], allowlist=[SECRET])
        self.assertEqual(len(reports[0].findings), 1)
        self.assertEqual(reports[0].findings[0].column, len(SECRET) + 2)
        self.assertTrue(reports[0].redacted_line.startswith(SECRET + " "))

    def test_allowlist_requires_exact_token(self):
        reports = scan_lines([SECRET], [DEMO], allowlist=[SECRET[:-1]])
        self.assertEqual(len(reports), 1)

    def test_allowlist_accepts_any_iterable(self):
        self.assertEqual(scan_lines([SECRET], [DEMO], allowlist=iter([SECRET])), ())

    def test_first_matching_pattern_wins(self):
        broad = TokenPattern("broad", "t", 5, 0.0)
        reports = scan_lines([SECRET], [broad, DEMO])
        self.assertEqual(reports[0].findings[0].pattern, "broad")
        self.assertEqual(reports[0].redacted_line, "t" + REDACTION_MASK)
        reports = scan_lines([SECRET], [DEMO, broad])
        self.assertEqual(reports[0].findings[0].pattern, "demo_token")

    def test_token_boundaries_are_respected(self):
        self.assertEqual(scan_lines(["x" + SECRET], [DEMO]), ())
        reports = scan_lines([f'"{SECRET}"'], [DEMO])
        self.assertEqual(reports[0].findings[0].column, 2)

    def test_default_patterns_detect_aws_style_key(self):
        key = "AKIA" + "ABCDEFGHIJKLMNOP"
        reports = scan_lines([f"aws_key={key}"])
        self.assertEqual(reports[0].findings[0].pattern, "aws_access_key")
        self.assertEqual(reports[0].redacted_line, "aws_key=AKIA" + REDACTION_MASK)
        self.assertEqual(scan_lines(["AKIA" + "A" * 16]), ())

    def test_default_pattern_names_are_unique(self):
        names = [p.name for p in DEFAULT_PATTERNS]
        self.assertEqual(len(names), len(set(names)))

    def test_results_are_deterministic(self):
        lines = [f"{SECRET} {OTHER}", SECRET]
        self.assertEqual(scan_lines(lines, [DEMO]), scan_lines(tuple(lines), [DEMO]))

    def test_invalid_lines_raise(self):
        for lines in ["text", b"text", None, 5, {"a"}, [1], ["ok", None], ["a\nb"], ["a\rb"]]:
            with self.subTest(lines=lines), self.assertRaises(SecretScanError):
                scan_lines(lines, [DEMO])

    def test_invalid_patterns_raise(self):
        for patterns in [[], (), "demo", None, [DEMO, "x"], [DEMO, DEMO]]:
            with self.subTest(patterns=patterns), self.assertRaises(SecretScanError):
                scan_lines(["x"], patterns)

    def test_invalid_allowlist_raises(self):
        for allowlist in ["tok", b"tok", None, 7, [""], [None], [SECRET, 3]]:
            with self.subTest(allowlist=allowlist), self.assertRaises(SecretScanError):
                scan_lines(["x"], [DEMO], allowlist=allowlist)


if __name__ == "__main__":
    unittest.main()
