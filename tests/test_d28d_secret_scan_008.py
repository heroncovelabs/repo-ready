import math
import unittest

from repo_ready.d28d_secret_scan_008 import (
    REDACTION_MASK,
    Finding,
    LineReport,
    SecretScanError,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

# Invented, non-credential shapes: a "tok_" prefix and a 16-distinct-character body.
BODY = "abcdefghijklmnop"
TOKEN = "tok_" + BODY
DEMO = TokenPattern("demo_token", "tok_", 16, 3.5)
ENTROPY_ONLY = TokenPattern("high_entropy", "", 24, 4.5)


class TestShannonEntropy(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertAlmostEqual(shannon_entropy("ab"), 1.0)
        self.assertAlmostEqual(shannon_entropy(BODY), 4.0)


class TestTokenPattern(unittest.TestCase):
    def test_matches_prefix_length_and_entropy(self) -> None:
        self.assertTrue(DEMO.matches(TOKEN))
        self.assertFalse(DEMO.matches("key_" + BODY))
        self.assertFalse(DEMO.matches("tok_" + BODY[:-1]))
        self.assertFalse(DEMO.matches("tok_" + "a" * 32))

    def test_boundary_values_are_inclusive(self) -> None:
        exact = TokenPattern("exact", "x_", 4, 2.0)
        self.assertTrue(exact.matches("x_abcd"))
        self.assertFalse(exact.matches("x_abc"))
        self.assertFalse(exact.matches("x_abca"))
        self.assertTrue(TokenPattern("zero", "x_", 1, 0).matches("x_a"))

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            ("", "tok_", 16, 3.5),
            ("Demo", "tok_", 16, 3.5),
            ("1demo", "tok_", 16, 3.5),
            (None, "tok_", 16, 3.5),
            ("demo", "tok :", 16, 3.5),
            ("demo", None, 16, 3.5),
            ("demo", "tok_", 0, 3.5),
            ("demo", "tok_", -1, 3.5),
            ("demo", "tok_", True, 3.5),
            ("demo", "tok_", 1.5, 3.5),
            ("demo", "tok_", 16, -0.1),
            ("demo", "tok_", 16, math.nan),
            ("demo", "tok_", 16, math.inf),
            ("demo", "tok_", 16, False),
            ("demo", "tok_", 16, "3.5"),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(SecretScanError):
                TokenPattern(*args)


class TestScanLines(unittest.TestCase):
    def test_reports_redacted_line(self) -> None:
        reports = scan_lines(["clean", f"api = {TOKEN}  # demo", "also clean"], [DEMO])
        self.assertEqual(
            reports,
            [LineReport(2, "api = tok_" + REDACTION_MASK + "  # demo", (Finding("demo_token", 7),))],
        )
        self.assertNotIn(BODY, reports[0].redacted_line)

    def test_multiple_findings_ordered_by_line_and_column(self) -> None:
        wide = "".join(chr(c) for c in range(ord("A"), ord("Z") + 1))
        lines = [f"{wide} {TOKEN}", "", f"{TOKEN},{TOKEN}"]
        reports = scan_lines(lines, [DEMO, ENTROPY_ONLY])
        self.assertEqual([r.line_number for r in reports], [1, 3])
        self.assertEqual(
            reports[0].findings,
            (Finding("high_entropy", 1), Finding("demo_token", 28)),
        )
        self.assertEqual(reports[0].redacted_line, f"{REDACTION_MASK} tok_{REDACTION_MASK}")
        self.assertEqual(
            reports[1].findings,
            (Finding("demo_token", 1), Finding("demo_token", 22)),
        )
        self.assertEqual(reports[1].redacted_line, f"tok_{REDACTION_MASK},tok_{REDACTION_MASK}")

    def test_first_matching_pattern_wins(self) -> None:
        loose = TokenPattern("loose", "tok", 1, 0)
        self.assertEqual(scan_lines([TOKEN], [loose, DEMO])[0].findings, (Finding("loose", 1),))
        self.assertEqual(scan_lines([TOKEN], [DEMO, loose])[0].findings, (Finding("demo_token", 1),))

    def test_allowlisted_fixtures_are_skipped(self) -> None:
        other = "tok_" + BODY[::-1]
        reports = scan_lines([TOKEN, f"{TOKEN} {other}"], [DEMO], allowlist=[TOKEN])
        self.assertEqual(reports, [LineReport(2, f"{TOKEN} tok_{REDACTION_MASK}", (Finding("demo_token", 22),))])
        self.assertEqual(scan_lines([TOKEN], [DEMO], allowlist={TOKEN}), [])
        self.assertEqual(scan_lines([TOKEN], [DEMO], allowlist=iter([TOKEN])), [])

    def test_low_entropy_and_short_tokens_ignored(self) -> None:
        lines = ["tok_" + "ab" * 8, "tok_abc", "Bearer tok_", "prefix" + TOKEN]
        self.assertEqual(scan_lines(lines, [DEMO]), [])

    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_lines([], [DEMO]), [])
        self.assertEqual(scan_lines(("", "   "), [DEMO]), [])

    def test_is_deterministic_and_does_not_mutate(self) -> None:
        lines = [TOKEN, "x", TOKEN]
        patterns = [DEMO]
        self.assertEqual(scan_lines(lines, patterns), scan_lines(lines, patterns))
        self.assertEqual(lines, [TOKEN, "x", TOKEN])

    def test_rejects_malformed_lines(self) -> None:
        for lines in ("tok_line", b"tok_line", None, 5, ["ok", 3], ["ok", None], ["a\nb"], ["a\rb"]):
            with self.subTest(lines=lines), self.assertRaises(SecretScanError):
                scan_lines(lines, [DEMO])

    def test_rejects_malformed_patterns(self) -> None:
        for patterns in ([], (), None, "demo", [DEMO, DEMO], [DEMO, "demo"], {DEMO}):
            with self.subTest(patterns=patterns), self.assertRaises(SecretScanError):
                scan_lines(["x"], patterns)

    def test_rejects_malformed_allowlist(self) -> None:
        for allowlist in ("tok", b"tok", None, 3, [""], [None], [["tok"]]):
            with self.subTest(allowlist=allowlist), self.assertRaises(SecretScanError):
                scan_lines(["x"], [DEMO], allowlist=allowlist)


if __name__ == "__main__":
    unittest.main()
