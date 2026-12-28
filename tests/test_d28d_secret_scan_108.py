import math
import string
import unittest

from repo_ready.d28d_secret_scan_108 import (
    DEFAULT_PATTERNS,
    REDACTION_MASK,
    Finding,
    LineReport,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

# Credential-shaped values are assembled at runtime so no literal sits in the source.
AWS_KEY = "AKIA" + string.ascii_uppercase[:16]
GITHUB_TOKEN = "ghp" + "_" + string.ascii_letters[:36]
DEMO = TokenPattern("demo", "tok_", 12, 2.0)
DEMO_TOKEN = "tok_" + "abcdefgh"


class TestTokenPattern(unittest.TestCase):
    def test_accepts_boundary_values(self) -> None:
        TokenPattern("a", "x", 2, 0)
        TokenPattern("edge_9", "x", 512, 8.0)

    def test_rejects_invalid_fields(self) -> None:
        bad_values = [
            (None, "tok_", 12, 2.0),
            ("", "tok_", 12, 2.0),
            ("Demo", "tok_", 12, 2.0),
            ("de mo", "tok_", 12, 2.0),
            ("demo", 7, 12, 2.0),
            ("demo", "", 12, 2.0),
            ("demo", "to k", 12, 2.0),
            ("demo", "tok_", 4, 2.0),
            ("demo", "tok_", 513, 2.0),
            ("demo", "tok_", 12, -0.1),
            ("demo", "tok_", 12, 8.1),
            ("demo", "tok_", 12, math.nan),
            ("demo", "tok_", 12, math.inf),
        ]
        for args in bad_values:
            with self.subTest(args=args), self.assertRaises(ValueError):
                TokenPattern(*args)

    def test_rejects_wrong_types(self) -> None:
        bad_types = [
            ("demo", "tok_", 12.0, 2.0),
            ("demo", "tok_", True, 2.0),
            ("demo", "tok_", 12, "2"),
            ("demo", "tok_", 12, False),
        ]
        for args in bad_types:
            with self.subTest(args=args), self.assertRaises(TypeError):
                TokenPattern(*args)


class TestShannonEntropy(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertAlmostEqual(shannon_entropy("ab"), 1.0)
        self.assertAlmostEqual(shannon_entropy(string.ascii_uppercase[:16]), 4.0)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            shannon_entropy(b"ab")


class TestScanLines(unittest.TestCase):
    def test_default_patterns_detect_and_redact(self) -> None:
        lines = ["clean line", f"aws = {AWS_KEY}", f"token: {GITHUB_TOKEN} end"]
        self.assertEqual(
            scan_lines(lines),
            (
                LineReport(2, "aws = AKIA" + REDACTION_MASK, (Finding("aws_access_key", 7, 20),)),
                LineReport(
                    3,
                    "token: ghp_" + REDACTION_MASK + " end",
                    (Finding("github_token", 8, 40),),
                ),
            ),
        )

    def test_reports_never_contain_the_secret(self) -> None:
        reports = scan_lines([f"{AWS_KEY} {GITHUB_TOKEN}"])
        self.assertNotIn(AWS_KEY, repr(reports))
        self.assertNotIn(GITHUB_TOKEN, repr(reports))

    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_lines([]), ())
        self.assertEqual(scan_lines(["", "   "]), ())
        self.assertEqual(scan_lines([AWS_KEY], patterns=()), ())

    def test_length_boundary(self) -> None:
        self.assertEqual(scan_lines([DEMO_TOKEN], patterns=[DEMO])[0].findings, (Finding("demo", 1, 12),))
        self.assertEqual(scan_lines([DEMO_TOKEN[:-1]], patterns=[DEMO]), ())

    def test_entropy_boundary(self) -> None:
        exact = TokenPattern("demo", "tok_", 8, 2.0)
        self.assertEqual(len(scan_lines(["tok_abcd"], patterns=[exact])), 1)
        self.assertEqual(scan_lines(["tok_aabb"], patterns=[exact]), ())

    def test_prefix_must_start_token(self) -> None:
        self.assertEqual(scan_lines(["x" + DEMO_TOKEN], patterns=[DEMO]), ())

    def test_allowlisted_fixtures_are_skipped(self) -> None:
        other = "tok_" + "zyxwvuts"
        reports = scan_lines([f"{DEMO_TOKEN} {other}"], patterns=[DEMO], allowlist={DEMO_TOKEN})
        self.assertEqual(
            reports,
            (LineReport(1, f"{DEMO_TOKEN} tok_{REDACTION_MASK}", (Finding("demo", 14, 12),)),),
        )
        self.assertEqual(scan_lines([DEMO_TOKEN], patterns=[DEMO], allowlist=iter([DEMO_TOKEN])), ())

    def test_multiple_findings_in_column_order(self) -> None:
        line = f"a={DEMO_TOKEN};b={DEMO_TOKEN}"
        report = scan_lines([line], patterns=[DEMO])[0]
        self.assertEqual(report.findings, (Finding("demo", 3, 12), Finding("demo", 18, 12)))
        self.assertEqual(report.redacted_line, f"a=tok_{REDACTION_MASK};b=tok_{REDACTION_MASK}")

    def test_trailing_padding_is_part_of_token(self) -> None:
        report = scan_lines([f"key={DEMO_TOKEN}== ok"], patterns=[DEMO])[0]
        self.assertEqual(report.findings, (Finding("demo", 5, 14),))
        self.assertEqual(report.redacted_line, f"key=tok_{REDACTION_MASK} ok")

    def test_longest_prefix_wins_regardless_of_order(self) -> None:
        short = TokenPattern("short", "tok_", 12, 2.0)
        long = TokenPattern("long", "tok_live_", 12, 2.0)
        token = "tok_live_" + "abcdefgh"
        for patterns in ([short, long], [long, short]):
            with self.subTest(patterns=patterns):
                report = scan_lines([token], patterns=patterns)[0]
                self.assertEqual(report.findings, (Finding("long", 1, len(token)),))
                self.assertEqual(report.redacted_line, "tok_live_" + REDACTION_MASK)

    def test_falls_back_to_shorter_prefix(self) -> None:
        short = TokenPattern("short", "tok_", 12, 2.0)
        long = TokenPattern("long", "tok_live_", 40, 2.0)
        token = "tok_live_" + "abcdefgh"
        self.assertEqual(scan_lines([token], patterns=[long, short])[0].findings, (Finding("short", 1, 17),))

    def test_is_deterministic(self) -> None:
        lines = [f"{AWS_KEY}", "nothing", f"x {GITHUB_TOKEN}"]
        self.assertEqual(scan_lines(lines), scan_lines(tuple(lines)))
        self.assertEqual([r.line_number for r in scan_lines(lines)], [1, 3])

    def test_default_patterns_are_valid(self) -> None:
        self.assertEqual(len({p.name for p in DEFAULT_PATTERNS}), len(DEFAULT_PATTERNS))

    def test_rejects_malformed_lines(self) -> None:
        for lines in ("single string", b"bytes", None, {"a"}):
            with self.subTest(lines=lines), self.assertRaises(TypeError):
                scan_lines(lines)
        with self.assertRaises(TypeError):
            scan_lines(["ok", 3])
        for line in ("a\nb", "a\r"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                scan_lines(["ok", line])

    def test_rejects_bad_patterns(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([], patterns=DEMO)
        with self.assertRaises(TypeError):
            scan_lines([], patterns=["tok_"])
        with self.assertRaises(ValueError):
            scan_lines([], patterns=[DEMO, TokenPattern("demo", "other_", 12, 2.0)])
        with self.assertRaises(ValueError):
            scan_lines([], patterns=[DEMO, TokenPattern("other", "tok_", 20, 1.0)])

    def test_rejects_bad_allowlist(self) -> None:
        for allowlist in ("tok_", None, [3]):
            with self.subTest(allowlist=allowlist), self.assertRaises(TypeError):
                scan_lines([], allowlist=allowlist)
        for allowlist in ([""], ["a b"]):
            with self.subTest(allowlist=allowlist), self.assertRaises(ValueError):
                scan_lines([], allowlist=allowlist)


if __name__ == "__main__":
    unittest.main()
