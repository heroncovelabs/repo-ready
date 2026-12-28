import dataclasses
import math
import string
import unittest

from repo_ready.d28d_secret_scan_098 import (
    REDACTION_MASK,
    Finding,
    LineReport,
    SecretScanError,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

# Synthetic, obviously fake token bodies: 16 distinct characters (4.0 bits/char)
# and a single repeated character (0.0 bits/char).
HIGH_BODY = string.ascii_letters[:16]
LOW_BODY = "a" * 16

TOK = TokenPattern("tok", "tok_", min_length=20, min_entropy=3.5)
KEY = TokenPattern("key", "key-", min_length=12, min_entropy=2.0)


class TestShannonEntropy(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)

    def test_uniform_and_repeated(self) -> None:
        self.assertEqual(shannon_entropy(LOW_BODY), 0.0)
        self.assertTrue(math.isclose(shannon_entropy(HIGH_BODY), 4.0))
        self.assertTrue(math.isclose(shannon_entropy("ab"), 1.0))


class TestTokenPattern(unittest.TestCase):
    def test_matches_requires_prefix_length_and_entropy(self) -> None:
        self.assertTrue(TOK.matches("tok_" + HIGH_BODY))
        self.assertFalse(TOK.matches("tik_" + HIGH_BODY))
        self.assertFalse(TOK.matches("tok_" + LOW_BODY))
        self.assertFalse(TOK.matches("tok_" + HIGH_BODY[:15]))

    def test_boundary_length_and_entropy_are_inclusive(self) -> None:
        pattern = TokenPattern("p", "p_", min_length=4, min_entropy=1.0)
        self.assertTrue(pattern.matches("p_ab"))
        self.assertFalse(pattern.matches("p_a"))
        self.assertFalse(pattern.matches("p_aa"))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            TOK.prefix = "x"  # type: ignore[misc]

    def test_invalid_definitions(self) -> None:
        cases = [
            ("", "p_", 5, 1.0),
            ("   ", "p_", 5, 1.0),
            (None, "p_", 5, 1.0),
            ("p", "", 5, 1.0),
            ("p", "p q", 5, 1.0),
            ("p", 7, 5, 1.0),
            ("p", "p_", 2, 1.0),
            ("p", "p_", 5.0, 1.0),
            ("p", "p_", True, 1.0),
            ("p", "p_", 5, -0.1),
            ("p", "p_", 5, math.nan),
            ("p", "p_", 5, math.inf),
            ("p", "p_", 5, True),
            ("p", "p_", 5, "1"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(SecretScanError):
                TokenPattern(*args)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SecretScanError, ValueError))


class TestScanLines(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_lines([], [TOK]), ())
        self.assertEqual(scan_lines(["", "   "], [TOK]), ())
        self.assertEqual(scan_lines(["tok_" + HIGH_BODY], []), ())

    def test_reports_redacted_line(self) -> None:
        secret = "tok_" + HIGH_BODY
        reports = scan_lines(["clean line", f"export TOKEN={secret} # note"], [TOK])
        self.assertEqual(
            reports,
            (LineReport(2, f"export TOKEN=tok_{REDACTION_MASK} # note", (Finding("tok", 14),)),),
        )
        self.assertNotIn(HIGH_BODY, reports[0].redacted_line)

    def test_low_entropy_and_short_tokens_ignored(self) -> None:
        lines = ["tok_" + LOW_BODY, "tok_" + HIGH_BODY[:10], "plain words only"]
        self.assertEqual(scan_lines(lines, [TOK]), ())

    def test_prefix_must_start_token(self) -> None:
        self.assertEqual(scan_lines(["xtok_" + HIGH_BODY], [TOK]), ())

    def test_multiple_findings_on_one_line_in_column_order(self) -> None:
        line = f"a=key-{HIGH_BODY[:8]} b=tok_{HIGH_BODY}"
        (report,) = scan_lines([line], [TOK, KEY])
        self.assertEqual(report.findings, (Finding("key", 3), Finding("tok", 18)))
        self.assertEqual(report.redacted_line, f"a=key-{REDACTION_MASK} b=tok_{REDACTION_MASK}")

    def test_allowlisted_fixture_is_skipped(self) -> None:
        fixture = "tok_" + HIGH_BODY
        other = "tok_" + HIGH_BODY[::-1]
        reports = scan_lines([fixture, f"{fixture} {other}"], [TOK], allowlist=[fixture])
        self.assertEqual(
            reports,
            (LineReport(2, f"{fixture} tok_{REDACTION_MASK}", (Finding("tok", 22),)),),
        )

    def test_allowlist_accepts_any_iterable(self) -> None:
        fixture = "tok_" + HIGH_BODY
        self.assertEqual(scan_lines([fixture], [TOK], allowlist=iter([fixture])), ())
        self.assertEqual(scan_lines([fixture], [TOK], allowlist=frozenset({fixture})), ())

    def test_first_matching_pattern_wins(self) -> None:
        broad = TokenPattern("broad", "to", min_length=10, min_entropy=0.0)
        line = "tok_" + HIGH_BODY
        self.assertEqual(scan_lines([line], [TOK, broad])[0].findings, (Finding("tok", 1),))
        self.assertEqual(scan_lines([line], [broad, TOK])[0].findings, (Finding("broad", 1),))
        self.assertEqual(scan_lines([line], [broad])[0].redacted_line, "to" + REDACTION_MASK)

    def test_deterministic_and_ordered_by_line(self) -> None:
        lines = [f"tok_{HIGH_BODY}", "nothing", f"key-{HIGH_BODY}", f"tok_{HIGH_BODY[::-1]}"]
        first = scan_lines(lines, [TOK, KEY])
        self.assertEqual(first, scan_lines(tuple(lines), [TOK, KEY]))
        self.assertEqual([r.line_number for r in first], [1, 3, 4])

    def test_reports_are_frozen(self) -> None:
        (report,) = scan_lines(["tok_" + HIGH_BODY], [TOK])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.line_number = 9  # type: ignore[misc]


class TestScanLinesValidation(unittest.TestCase):
    def test_invalid_lines(self) -> None:
        for lines in ("tok_line", b"bytes", None, 5, {"a"}, ["ok", 3], ["a\nb"], ["a\rb"]):
            with self.subTest(lines=lines), self.assertRaises(SecretScanError):
                scan_lines(lines, [TOK])  # type: ignore[arg-type]

    def test_invalid_patterns(self) -> None:
        for patterns in (None, "tok", TOK, [TOK, "key"], [TOK, TOK]):
            with self.subTest(patterns=patterns), self.assertRaises(SecretScanError):
                scan_lines(["x"], patterns)  # type: ignore[arg-type]

    def test_duplicate_pattern_name_message(self) -> None:
        clone = TokenPattern("tok", "other_", min_length=10, min_entropy=0.0)
        with self.assertRaisesRegex(SecretScanError, "duplicate pattern name 'tok'"):
            scan_lines(["x"], [TOK, clone])

    def test_invalid_allowlist(self) -> None:
        for allowlist in ("fixture", b"fixture", None, 3, [""], ["ok", 7]):
            with self.subTest(allowlist=allowlist), self.assertRaises(SecretScanError):
                scan_lines(["x"], [TOK], allowlist=allowlist)  # type: ignore[arg-type]

    def test_error_does_not_leak_line_contents(self) -> None:
        secret = "tok_" + HIGH_BODY
        with self.assertRaises(SecretScanError) as ctx:
            scan_lines([secret + "\n"], [TOK])
        self.assertNotIn(secret, str(ctx.exception))
        self.assertEqual(str(ctx.exception), "line 1 contains a line break")


if __name__ == "__main__":
    unittest.main()
