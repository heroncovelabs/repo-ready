import dataclasses
import math
import unittest

from repo_ready.d28d_secret_scan_158 import (
    REDACTION_MASK,
    Finding,
    LineReport,
    SecretScanError,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

# Stand-in token bodies; prefixes are invented so no realistic credential appears.
HIGH = "Zq8Lw3Rt" + "6Yp1Nx4K"  # 16 distinct characters -> 4.0 bits/char
LOW = "a" * 16  # 0.0 bits/char
TOK = TokenPattern("tok", "tok_", min_body_length=16, min_entropy=3.5)
TOK_LIVE = TokenPattern("tok_live", "tok_live_", min_body_length=8, min_entropy=3.0)


class TestEntropy(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertAlmostEqual(shannon_entropy("ab"), 1.0)
        self.assertAlmostEqual(shannon_entropy(HIGH), 4.0)


class TestScanHappyPath(unittest.TestCase):
    def test_reports_and_redacts_match(self) -> None:
        line = f"token = tok_{HIGH}  # config"
        reports = scan_lines(["clean line", line], [TOK])
        self.assertEqual(
            reports,
            (LineReport(2, (Finding(9, "tok"),), f"token = tok_{REDACTION_MASK}  # config"),),
        )
        self.assertNotIn(HIGH, reports[0].redacted_line)

    def test_multiple_findings_on_one_line_in_column_order(self) -> None:
        other = HIGH[::-1]
        line = f"a: tok_{HIGH}, b: tok_{other}"
        (report,) = scan_lines([line], [TOK])
        self.assertEqual([f.column for f in report.findings], [4, line.index("tok_", 4) + 1])
        self.assertEqual(report.redacted_line, "a: tok_****, b: tok_****")

    def test_longest_prefix_wins(self) -> None:
        body = "Xy7Kp2Qm" + "Vw9Rs4Tn"
        (report,) = scan_lines([f"tok_live_{body}"], [TOK, TOK_LIVE])
        self.assertEqual(report.findings, (Finding(1, "tok_live"),))
        self.assertEqual(report.redacted_line, "tok_live_****")

    def test_equal_prefix_ties_broken_by_name(self) -> None:
        a = TokenPattern("beta", "tok_", 4)
        b = TokenPattern("alpha", "tok_", 4)
        (report,) = scan_lines([f"tok_{HIGH}"], [a, b])
        self.assertEqual(report.findings[0].pattern, "alpha")

    def test_allowlisted_fixture_is_skipped(self) -> None:
        fixture = f"tok_{HIGH}"
        other = f"tok_{HIGH[::-1]}"
        (report,) = scan_lines([f"{fixture} {other}"], [TOK], allowlist=[fixture])
        self.assertEqual(report.findings, (Finding(len(fixture) + 2, "tok"),))
        self.assertEqual(report.redacted_line, f"{fixture} tok_****")

    def test_fully_allowlisted_line_is_omitted(self) -> None:
        fixture = f"tok_{HIGH}"
        self.assertEqual(scan_lines([fixture], [TOK], allowlist={fixture}), ())

    def test_deterministic_and_frozen(self) -> None:
        lines = [f"x tok_{HIGH}", "y", f"tok_{HIGH} z"]
        first = scan_lines(lines, [TOK, TOK_LIVE])
        self.assertEqual(first, scan_lines(lines, [TOK_LIVE, TOK]))
        self.assertEqual([r.line_number for r in first], [1, 3])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first[0].line_number = 9  # type: ignore[misc]


class TestScanEdgeCases(unittest.TestCase):
    def test_empty_lines(self) -> None:
        self.assertEqual(scan_lines([], [TOK]), ())
        self.assertEqual(scan_lines(["", "   "], [TOK]), ())

    def test_low_entropy_body_ignored(self) -> None:
        self.assertEqual(scan_lines([f"tok_{LOW}"], [TOK]), ())

    def test_body_length_boundary(self) -> None:
        pattern = TokenPattern("tok", "tok_", min_body_length=16)
        self.assertEqual(len(scan_lines([f"tok_{HIGH}"], [pattern])), 1)
        self.assertEqual(scan_lines([f"tok_{HIGH[:-1]}"], [pattern]), ())

    def test_entropy_boundary_is_inclusive(self) -> None:
        exact = TokenPattern("tok", "tok_", min_body_length=16, min_entropy=4.0)
        above = TokenPattern("tok", "tok_", min_body_length=16, min_entropy=4.01)
        self.assertEqual(len(scan_lines([f"tok_{HIGH}"], [exact])), 1)
        self.assertEqual(scan_lines([f"tok_{HIGH}"], [above]), ())

    def test_prefix_must_start_token(self) -> None:
        self.assertEqual(scan_lines([f"xtok_{HIGH}"], [TOK]), ())

    def test_bare_prefix_not_reported(self) -> None:
        self.assertEqual(scan_lines(["tok_"], [TOK]), ())

    def test_accepts_tuple_lines_and_generator_allowlist(self) -> None:
        reports = scan_lines((f"tok_{HIGH}",), (TOK,), allowlist=(s for s in ["other"]))
        self.assertEqual(len(reports), 1)


class TestPatternValidation(unittest.TestCase):
    def test_invalid_patterns(self) -> None:
        cases = [
            ("", "tok_", 1, 0.0),
            ("Bad Name", "tok_", 1, 0.0),
            ("tok", "", 1, 0.0),
            ("tok", "tok key", 1, 0.0),
            ("tok", "tok_", 0, 0.0),
            ("tok", "tok_", True, 0.0),
            ("tok", "tok_", 1.5, 0.0),
            ("tok", "tok_", 1, -0.1),
            ("tok", "tok_", 1, math.nan),
            ("tok", "tok_", 1, math.inf),
            ("tok", "tok_", 1, "3"),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(SecretScanError):
                TokenPattern(*args)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SecretScanError, ValueError))


class TestScanValidation(unittest.TestCase):
    def assert_invalid(self, *args: object, **kwargs: object) -> None:
        with self.assertRaises(SecretScanError):
            scan_lines(*args, **kwargs)  # type: ignore[arg-type]

    def test_malformed_lines(self) -> None:
        self.assert_invalid("single string", [TOK])
        self.assert_invalid(b"bytes", [TOK])
        self.assert_invalid({"a"}, [TOK])
        self.assert_invalid(["ok", 3], [TOK])
        self.assert_invalid(["ok", None], [TOK])
        self.assert_invalid(["two\nlines"], [TOK])
        self.assert_invalid(["carriage\rreturn"], [TOK])

    def test_malformed_patterns(self) -> None:
        self.assert_invalid(["x"], [])
        self.assert_invalid(["x"], "tok_")
        self.assert_invalid(["x"], [("tok", "tok_", 1)])
        self.assert_invalid(["x"], [TOK, TokenPattern("tok", "other_", 1)])

    def test_malformed_allowlist(self) -> None:
        self.assert_invalid(["x"], [TOK], allowlist="fixture")
        self.assert_invalid(["x"], [TOK], allowlist=[""])
        self.assert_invalid(["x"], [TOK], allowlist=[42])

    def test_error_message_names_line(self) -> None:
        with self.assertRaisesRegex(SecretScanError, "line 2"):
            scan_lines(["ok", 7], [TOK])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
