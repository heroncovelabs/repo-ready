import dataclasses
import math
import string
import unittest

from repo_ready.d28d_secret_scan_078 import (
    REDACTION_MASK,
    Finding,
    LineReport,
    SecretScanError,
    TokenPattern,
    scan_lines,
    shannon_entropy,
)

# Stand-in token bodies, assembled at runtime so no credential-like literal is in source.
HIGH = string.ascii_letters[:24]  # 24 distinct characters: log2(24) bits per char
OTHER = string.ascii_uppercase[::-1] + string.digits  # 36 distinct characters
LOW = "a" * 24

TOK = TokenPattern("tok", "tok_", min_length=20, min_entropy=4.0)
KEY = TokenPattern("key", "key-", min_length=16, min_entropy=3.5)
ANY = TokenPattern("high_entropy", "", min_length=30, min_entropy=4.5)


class TestShannonEntropy(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)

    def test_uniform_and_repeated(self) -> None:
        self.assertEqual(shannon_entropy(LOW), 0.0)
        self.assertAlmostEqual(shannon_entropy("abcd"), 2.0)
        self.assertAlmostEqual(shannon_entropy(HIGH), math.log2(24))


class TestScanHappyPath(unittest.TestCase):
    def test_reports_and_redacts_prefixed_token(self) -> None:
        reports = scan_lines(["safe line", f"export TOKEN=tok_{HIGH} # set"], [TOK])
        self.assertEqual(
            reports,
            (
                LineReport(
                    line_number=2,
                    redacted=f"export TOKEN=tok_{REDACTION_MASK} # set",
                    findings=(Finding("tok", 14, "tok_" + REDACTION_MASK),),
                ),
            ),
        )

    def test_raw_secret_never_in_report(self) -> None:
        (report,) = scan_lines([f"a=tok_{HIGH} b=key-{OTHER}"], [TOK, KEY])
        self.assertNotIn(HIGH, repr(report))
        self.assertNotIn(OTHER, repr(report))
        self.assertEqual(report.redacted, "a=tok_**** b=key-****")
        # Columns refer to the original line, not the redacted one.
        self.assertEqual(
            [(f.pattern, f.column) for f in report.findings],
            [("tok", 3), ("key", 10 + len(HIGH))],
        )

    def test_pure_entropy_pattern(self) -> None:
        (report,) = scan_lines([f"value: {OTHER}"], [ANY])
        self.assertEqual(report.redacted, f"value: {REDACTION_MASK}")
        self.assertEqual(report.findings, (Finding("high_entropy", 8, REDACTION_MASK),))

    def test_first_matching_pattern_wins(self) -> None:
        token = "tok_" + OTHER
        tok_first = scan_lines([token], [TOK, ANY])
        any_first = scan_lines([token], [ANY, TOK])
        self.assertEqual(tok_first[0].findings[0].pattern, "tok")
        self.assertEqual(any_first[0].findings[0].pattern, "high_entropy")
        self.assertEqual(len(any_first[0].findings), 1)

    def test_allowlisted_fixture_is_skipped(self) -> None:
        fixture = "tok_" + HIGH
        lines = [f"fixture={fixture}", f"real=tok_{OTHER}"]
        reports = scan_lines(lines, [TOK], allowlist={fixture})
        self.assertEqual([r.line_number for r in reports], [2])

    def test_allowlist_matches_whole_tokens_only(self) -> None:
        reports = scan_lines([f"tok_{HIGH}x"], [TOK], allowlist=["tok_" + HIGH])
        self.assertEqual(len(reports), 1)

    def test_allowlist_accepts_generators(self) -> None:
        fixture = "tok_" + HIGH
        self.assertEqual(scan_lines([fixture], [TOK], allowlist=(t for t in [fixture])), ())


class TestScanEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_lines([], [TOK]), ())
        self.assertEqual(scan_lines(("",), [TOK]), ())

    def test_low_entropy_body_is_ignored(self) -> None:
        self.assertEqual(scan_lines([f"tok_{LOW}"], [TOK]), ())

    def test_missing_prefix_is_ignored(self) -> None:
        self.assertEqual(scan_lines([HIGH], [TOK]), ())

    def test_min_length_boundary(self) -> None:
        exact = TokenPattern("exact", "p_", min_length=len(HIGH), min_entropy=0)
        self.assertEqual(len(scan_lines(["p_" + HIGH], [exact])), 1)
        self.assertEqual(scan_lines(["p_" + HIGH[:-1]], [exact]), ())

    def test_min_entropy_boundary(self) -> None:
        body = "abcd" * 4  # exactly 2.0 bits per character
        at = TokenPattern("at", "p_", min_length=1, min_entropy=2.0)
        above = TokenPattern("above", "p_", min_length=1, min_entropy=2.01)
        self.assertEqual(len(scan_lines(["p_" + body], [at])), 1)
        self.assertEqual(scan_lines(["p_" + body], [above]), ())

    def test_token_boundaries_split_on_punctuation(self) -> None:
        (report,) = scan_lines([f'"tok_{HIGH}",(tok_{OTHER})'], [TOK])
        self.assertEqual(report.redacted, '"tok_****",(tok_****)')
        self.assertEqual([f.column for f in report.findings], [2, 2 + len("tok_") + len(HIGH) + len('",(')])

    def test_deterministic_ordering(self) -> None:
        lines = [f"tok_{OTHER}", "nothing", f"key-{HIGH} tok_{HIGH}"]
        first = scan_lines(lines, [TOK, KEY])
        self.assertEqual(first, scan_lines(list(lines), [TOK, KEY]))
        self.assertEqual([r.line_number for r in first], [1, 3])
        self.assertEqual([f.column for f in first[1].findings], [1, 30])

    def test_results_are_frozen(self) -> None:
        (report,) = scan_lines([f"tok_{HIGH}"], [TOK])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.line_number = 9  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            TOK.prefix = "x"  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **kwargs: object) -> None:
        args: dict[str, object] = {"lines": ["x"], "patterns": [TOK]}
        args.update(kwargs)
        with self.assertRaises(SecretScanError) as ctx:
            scan_lines(**args)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_lines_must_be_list_or_tuple(self) -> None:
        self.assert_invalid("list or tuple", lines="tok_abc")
        self.assert_invalid("list or tuple", lines=None)

    def test_malformed_lines(self) -> None:
        self.assert_invalid("line 2 is not a string", lines=["ok", b"bytes"])
        self.assert_invalid("line 1 contains a line break", lines=["a\nb"])
        self.assert_invalid("line 1 contains a line break", lines=["a\rb"])

    def test_patterns(self) -> None:
        self.assert_invalid("non-empty", patterns=[])
        self.assert_invalid("non-empty", patterns=TOK)
        self.assert_invalid("not a TokenPattern", patterns=[TOK, "key-"])
        self.assert_invalid("duplicate pattern name: tok", patterns=[TOK, TOK])

    def test_allowlist(self) -> None:
        self.assert_invalid("non-string iterable", allowlist="tok_abc")
        self.assert_invalid("non-string iterable", allowlist=42)
        self.assert_invalid("allowlist entry 2 is not a token", allowlist=["ok", ""])
        self.assert_invalid("allowlist entry 1 is not a token", allowlist=["has space"])
        self.assert_invalid("allowlist entry 1 is not a token", allowlist=[7])

    def test_invalid_token_patterns(self) -> None:
        cases = [
            ({"name": ""}, "lowercase identifier"),
            ({"name": "Bad Name"}, "lowercase identifier"),
            ({"prefix": "a b"}, "token characters"),
            ({"prefix": None}, "token characters"),
            ({"min_length": 0}, "positive integer"),
            ({"min_length": True}, "positive integer"),
            ({"min_length": 2.5}, "positive integer"),
            ({"min_entropy": -0.1}, "non-negative"),
            ({"min_entropy": math.inf}, "non-negative"),
            ({"min_entropy": math.nan}, "non-negative"),
            ({"min_entropy": False}, "non-negative"),
            ({"min_entropy": "4"}, "non-negative"),
        ]
        for override, message in cases:
            fields = {"name": "p", "prefix": "p_", "min_length": 1, "min_entropy": 0.0}
            fields.update(override)
            with self.subTest(override=override):
                with self.assertRaises(SecretScanError) as ctx:
                    TokenPattern(**fields)  # type: ignore[arg-type]
                self.assertIn(message, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
