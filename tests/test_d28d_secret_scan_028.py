import dataclasses
import math
import string
import unittest

from repo_ready.d28d_secret_scan_028 import (
    ENTROPY_RULE,
    REDACTION_MASK,
    Finding,
    LineReport,
    PrefixPattern,
    ScanConfig,
    SecretScanError,
    scan_lines,
    shannon_entropy,
)

# Token-shaped values are assembled from parts so no credential literal appears in source.
DEMO_PREFIX = "demo" + "_"
DEMO_TOKEN = DEMO_PREFIX + "x1" * 4
LONG_PREFIX = DEMO_PREFIX + "live_"
LONG_TOKEN = LONG_PREFIX + "y2" * 4
HIGH_ENTROPY = string.ascii_letters[:24]
LOW_ENTROPY = "a" * 40

DEMO = PrefixPattern("demo_token", DEMO_PREFIX, 8)
DEMO_LIVE = PrefixPattern("demo_live", LONG_PREFIX, 8)


def config(**overrides: object) -> ScanConfig:
    values: dict[str, object] = {"patterns": (DEMO, DEMO_LIVE)}
    values.update(overrides)
    return ScanConfig(**values)  # type: ignore[arg-type]


class ShannonEntropyTest(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)

    def test_uniform_single_char_is_zero(self) -> None:
        self.assertEqual(shannon_entropy(LOW_ENTROPY), 0.0)

    def test_distinct_chars(self) -> None:
        self.assertTrue(math.isclose(shannon_entropy(string.hexdigits[:16]), 4.0))

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(SecretScanError):
            shannon_entropy(b"abc")  # type: ignore[arg-type]


class ScanLinesTest(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(scan_lines([], config()), ())
        self.assertEqual(scan_lines(["", "   "], config()), ())

    def test_prefix_match_is_redacted(self) -> None:
        reports = scan_lines(["safe", f"key = {DEMO_TOKEN};"], config())
        self.assertEqual(
            reports,
            (
                LineReport(
                    line_number=2,
                    redacted=f"key = {REDACTION_MASK};",
                    findings=(Finding("demo_token", 2, 7, len(DEMO_TOKEN)),),
                ),
            ),
        )
        self.assertNotIn(DEMO_TOKEN, reports[0].redacted)

    def test_min_body_length_boundary(self) -> None:
        exact = DEMO_PREFIX + "z" * 8
        short = DEMO_PREFIX + "z" * 7
        reports = scan_lines([exact, short], config())
        self.assertEqual([report.line_number for report in reports], [1])

    def test_longest_prefix_wins(self) -> None:
        (report,) = scan_lines([LONG_TOKEN], config())
        self.assertEqual(report.findings[0].rule, "demo_live")

    def test_pattern_order_does_not_change_result(self) -> None:
        lines = [LONG_TOKEN, DEMO_TOKEN]
        self.assertEqual(
            scan_lines(lines, config(patterns=(DEMO, DEMO_LIVE))),
            scan_lines(lines, config(patterns=(DEMO_LIVE, DEMO))),
        )

    def test_entropy_rule(self) -> None:
        (report,) = scan_lines([f"token: {HIGH_ENTROPY}", LOW_ENTROPY], config())
        self.assertEqual(report.findings, (Finding(ENTROPY_RULE, 1, 8, len(HIGH_ENTROPY)),))
        self.assertEqual(report.redacted, f"token: {REDACTION_MASK}")

    def test_entropy_threshold_boundary(self) -> None:
        token = string.hexdigits[:16]
        at = config(entropy_threshold=4.0, entropy_min_length=16)
        above = config(entropy_threshold=4.01, entropy_min_length=16)
        too_short = config(entropy_threshold=4.0, entropy_min_length=17)
        self.assertEqual(len(scan_lines([token], at)), 1)
        self.assertEqual(scan_lines([token], above), ())
        self.assertEqual(scan_lines([token], too_short), ())

    def test_allowlisted_fixture_is_skipped(self) -> None:
        lines = [f"{DEMO_TOKEN} {HIGH_ENTROPY}"]
        (report,) = scan_lines(lines, config(allowlist=frozenset({DEMO_TOKEN})))
        self.assertEqual(report.findings, (Finding(ENTROPY_RULE, 1, len(DEMO_TOKEN) + 2, 24),))
        self.assertEqual(report.redacted, f"{DEMO_TOKEN} {REDACTION_MASK}")
        everything = frozenset({DEMO_TOKEN, HIGH_ENTROPY})
        self.assertEqual(scan_lines(lines, config(allowlist=everything)), ())

    def test_multiple_findings_ordered_by_column(self) -> None:
        (report,) = scan_lines([f"{HIGH_ENTROPY}={DEMO_TOKEN}"], config())
        self.assertEqual([f.rule for f in report.findings], [ENTROPY_RULE, "demo_token"])
        self.assertEqual([f.column for f in report.findings], [1, 26])
        self.assertEqual(report.redacted, f"{REDACTION_MASK}={REDACTION_MASK}")

    def test_accepts_generator_and_is_deterministic(self) -> None:
        lines = [DEMO_TOKEN, "plain", HIGH_ENTROPY]
        first = scan_lines(iter(lines), config())
        self.assertEqual(first, scan_lines(lines, config()))
        self.assertEqual([report.line_number for report in first], [1, 3])

    def test_no_patterns_uses_entropy_only(self) -> None:
        reports = scan_lines([DEMO_TOKEN, HIGH_ENTROPY], ScanConfig())
        self.assertEqual([report.line_number for report in reports], [2])

    def test_reports_are_frozen(self) -> None:
        (report,) = scan_lines([DEMO_TOKEN], config())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.line_number = 5  # type: ignore[misc]

    def test_rejects_bare_string(self) -> None:
        with self.assertRaises(SecretScanError):
            scan_lines(DEMO_TOKEN, config())

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(SecretScanError):
            scan_lines(42, config())  # type: ignore[arg-type]

    def test_rejects_non_str_line(self) -> None:
        with self.assertRaisesRegex(SecretScanError, "line 2"):
            scan_lines(["ok", None], config())  # type: ignore[list-item]

    def test_rejects_line_break(self) -> None:
        for bad in ("a\nb", "a\rb"):
            with self.assertRaisesRegex(SecretScanError, "line break"):
                scan_lines([bad], config())

    def test_rejects_bad_config(self) -> None:
        with self.assertRaises(SecretScanError):
            scan_lines([], {"patterns": ()})  # type: ignore[arg-type]


class ValidationTest(unittest.TestCase):
    def test_invalid_patterns(self) -> None:
        cases = [
            ("", DEMO_PREFIX, 1),
            ("Bad-Name", DEMO_PREFIX, 1),
            (ENTROPY_RULE, DEMO_PREFIX, 1),
            ("ok", "", 1),
            ("ok", "has space", 1),
            ("ok", DEMO_PREFIX, 0),
            ("ok", DEMO_PREFIX, True),
            ("ok", DEMO_PREFIX, 1.5),
        ]
        for name, prefix, length in cases:
            with self.subTest(name=name, prefix=prefix, length=length):
                with self.assertRaises(SecretScanError):
                    PrefixPattern(name, prefix, length)  # type: ignore[arg-type]

    def test_invalid_configs(self) -> None:
        cases: list[dict[str, object]] = [
            {"patterns": [DEMO]},
            {"patterns": ("demo",)},
            {"patterns": (DEMO, PrefixPattern("demo_token", "other_", 3))},
            {"entropy_threshold": 0},
            {"entropy_threshold": -1.0},
            {"entropy_threshold": math.nan},
            {"entropy_threshold": math.inf},
            {"entropy_threshold": True},
            {"entropy_threshold": "4"},
            {"entropy_min_length": 0},
            {"entropy_min_length": 2.0},
            {"allowlist": {DEMO_TOKEN}},
            {"allowlist": frozenset({""})},
            {"allowlist": frozenset({1})},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(SecretScanError):
                    ScanConfig(**overrides)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SecretScanError, ValueError))


if __name__ == "__main__":
    unittest.main()
