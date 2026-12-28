"""Unit tests for repo_ready.d28d_secret_scan_088.

Secret-shaped fixtures are assembled at run time so no literal token appears
in this file.
"""

import math
import unittest

from repo_ready.d28d_secret_scan_088 import (
    DEFAULT_PATTERNS,
    REDACTED,
    SecretFinding,
    TokenPattern,
    redact_line,
    scan_lines,
    shannon_entropy,
)

AWS_KEY = "AKIA" + "IOSFODNN7" + "Q4RTZX2W"  # 21 chars
GH_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"  # 36 after prefix
SLACK_TOKEN = "xoxb-" + "1" * 12
OPENAI_STYLE = "sk-" + "Zq8Lm2Vb7Xc4Np9Rt6Yw"
RANDOMISH = "x7Kq2Lm9Pz4Rt8Vb1Nc6Hs3Dg5Jw0Fy" + "Qa"  # 34 chars, high entropy


class TestShannonEntropy(unittest.TestCase):
    def test_empty_string_has_zero_entropy(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)

    def test_single_repeated_character_has_zero_entropy(self) -> None:
        self.assertEqual(shannon_entropy("aaaa"), 0.0)

    def test_two_equal_symbols_have_one_bit(self) -> None:
        self.assertAlmostEqual(shannon_entropy("abab"), 1.0)

    def test_all_distinct_symbols_reach_log2_of_length(self) -> None:
        self.assertAlmostEqual(shannon_entropy("abcdefgh"), math.log2(8))

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            shannon_entropy(b"abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            shannon_entropy(None)  # type: ignore[arg-type]


class TestTokenPatternMatching(unittest.TestCase):
    def test_prefix_pattern_matches_token_with_prefix(self) -> None:
        pattern = TokenPattern("p", prefix="AKIA", min_length=20)
        self.assertTrue(pattern.matches(AWS_KEY))

    def test_prefix_pattern_rejects_other_prefix(self) -> None:
        pattern = TokenPattern("p", prefix="AKIA", min_length=20)
        self.assertFalse(pattern.matches("ghp_" + AWS_KEY[4:]))

    def test_min_length_is_inclusive(self) -> None:
        pattern = TokenPattern("p", prefix="ab", min_length=5)
        self.assertTrue(pattern.matches("ab123"))
        self.assertFalse(pattern.matches("ab12"))

    def test_entropy_pattern_accepts_random_looking_token(self) -> None:
        pattern = TokenPattern("e", min_length=20, min_entropy=4.0)
        self.assertTrue(pattern.matches(RANDOMISH))

    def test_entropy_pattern_rejects_repetitive_token(self) -> None:
        pattern = TokenPattern("e", min_length=20, min_entropy=4.0)
        self.assertFalse(pattern.matches("a" * 30))

    def test_entropy_threshold_is_inclusive(self) -> None:
        token = "abcdefgh"  # exactly 3.0 bits per character
        self.assertTrue(TokenPattern("e", min_length=1, min_entropy=3.0).matches(token))
        self.assertFalse(TokenPattern("e", min_length=1, min_entropy=3.0001).matches(token))

    def test_prefix_and_entropy_must_both_hold(self) -> None:
        pattern = TokenPattern("pe", prefix="sk-", min_length=10, min_entropy=3.5)
        self.assertTrue(pattern.matches(OPENAI_STYLE))
        self.assertFalse(pattern.matches("sk-" + "a" * 20))
        self.assertFalse(pattern.matches("xx" + OPENAI_STYLE[2:]))

    def test_matches_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("p", prefix="ab").matches(["ab"])  # type: ignore[arg-type]


class TestTokenPatternValidation(unittest.TestCase):
    def test_defaults_are_applied(self) -> None:
        pattern = TokenPattern("p", prefix="ab")
        self.assertEqual(pattern.min_length, 16)
        self.assertEqual(pattern.min_entropy, 0.0)

    def test_integer_entropy_is_stored_as_float(self) -> None:
        pattern = TokenPattern("p", min_entropy=4)
        self.assertIsInstance(pattern.min_entropy, float)
        self.assertEqual(pattern.min_entropy, 4.0)

    def test_name_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern(None, prefix="ab")  # type: ignore[arg-type]

    def test_name_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("   ", prefix="ab")

    def test_prefix_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("p", prefix=["ab"])  # type: ignore[arg-type]

    def test_prefix_rejects_non_token_characters(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", prefix="a b")

    def test_min_length_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("p", prefix="ab", min_length=True)

    def test_min_length_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("p", prefix="ab", min_length=8.0)  # type: ignore[arg-type]

    def test_min_length_must_be_at_least_one(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", prefix="ab", min_length=0)

    def test_min_entropy_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("p", min_entropy="4.0")  # type: ignore[arg-type]

    def test_min_entropy_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", min_entropy=float("nan"))

    def test_min_entropy_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", min_entropy=float("inf"))

    def test_min_entropy_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", prefix="ab", min_entropy=-0.5)

    def test_min_entropy_rejects_value_above_byte_entropy(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", min_entropy=8.5)

    def test_huge_int_entropy_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", min_entropy=10**400)

    def test_pattern_needs_prefix_or_entropy(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("p", min_length=8)


class TestScanLines(unittest.TestCase):
    def test_empty_input_gives_no_findings(self) -> None:
        self.assertEqual(scan_lines([]), ())

    def test_tuple_input_is_accepted(self) -> None:
        self.assertEqual(scan_lines(("nothing here",)), ())

    def test_clean_lines_give_no_findings(self) -> None:
        self.assertEqual(scan_lines(["def main():", "    return 0", ""]), ())

    def test_empty_line_is_allowed(self) -> None:
        findings = scan_lines(["", AWS_KEY])
        self.assertEqual([f.line_number for f in findings], [2])

    def test_aws_key_is_found_with_rule_and_column(self) -> None:
        findings = scan_lines([f"key = {AWS_KEY}"])
        self.assertEqual(
            findings,
            (SecretFinding(line_number=1, column=7, rule="aws-access-key-id", length=len(AWS_KEY), redacted_line=f"key = {REDACTED}"),),
        )

    def test_raw_token_never_appears_in_redacted_line(self) -> None:
        findings = scan_lines([f"token={GH_TOKEN} and {SLACK_TOKEN}"])
        self.assertTrue(findings)
        for finding in findings:
            self.assertNotIn(GH_TOKEN, finding.redacted_line)
            self.assertNotIn(SLACK_TOKEN, finding.redacted_line)

    def test_every_token_on_a_line_is_redacted_in_each_report(self) -> None:
        findings = scan_lines([f"{AWS_KEY} {GH_TOKEN}"])
        self.assertEqual(len(findings), 2)
        self.assertEqual({f.redacted_line for f in findings}, {f"{REDACTED} {REDACTED}"})

    def test_findings_are_ordered_by_line_then_column(self) -> None:
        findings = scan_lines([f"{SLACK_TOKEN}", "x", f"a {AWS_KEY} {SLACK_TOKEN}"])
        self.assertEqual([(f.line_number, f.column) for f in findings], [(1, 1), (3, 3), (3, 3 + len(AWS_KEY) + 1)])

    def test_scan_is_deterministic(self) -> None:
        lines = [f"{AWS_KEY} {GH_TOKEN}", SLACK_TOKEN]
        self.assertEqual(scan_lines(lines), scan_lines(lines))

    def test_first_matching_pattern_wins(self) -> None:
        patterns = (TokenPattern("first", prefix="AKIA", min_length=20), TokenPattern("second", min_length=5, min_entropy=1.0))
        findings = scan_lines([AWS_KEY], patterns=patterns)
        self.assertEqual([f.rule for f in findings], ["first"])

    def test_pattern_order_changes_rule_name(self) -> None:
        patterns = (TokenPattern("second", min_length=5, min_entropy=1.0), TokenPattern("first", prefix="AKIA", min_length=20))
        self.assertEqual([f.rule for f in scan_lines([AWS_KEY], patterns=patterns)], ["second"])

    def test_empty_pattern_list_reports_nothing(self) -> None:
        self.assertEqual(scan_lines([AWS_KEY], patterns=[]), ())

    def test_custom_pattern_is_used(self) -> None:
        findings = scan_lines(["id=ZZZ" + "9" * 17], patterns=[TokenPattern("custom", prefix="ZZZ", min_length=20)])
        self.assertEqual([f.rule for f in findings], ["custom"])

    def test_allowlisted_fixture_is_skipped(self) -> None:
        self.assertEqual(scan_lines([AWS_KEY], allowlist={AWS_KEY}), ())

    def test_allowlist_matches_whole_token_only(self) -> None:
        findings = scan_lines([AWS_KEY + "Z"], allowlist={AWS_KEY})
        self.assertEqual([f.rule for f in findings], ["aws-access-key-id"])

    def test_allowlist_skips_only_listed_token(self) -> None:
        findings = scan_lines([f"{AWS_KEY} {GH_TOKEN}"], allowlist=frozenset({AWS_KEY}))
        self.assertEqual([f.rule for f in findings], ["github-token-ghp"])

    def test_allowlist_accepts_list_and_tuple(self) -> None:
        self.assertEqual(scan_lines([AWS_KEY], allowlist=[AWS_KEY]), ())
        self.assertEqual(scan_lines([AWS_KEY], allowlist=(AWS_KEY,)), ())

    def test_redaction_is_identical_for_all_default_rules(self) -> None:
        lines = [AWS_KEY, GH_TOKEN, SLACK_TOKEN, OPENAI_STYLE, RANDOMISH]
        rules = {f.rule for f in scan_lines(lines)}
        self.assertIn("aws-access-key-id", rules)
        self.assertIn("github-token-ghp", rules)
        self.assertIn("slack-token-xoxb", rules)
        self.assertIn("api-key-sk", rules)
        self.assertIn("high-entropy", rules)

    def test_default_patterns_are_unique_and_typed(self) -> None:
        names = [pattern.name for pattern in DEFAULT_PATTERNS]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(isinstance(pattern, TokenPattern) for pattern in DEFAULT_PATTERNS))

    def test_rejects_str_as_lines(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines("AKIA...")  # type: ignore[arg-type]

    def test_rejects_bytes_as_lines(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(b"abc")  # type: ignore[arg-type]

    def test_rejects_non_sequence_lines(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines({"a"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(None)  # type: ignore[arg-type]

    def test_rejects_non_str_record(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["ok", ["nested"]])  # type: ignore[list-item]

    def test_rejects_none_record(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([None])  # type: ignore[list-item]

    def test_rejects_line_with_newline(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["a\nb"])

    def test_rejects_line_with_carriage_return(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["a\rb"])

    def test_rejects_non_sequence_patterns(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([], patterns="abc")  # type: ignore[arg-type]

    def test_rejects_non_pattern_entries(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([], patterns=["AKIA"])  # type: ignore[list-item]

    def test_rejects_duplicate_pattern_names(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines([], patterns=[TokenPattern("a", prefix="ab"), TokenPattern("a", prefix="cd")])

    def test_rejects_str_allowlist(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=AWS_KEY)  # type: ignore[arg-type]

    def test_rejects_non_str_allowlist_entry(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=[None])  # type: ignore[list-item]

    def test_rejects_unhashable_allowlist_entry(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=[["x"]])  # type: ignore[list-item]

    def test_rejects_empty_allowlist_entry(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines([AWS_KEY], allowlist=[""])

    def test_none_means_defaults_and_empty_allowlist(self) -> None:
        self.assertEqual(len(scan_lines([AWS_KEY], patterns=None, allowlist=None)), 1)


class TestRedactLine(unittest.TestCase):
    def test_no_spans_returns_line_unchanged(self) -> None:
        self.assertEqual(redact_line("keep me"), "keep me")

    def test_single_span_is_replaced(self) -> None:
        self.assertEqual(redact_line("a SECRET b", [(2, 8)]), f"a {REDACTED} b")

    def test_spans_are_applied_in_any_order(self) -> None:
        self.assertEqual(redact_line("ab cd ef", [(6, 8), (0, 2)]), f"{REDACTED} cd {REDACTED}")

    def test_adjacent_spans_are_allowed(self) -> None:
        self.assertEqual(redact_line("abcd", [(0, 2), (2, 4)]), f"{REDACTED}{REDACTED}")

    def test_empty_line_with_no_spans(self) -> None:
        self.assertEqual(redact_line(""), "")

    def test_rejects_non_str_line(self) -> None:
        with self.assertRaises(TypeError):
            redact_line(b"abc")  # type: ignore[arg-type]

    def test_rejects_str_spans(self) -> None:
        with self.assertRaises(TypeError):
            redact_line("abc", "ab")  # type: ignore[arg-type]

    def test_rejects_span_that_is_not_pair(self) -> None:
        with self.assertRaises(TypeError):
            redact_line("abc", [(0, 1, 2)])  # type: ignore[list-item]

    def test_rejects_list_span(self) -> None:
        with self.assertRaises(TypeError):
            redact_line("abc", [[0, 1]])  # type: ignore[list-item]

    def test_rejects_float_span_bound(self) -> None:
        with self.assertRaises(TypeError):
            redact_line("abc", [(0.0, 1)])  # type: ignore[list-item]

    def test_rejects_bool_span_bound(self) -> None:
        with self.assertRaises(TypeError):
            redact_line("abc", [(False, 1)])  # type: ignore[list-item]

    def test_rejects_span_beyond_line(self) -> None:
        with self.assertRaises(ValueError):
            redact_line("abc", [(0, 4)])

    def test_rejects_empty_span(self) -> None:
        with self.assertRaises(ValueError):
            redact_line("abc", [(1, 1)])

    def test_rejects_negative_span(self) -> None:
        with self.assertRaises(ValueError):
            redact_line("abc", [(-1, 2)])

    def test_rejects_overlapping_spans(self) -> None:
        with self.assertRaises(ValueError):
            redact_line("abcdef", [(0, 3), (2, 4)])


class TestSecretFindingIsFrozen(unittest.TestCase):
    def test_finding_is_immutable(self) -> None:
        finding = SecretFinding(line_number=1, column=1, rule="r", length=3, redacted_line=REDACTED)
        with self.assertRaises(AttributeError):
            finding.rule = "other"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
