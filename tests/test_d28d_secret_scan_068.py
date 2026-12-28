"""Unit tests for repo_ready.d28d_secret_scan_068.

Token-shaped fixtures are assembled at run time so no credential-looking
literal appears in this file.
"""

from __future__ import annotations

import dataclasses
import unittest

from repo_ready.d28d_secret_scan_068 import (
    DEFAULT_ENTROPY_RULE,
    DEFAULT_PATTERNS,
    REDACTED,
    EntropyRule,
    Finding,
    MAX_TOKEN_LENGTH,
    LineRecord,
    PrefixRule,
    scan_lines,
    scan_text,
    shannon_entropy,
)

AWS_KEY = "AK" + "IA" + "IOSFODNN7EXAMPLE"
GH_TOKEN = "gh" + "p_" + "aB3" * 12
SLACK_TOKEN = "xo" + "xb-" + "1" * 12
SK_TOKEN = "s" + "k-" + "Q9x" * 7
RANDOM_TOKEN = "q8Zt2Lp0Wm5Rx9Vb3Nc7"
ENTROPY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-+/")


def rec(text: str, path: str = "a.txt", line_no: int = 1) -> LineRecord:
    return LineRecord(path, line_no, text)


class TestShannonEntropy(unittest.TestCase):
    def test_empty_string_is_zero(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)

    def test_single_repeated_character_is_zero(self) -> None:
        self.assertEqual(shannon_entropy("aaaa"), 0.0)

    def test_two_equally_likely_characters_is_one_bit(self) -> None:
        self.assertAlmostEqual(shannon_entropy("abab"), 1.0)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            shannon_entropy(b"abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            shannon_entropy(None)  # type: ignore[arg-type]


class TestPrefixRule(unittest.TestCase):
    def test_matches_prefix_with_body_span(self) -> None:
        rule = PrefixRule("r", "tok-", 4)
        self.assertEqual(list(rule.finditer("x tok-abcd y")), [(2, 10)])

    def test_body_below_minimum_is_not_matched(self) -> None:
        self.assertEqual(list(PrefixRule("r", "tok-", 4).finditer("tok-abc")), [])

    def test_body_above_maximum_is_not_matched(self) -> None:
        self.assertEqual(list(PrefixRule("r", "tok-", 2, 3).finditer("tok-abcd")), [])

    def test_body_within_bounds_is_matched(self) -> None:
        self.assertEqual(list(PrefixRule("r", "tok-", 2, 3).finditer("tok-abc")), [(0, 7)])

    def test_prefix_inside_longer_word_is_not_matched(self) -> None:
        self.assertEqual(list(PrefixRule("r", "tok-", 4).finditer("xtok-abcd")), [])

    def test_custom_body_chars_restrict_match(self) -> None:
        rule = PrefixRule("r", "id", 3, body_chars=frozenset("ABC"))
        self.assertEqual(list(rule.finditer("idABCA")), [(0, 6)])
        self.assertEqual(list(rule.finditer("idABCd")), [(0, 5)])
        self.assertEqual(list(rule.finditer("idABd")), [])

    def test_defaults_are_frozen_dataclass(self) -> None:
        rule = PrefixRule("r", "tok-", 4)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.name = "other"  # type: ignore[misc]

    def test_invalid_arguments(self) -> None:
        cases = [
            (lambda: PrefixRule(1, "p", 1), TypeError),  # type: ignore[arg-type]
            (lambda: PrefixRule("", "p", 1), ValueError),
            (lambda: PrefixRule(" r", "p", 1), ValueError),
            (lambda: PrefixRule("r", 5, 1), ValueError),  # type: ignore[arg-type]
            (lambda: PrefixRule("r", "", 1), ValueError),
            (lambda: PrefixRule("r", "p", 0), ValueError),
            (lambda: PrefixRule("r", "p", True), TypeError),  # type: ignore[arg-type]
            (lambda: PrefixRule("r", "p", 2.0), TypeError),  # type: ignore[arg-type]
            (lambda: PrefixRule("r", "p", 1, 0), ValueError),
            (lambda: PrefixRule("r", "p", 5, 4), ValueError),
            (lambda: PrefixRule("r", "p", 10**400), ValueError),
            (lambda: PrefixRule("r", "p", 1, 10**400), ValueError),
            (lambda: PrefixRule("r", "p", 1, "9"), TypeError),  # type: ignore[arg-type]
            (lambda: PrefixRule("r", "p", 1, body_chars=["a"]), TypeError),  # type: ignore[arg-type]
            (lambda: PrefixRule("r", "p", 1, body_chars=frozenset()), ValueError),
            (lambda: PrefixRule("r", "p", 1, body_chars=frozenset({"ab"})), TypeError),
            (lambda: PrefixRule("r", "p", 1, body_chars=frozenset({1})), TypeError),  # type: ignore[arg-type]
        ]
        for make, error in cases:
            with self.subTest(error=error.__name__):
                with self.assertRaises(error):
                    make()


class TestEntropyRule(unittest.TestCase):
    def test_random_mixed_token_is_reported(self) -> None:
        rule = EntropyRule("e", 20, 4.0)
        self.assertEqual(list(rule.finditer(f"k={RANDOM_TOKEN}")), [(2, 2 + len(RANDOM_TOKEN))])

    def test_too_short_candidate_is_skipped(self) -> None:
        self.assertEqual(list(EntropyRule("e", 21, 4.0).finditer(RANDOM_TOKEN)), [])

    def test_low_entropy_candidate_is_skipped(self) -> None:
        self.assertEqual(list(EntropyRule("e", 20, 4.0).finditer("a1" * 15)), [])

    def test_letters_only_candidate_is_skipped(self) -> None:
        self.assertEqual(list(EntropyRule("e", 4, 0.0).finditer("abcdefgh")), [])

    def test_digits_only_candidate_is_skipped(self) -> None:
        self.assertEqual(list(EntropyRule("e", 4, 0.0).finditer("12345678")), [])

    def test_boundary_entropy_is_inclusive(self) -> None:
        # "abcd" has exactly 2 bits per character; but it has no digit, so use "ab12".
        value = "ab12"
        bits = shannon_entropy(value)
        self.assertEqual(list(EntropyRule("e", 4, bits).finditer(value)), [(0, 4)])
        self.assertEqual(list(EntropyRule("e", 4, bits + 0.01).finditer(value)), [])

    def test_invalid_arguments(self) -> None:
        cases = [
            (lambda: EntropyRule(None, 5, 1.0), TypeError),  # type: ignore[arg-type]
            (lambda: EntropyRule("", 5, 1.0), ValueError),
            (lambda: EntropyRule("e", 0, 1.0), ValueError),
            (lambda: EntropyRule("e", "5", 1.0), TypeError),  # type: ignore[arg-type]
            (lambda: EntropyRule("e", 5, "1.0"), TypeError),  # type: ignore[arg-type]
            (lambda: EntropyRule("e", 5, True), TypeError),  # type: ignore[arg-type]
            (lambda: EntropyRule("e", 5, float("nan")), ValueError),
            (lambda: EntropyRule("e", 5, -0.1), ValueError),
            (lambda: EntropyRule("e", 5, 8.5), ValueError),
            (lambda: EntropyRule("e", 5, 10**400), ValueError),
            (lambda: EntropyRule("e", 5, -(10**400)), ValueError),
            (lambda: EntropyRule("e", 10**400, 1.0), ValueError),
            (lambda: EntropyRule("e", 4097, 1.0), ValueError),
        ]
        for make, error in cases:
            with self.subTest(error=error.__name__):
                with self.assertRaises(error):
                    make()

    def test_length_at_maximum_is_accepted(self) -> None:
        self.assertEqual(EntropyRule("e", MAX_TOKEN_LENGTH, 1.0).min_length, MAX_TOKEN_LENGTH)

    def test_integer_threshold_is_accepted_and_stored_as_float(self) -> None:
        rule = EntropyRule("e", 5, 4)
        self.assertIsInstance(rule.min_entropy, float)
        self.assertEqual(rule.min_entropy, 4.0)


class TestDefaults(unittest.TestCase):
    def test_default_patterns_cover_known_shapes(self) -> None:
        names = {r.name for r in DEFAULT_PATTERNS}
        self.assertTrue({"aws-access-key-id", "github-token", "slack-token", "api-secret-key"} <= names)
        self.assertIn(DEFAULT_ENTROPY_RULE, DEFAULT_PATTERNS)

    def test_default_scan_reports_each_shape(self) -> None:
        text = "\n".join([AWS_KEY, GH_TOKEN, SLACK_TOKEN, SK_TOKEN])
        rules = [f.rule for f in scan_text("cfg.env", text)]
        self.assertEqual(rules, ["aws-access-key-id", "github-token", "slack-token", "api-secret-key"])

    def test_default_scan_reports_random_token(self) -> None:
        findings = scan_lines([rec(f"value: {RANDOM_TOKEN}")])
        self.assertEqual([f.rule for f in findings], ["high-entropy-token"])


class TestScanLinesHappyPath(unittest.TestCase):
    def test_no_records_gives_no_findings(self) -> None:
        self.assertEqual(scan_lines([]), [])

    def test_clean_line_gives_no_findings(self) -> None:
        self.assertEqual(scan_lines([rec("print('hello world')")]), [])

    def test_finding_fields(self) -> None:
        line = f"key = {AWS_KEY}"
        (finding,) = scan_lines([rec(line, "src/x.py", 7)])
        self.assertEqual(finding.path, "src/x.py")
        self.assertEqual(finding.line_no, 7)
        self.assertEqual(finding.column, 7)
        self.assertEqual(finding.rule, "aws-access-key-id")
        self.assertEqual(finding.redacted_line, f"key = {REDACTED}")

    def test_redacted_line_never_contains_secret(self) -> None:
        line = f"a {AWS_KEY} b {GH_TOKEN} c"
        findings = scan_lines([rec(line)])
        self.assertEqual(len(findings), 2)
        for finding in findings:
            self.assertNotIn(AWS_KEY, finding.redacted_line)
            self.assertNotIn(GH_TOKEN, finding.redacted_line)
            self.assertEqual(finding.redacted_line, f"a {REDACTED} b {REDACTED} c")

    def test_prefix_span_is_not_double_reported_by_entropy(self) -> None:
        findings = scan_lines([rec(AWS_KEY)])
        self.assertEqual([f.rule for f in findings], ["aws-access-key-id"])

    def test_custom_patterns_replace_defaults(self) -> None:
        rule = PrefixRule("only", "AK" + "IA", 16, 16, frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
        findings = scan_lines([rec(AWS_KEY)], patterns=[rule])
        self.assertEqual([f.rule for f in findings], ["only"])

    def test_empty_pattern_sequence_reports_nothing(self) -> None:
        self.assertEqual(scan_lines([rec(AWS_KEY)], patterns=()), [])


class TestAllowlist(unittest.TestCase):
    def test_allowlisted_fixture_is_not_reported(self) -> None:
        self.assertEqual(scan_lines([rec(AWS_KEY)], allowlist={AWS_KEY}), [])

    def test_allowlist_is_exact_match(self) -> None:
        self.assertEqual(len(scan_lines([rec(AWS_KEY)], allowlist={AWS_KEY[:-1]})), 1)

    def test_allowlist_accepts_list_tuple_frozenset(self) -> None:
        for allow in ([AWS_KEY], (AWS_KEY,), frozenset({AWS_KEY})):
            with self.subTest(kind=type(allow).__name__):
                self.assertEqual(scan_lines([rec(AWS_KEY)], allowlist=allow), [])

    def test_only_allowlisted_token_is_skipped_on_shared_line(self) -> None:
        findings = scan_lines([rec(f"{AWS_KEY} {GH_TOKEN}")], allowlist=[AWS_KEY])
        self.assertEqual([f.rule for f in findings], ["github-token"])
        self.assertEqual(findings[0].redacted_line, f"{AWS_KEY} {REDACTED}")

    def test_none_allowlist_means_empty(self) -> None:
        self.assertEqual(len(scan_lines([rec(AWS_KEY)], allowlist=None)), 1)

    def test_invalid_allowlist(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([rec(AWS_KEY)], allowlist=AWS_KEY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines([rec(AWS_KEY)], allowlist=42)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scan_lines([rec(AWS_KEY)], allowlist=[""])
        with self.assertRaises(ValueError):
            scan_lines([rec(AWS_KEY)], allowlist=[AWS_KEY, ""])
        with self.assertRaises(TypeError):
            scan_lines([rec(AWS_KEY)], allowlist=[AWS_KEY, b"x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines([rec(AWS_KEY)], allowlist=[["nested"]])  # type: ignore[list-item]


class TestOrderingAndBoundaries(unittest.TestCase):
    def test_findings_sorted_by_path_line_column_rule(self) -> None:
        records = [
            rec(f"{GH_TOKEN}", "b.txt", 1),
            rec(f"x {AWS_KEY}", "a.txt", 3),
            rec(f"{AWS_KEY} {SLACK_TOKEN}", "a.txt", 2),
        ]
        keys = [(f.path, f.line_no, f.column, f.rule) for f in scan_lines(records)]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([f.path for f in scan_lines(records)], ["a.txt", "a.txt", "a.txt", "b.txt"])

    def test_input_order_does_not_change_output(self) -> None:
        records = [rec(AWS_KEY, "z", 1), rec(GH_TOKEN, "a", 9), rec(SLACK_TOKEN, "a", 2)]
        self.assertEqual(scan_lines(records), scan_lines(list(reversed(records))))

    def test_column_is_one_based(self) -> None:
        (finding,) = scan_lines([rec(AWS_KEY)])
        self.assertEqual(finding.column, 1)

    def test_token_at_end_of_line(self) -> None:
        (finding,) = scan_lines([rec(f"x={SK_TOKEN}")])
        self.assertEqual(finding.column, 3)
        self.assertEqual(finding.redacted_line, f"x={REDACTED}")

    def test_longer_body_than_max_is_not_reported_as_aws_key(self) -> None:
        self.assertEqual(scan_lines([rec(AWS_KEY + "A")]), [])

    def test_min_length_boundary_is_inclusive(self) -> None:
        prefix = "xo" + "xb-"
        rule = PrefixRule("s", prefix, 10)
        self.assertEqual(len(scan_lines([rec(prefix + "1" * 10)], patterns=[rule])), 1)
        self.assertEqual(scan_lines([rec(prefix + "1" * 9)], patterns=[rule]), [])

    def test_entropy_boundary_on_length(self) -> None:
        self.assertEqual(len(scan_lines([rec(RANDOM_TOKEN)], patterns=[EntropyRule("e", 20, 4.0)])), 1)
        self.assertEqual(scan_lines([rec(RANDOM_TOKEN)], patterns=[EntropyRule("e", 21, 4.0)]), [])

    def test_unicode_text_columns_are_character_based(self) -> None:
        (finding,) = scan_lines([rec("\u00e9\u00e9 " + AWS_KEY)])
        self.assertEqual(finding.column, 4)


class TestScanText(unittest.TestCase):
    def test_splits_lines_and_numbers_from_one(self) -> None:
        text = f"clean\n{AWS_KEY}\nclean\n{GH_TOKEN}"
        findings = scan_text("f.txt", text)
        self.assertEqual([(f.line_no, f.rule) for f in findings], [(2, "aws-access-key-id"), (4, "github-token")])

    def test_empty_text_gives_no_findings(self) -> None:
        self.assertEqual(scan_text("f.txt", ""), [])

    def test_passes_patterns_and_allowlist_through(self) -> None:
        self.assertEqual(scan_text("f.txt", AWS_KEY, allowlist=[AWS_KEY]), [])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            scan_text("f.txt", b"bytes")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_text("f.txt", None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scan_text("", "text")


class TestInvalidRecordsAndPatterns(unittest.TestCase):
    def test_records_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(iter([rec("x")]))  # type: ignore[arg-type]

    def test_record_entries_must_be_line_records(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([("a.txt", 1, AWS_KEY)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines([None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines([[AWS_KEY]])  # type: ignore[list-item]

    def test_line_record_path_validation(self) -> None:
        with self.assertRaises(ValueError):
            LineRecord("", 1, "x")
        with self.assertRaises(ValueError):
            LineRecord(None, 1, "x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LineRecord(["a"], 1, "x")  # type: ignore[arg-type]

    def test_line_record_line_no_validation(self) -> None:
        with self.assertRaises(ValueError):
            LineRecord("a", 0, "x")
        with self.assertRaises(ValueError):
            LineRecord("a", -3, "x")
        with self.assertRaises(TypeError):
            LineRecord("a", True, "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LineRecord("a", "1", "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LineRecord("a", 1.0, "x")  # type: ignore[arg-type]
        self.assertEqual(LineRecord("a", 10**400, "x").line_no, 10**400)

    def test_line_record_text_validation(self) -> None:
        with self.assertRaises(TypeError):
            LineRecord("a", 1, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LineRecord("a", 1, ["x"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LineRecord("a", 1, b"x")  # type: ignore[arg-type]

    def test_patterns_must_be_sequence_of_rules(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([rec("x")], patterns="abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines([rec("x")], patterns=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines([rec("x")], patterns=[("r", "p")])  # type: ignore[list-item]

    def test_duplicate_rule_names_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines([rec("x")], patterns=[PrefixRule("d", "a", 1), EntropyRule("d", 5, 1.0)])


class TestFindingDataclass(unittest.TestCase):
    def test_finding_is_frozen_value(self) -> None:
        a = Finding("p", 1, 1, "r", "[REDACTED]")
        self.assertEqual(a, Finding("p", 1, 1, "r", "[REDACTED]"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.column = 2  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
