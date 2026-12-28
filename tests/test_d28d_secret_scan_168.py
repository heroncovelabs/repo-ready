"""Tests for repo_ready.d28d_secret_scan_168.

Credential-shaped values are assembled at run time so this file itself holds
no literal token.
"""

import dataclasses
import unittest

from repo_ready.d28d_secret_scan_168 import (
    DEFAULT_PATTERNS,
    REDACTED,
    SecretFinding,
    TokenPattern,
    scan_lines,
)

AWS_TOKEN = "AKIA" + "Q7" * 8  # 20 characters
GH_TOKEN = "ghp_" + "A1" * 18  # 40 characters
SLACK_TOKEN = "xoxb-" + "1" * 12
SK_TOKEN = "sk-" + "q8Zr3LmTx9Wv2KpYb7NsHd4F"  # 27 characters, entropy 4.585
ENTROPY_TOKEN = "q8Zr3LmTx9Wv2KpYb7NsHd4F"  # 24 characters, entropy 4.585
LOW_ENTROPY = "a" * 24
ONLY_RULE_NAMES = ("aws-access-key-id", "github-token", "slack-token", "api-key-sk", "high-entropy-string")


class TestTokenPatternValidation(unittest.TestCase):
    def test_prefix_pattern_is_valid(self) -> None:
        pattern = TokenPattern("github-token", prefix="ghp_", min_length=40)
        self.assertEqual(pattern.prefix, "ghp_")
        self.assertEqual(pattern.min_entropy, 0.0)

    def test_entropy_pattern_is_valid(self) -> None:
        pattern = TokenPattern("high", min_length=20, min_entropy=4.5)
        self.assertEqual(pattern.prefix, "")

    def test_int_entropy_is_stored_as_float(self) -> None:
        pattern = TokenPattern("high", min_length=20, min_entropy=4)
        self.assertIsInstance(pattern.min_entropy, float)
        self.assertEqual(pattern.min_entropy, 4.0)

    def test_is_frozen(self) -> None:
        pattern = TokenPattern("github-token", prefix="ghp_")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pattern.name = "other"  # type: ignore[misc]

    def test_name_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern(None, prefix="x")  # type: ignore[arg-type]

    def test_name_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("   ", prefix="x")

    def test_prefix_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("n", prefix=["ghp_"])  # type: ignore[arg-type]

    def test_prefix_must_not_contain_whitespace(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", prefix="gh p")

    def test_prefix_must_be_token_characters(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", prefix="gh*")

    def test_min_length_must_be_int_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("n", prefix="x", min_length=True)
        with self.assertRaises(TypeError):
            TokenPattern("n", prefix="x", min_length="20")  # type: ignore[arg-type]

    def test_min_length_lower_boundary(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", prefix="x", min_length=0)
        self.assertEqual(TokenPattern("n", prefix="x", min_length=1).min_length, 1)

    def test_min_length_upper_boundary(self) -> None:
        self.assertEqual(TokenPattern("n", prefix="x", min_length=4096).min_length, 4096)
        with self.assertRaises(ValueError):
            TokenPattern("n", prefix="x", min_length=4097)

    def test_huge_min_length_is_rejected_not_overflowing(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", prefix="x", min_length=10**400)
        with self.assertRaises(ValueError):
            TokenPattern("n", prefix="x", min_length=-(10**400))

    def test_min_entropy_must_be_real_not_bool(self) -> None:
        with self.assertRaises(TypeError):
            TokenPattern("n", min_length=20, min_entropy=True)
        with self.assertRaises(TypeError):
            TokenPattern("n", min_length=20, min_entropy="4.5")  # type: ignore[arg-type]

    def test_min_entropy_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", min_length=20, min_entropy=float("nan"))
        with self.assertRaises(ValueError):
            TokenPattern("n", min_length=20, min_entropy=float("inf"))

    def test_min_entropy_upper_boundary(self) -> None:
        self.assertEqual(TokenPattern("n", min_length=20, min_entropy=8).min_entropy, 8.0)
        with self.assertRaises(ValueError):
            TokenPattern("n", min_length=20, min_entropy=8.5)

    def test_huge_int_min_entropy_is_rejected_not_overflowing(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", min_length=20, min_entropy=10**400)

    def test_negative_min_entropy_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", prefix="x", min_entropy=-0.1)

    def test_entropy_rule_needs_positive_threshold(self) -> None:
        with self.assertRaises(ValueError):
            TokenPattern("n", min_length=20, min_entropy=0)


class TestScanLinesHappyPath(unittest.TestCase):
    def test_detects_each_default_rule(self) -> None:
        lines = [
            f"aws = {AWS_TOKEN}",
            f"gh = {GH_TOKEN}",
            f"slack = {SLACK_TOKEN}",
            f"sk = {SK_TOKEN}",
            f"entropy = {ENTROPY_TOKEN}",
        ]
        findings = scan_lines(lines)
        self.assertEqual([f.rule for f in findings], list(ONLY_RULE_NAMES))

    def test_finding_positions_are_one_based_line_and_column(self) -> None:
        findings = scan_lines(["x", f"key={GH_TOKEN}"])
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.line_number, 2)
        self.assertEqual(finding.column, 5)
        self.assertEqual(finding.start, 4)
        self.assertEqual(finding.end, 4 + len(GH_TOKEN))

    def test_redacted_line_hides_raw_token(self) -> None:
        line = f"token={GH_TOKEN} end"
        (finding,) = scan_lines([line])
        self.assertEqual(finding.redacted_line, f"token={REDACTED} end")
        self.assertNotIn(GH_TOKEN, finding.redacted_line)

    def test_multiple_tokens_on_one_line_are_all_redacted(self) -> None:
        line = f"{AWS_TOKEN} and {SLACK_TOKEN}"
        findings = scan_lines([line])
        self.assertEqual([f.rule for f in findings], ["aws-access-key-id", "slack-token"])
        for finding in findings:
            self.assertEqual(finding.redacted_line, f"{REDACTED} and {REDACTED}")

    def test_findings_are_sorted_by_line_then_column(self) -> None:
        lines = [f"b {SLACK_TOKEN}", "clean line", f"a {AWS_TOKEN} {GH_TOKEN}"]
        findings = scan_lines(lines)
        keys = [(f.line_number, f.column) for f in findings]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([f.line_number for f in findings], [1, 3, 3])

    def test_output_is_deterministic(self) -> None:
        lines = [f"{AWS_TOKEN} {ENTROPY_TOKEN}", SK_TOKEN]
        self.assertEqual(scan_lines(lines), scan_lines(list(lines)))

    def test_results_are_secret_finding_instances(self) -> None:
        (finding,) = scan_lines([f"x {AWS_TOKEN}"])
        self.assertIsInstance(finding, SecretFinding)

    def test_custom_pattern_is_used(self) -> None:
        pattern = TokenPattern("internal", prefix="int_", min_length=12)
        findings = scan_lines(["id int_abcdefghijk"], patterns=[pattern])
        self.assertEqual([f.rule for f in findings], ["internal"])

    def test_default_patterns_are_a_tuple_of_token_patterns(self) -> None:
        self.assertIsInstance(DEFAULT_PATTERNS, tuple)
        self.assertTrue(all(isinstance(p, TokenPattern) for p in DEFAULT_PATTERNS))


class TestScanLinesEdgeCases(unittest.TestCase):
    def test_empty_sequence_gives_no_findings(self) -> None:
        self.assertEqual(scan_lines([]), [])
        self.assertEqual(scan_lines(()), [])

    def test_empty_string_line_is_clean(self) -> None:
        self.assertEqual(scan_lines([""]), [])

    def test_clean_lines_give_no_findings(self) -> None:
        self.assertEqual(scan_lines(["hello world", "def f(x): return x + 1"]), [])

    def test_empty_allowlist_reports_everything(self) -> None:
        self.assertEqual(len(scan_lines([AWS_TOKEN], allowlist=[])), 1)

    def test_allowlisted_fixture_is_not_reported(self) -> None:
        self.assertEqual(scan_lines([f"x {AWS_TOKEN}"], allowlist=[AWS_TOKEN]), [])

    def test_allowlist_matches_exact_token_only(self) -> None:
        # the allowlist entry is a strict prefix of the token, so it must not match
        findings = scan_lines([f"{GH_TOKEN}X"], allowlist=[GH_TOKEN[:-1]])
        self.assertEqual(len(findings), 1)
        self.assertEqual(scan_lines([GH_TOKEN], allowlist=[GH_TOKEN]), [])

    def test_allowlist_accepts_frozenset_and_tuple(self) -> None:
        self.assertEqual(scan_lines([AWS_TOKEN], allowlist=frozenset({AWS_TOKEN})), [])
        self.assertEqual(scan_lines([AWS_TOKEN], allowlist=(AWS_TOKEN,)), [])

    def test_allowlisted_token_is_kept_visible_in_redacted_line(self) -> None:
        line = f"{AWS_TOKEN} {SLACK_TOKEN}"
        (finding,) = scan_lines([line], allowlist=[AWS_TOKEN])
        self.assertEqual(finding.redacted_line, f"{AWS_TOKEN} {REDACTED}")

    def test_prefix_token_at_min_length_boundary_is_reported(self) -> None:
        pattern = TokenPattern("p", prefix="pk_", min_length=10)
        self.assertEqual(len(scan_lines(["pk_" + "a" * 7], patterns=[pattern])), 1)

    def test_prefix_token_below_min_length_is_not_reported(self) -> None:
        pattern = TokenPattern("p", prefix="pk_", min_length=10)
        self.assertEqual(scan_lines(["pk_" + "a" * 6], patterns=[pattern]), [])

    def test_prefix_needs_a_body(self) -> None:
        pattern = TokenPattern("p", prefix="pk_", min_length=1)
        self.assertEqual(scan_lines(["pk_ alone"], patterns=[pattern]), [])

    def test_prefix_must_start_a_token(self) -> None:
        pattern = TokenPattern("p", prefix="pk_", min_length=4)
        self.assertEqual(scan_lines(["xpk_abcdef"], patterns=[pattern]), [])

    def test_prefix_token_ends_at_non_token_character(self) -> None:
        pattern = TokenPattern("p", prefix="pk_", min_length=4)
        # the body run continues into '.', which ends the token; still a match
        self.assertEqual(len(scan_lines(["pk_abcd.ef"], patterns=[pattern])), 1)

    def test_entropy_token_at_min_length_boundary_is_reported(self) -> None:
        pattern = TokenPattern("e", min_length=24, min_entropy=4.5)
        self.assertEqual(len(scan_lines([ENTROPY_TOKEN], patterns=[pattern])), 1)

    def test_entropy_token_below_min_length_is_not_reported(self) -> None:
        pattern = TokenPattern("e", min_length=25, min_entropy=4.5)
        self.assertEqual(scan_lines([ENTROPY_TOKEN], patterns=[pattern]), [])

    def test_low_entropy_run_is_not_reported(self) -> None:
        pattern = TokenPattern("e", min_length=20, min_entropy=4.5)
        self.assertEqual(scan_lines([LOW_ENTROPY], patterns=[pattern]), [])

    def test_entropy_threshold_boundary_is_inclusive(self) -> None:
        # ENTROPY_TOKEN has entropy 4.585..., so a threshold equal to its entropy passes
        lower = TokenPattern("e", min_length=20, min_entropy=4.5)
        higher = TokenPattern("e", min_length=20, min_entropy=4.6)
        self.assertEqual(len(scan_lines([ENTROPY_TOKEN], patterns=[lower])), 1)
        self.assertEqual(scan_lines([ENTROPY_TOKEN], patterns=[higher]), [])

    def test_prefix_entropy_is_measured_on_body_only(self) -> None:
        body_ok = TokenPattern("p", prefix="sk-", min_length=10, min_entropy=4.5)
        self.assertEqual(len(scan_lines([SK_TOKEN], patterns=[body_ok])), 1)
        body_flat = TokenPattern("p", prefix="sk-", min_length=10, min_entropy=4.5)
        self.assertEqual(scan_lines(["sk-" + "a" * 24], patterns=[body_flat]), [])

    def test_overlapping_matches_are_reported_once(self) -> None:
        # the GitHub token also satisfies the entropy rule; the longer match wins
        findings = scan_lines([GH_TOKEN])
        self.assertEqual([f.rule for f in findings], ["github-token"])

    def test_tie_on_span_goes_to_earlier_pattern(self) -> None:
        first = TokenPattern("first", min_length=20, min_entropy=4.5)
        second = TokenPattern("second", min_length=20, min_entropy=4.5)
        findings = scan_lines([ENTROPY_TOKEN], patterns=[first, second])
        self.assertEqual([f.rule for f in findings], ["first"])

    def test_unicode_before_token_shifts_column(self) -> None:
        (finding,) = scan_lines([f"é {AWS_TOKEN}"])
        self.assertEqual(finding.column, 3)

    def test_tuple_of_lines_is_accepted(self) -> None:
        self.assertEqual(len(scan_lines((f"x {AWS_TOKEN}",))), 1)


class TestScanLinesInvalidInput(unittest.TestCase):
    def test_lines_must_be_a_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines("abc")  # type: ignore[arg-type]

    def test_lines_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(b"abc")  # type: ignore[arg-type]

    def test_lines_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(None)  # type: ignore[arg-type]

    def test_lines_must_not_be_a_set(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines({"x"})  # type: ignore[arg-type]

    def test_line_must_be_str_not_none(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["ok", None])  # type: ignore[list-item]

    def test_line_must_be_str_not_list(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([["a", "b"]])  # type: ignore[list-item]

    def test_line_must_be_str_not_bytes(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([b"abc"])  # type: ignore[list-item]

    def test_line_with_newline_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["one\ntwo"])

    def test_line_with_carriage_return_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["one\rtwo"])

    def test_patterns_must_be_a_sequence(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], patterns=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(["x"], patterns="github")  # type: ignore[arg-type]

    def test_patterns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["x"], patterns=[])

    def test_patterns_must_be_token_patterns(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], patterns=["ghp_"])  # type: ignore[list-item]

    def test_pattern_names_must_be_unique(self) -> None:
        a = TokenPattern("same", prefix="aa_")
        b = TokenPattern("same", prefix="bb_")
        with self.assertRaises(ValueError):
            scan_lines(["x"], patterns=[a, b])

    def test_allowlist_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], allowlist=AWS_TOKEN)  # type: ignore[arg-type]

    def test_allowlist_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], allowlist=b"abc")  # type: ignore[arg-type]

    def test_allowlist_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], allowlist=42)  # type: ignore[arg-type]

    def test_allowlist_entries_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], allowlist=[["nested"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines(["x"], allowlist=[None])  # type: ignore[list-item]

    def test_allowlist_entries_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["x"], allowlist=[""])

    def test_allowlist_none_means_no_allowlist(self) -> None:
        self.assertEqual(len(scan_lines([AWS_TOKEN], allowlist=None)), 1)


if __name__ == "__main__":
    unittest.main()
