"""Unit tests for repo_ready.d28d_secret_scan_118 (variant d28d-118)."""

from __future__ import annotations

import dataclasses
import unittest

from repo_ready.d28d_secret_scan_118 import (
    DEFAULT_RULES,
    MAX_TOKEN_LENGTH,
    EntropyRule,
    Finding,
    PrefixRule,
    redact_text,
    scan_lines,
)

# Fixtures are assembled at run time so no credential-shaped literal appears in source.
AWS_KEY = "AK" + "IA" + "ZQ3W7XJ2LMNB4PKT"
GITHUB_TOKEN = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SLACK_TOKEN = "xo" + "xb-" + "1" * 12
HIGH_ENTROPY = "Qz9xRt4LmW8vKc2Nb7Hp"  # 20 chars, letters and digits, high entropy
PLAIN_WORD = "abcdefghijklmnopqrstuvwxyz"  # long but no digit
REPEATED = "a1" * 10  # has letters and digits but entropy of 1 bit


class TestPrefixRuleValidation(unittest.TestCase):
    def test_valid_rule_is_frozen(self) -> None:
        rule = PrefixRule("svc-token", "svc_", min_body_length=4)
        self.assertEqual((rule.name, rule.prefix, rule.min_body_length), ("svc-token", "svc_", 4))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            rule.prefix = "x"  # type: ignore[misc]

    def test_default_body_length(self) -> None:
        self.assertEqual(PrefixRule("n", "p_").min_body_length, 16)

    def test_name_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            PrefixRule(None, "p_")  # type: ignore[arg-type]

    def test_name_must_match_pattern(self) -> None:
        with self.assertRaises(ValueError):
            PrefixRule("bad name", "p_")
        with self.assertRaises(ValueError):
            PrefixRule("", "p_")

    def test_prefix_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            PrefixRule("n", b"p_")  # type: ignore[arg-type]

    def test_prefix_must_be_non_empty(self) -> None:
        with self.assertRaises(ValueError):
            PrefixRule("n", "")

    def test_prefix_rejects_whitespace_and_control_characters(self) -> None:
        with self.assertRaises(ValueError):
            PrefixRule("n", "a b")
        with self.assertRaises(ValueError):
            PrefixRule("n", "a\x00")

    def test_body_length_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            PrefixRule("n", "p_", min_body_length=8.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PrefixRule("n", "p_", min_body_length=True)

    def test_body_length_bounds(self) -> None:
        with self.assertRaises(ValueError):
            PrefixRule("n", "p_", min_body_length=0)
        with self.assertRaises(ValueError):
            PrefixRule("n", "p_", min_body_length=MAX_TOKEN_LENGTH + 1)
        with self.assertRaises(ValueError):
            PrefixRule("n", "p_", min_body_length=10**30)
        self.assertEqual(PrefixRule("n", "p_", min_body_length=MAX_TOKEN_LENGTH).min_body_length, MAX_TOKEN_LENGTH)


class TestEntropyRuleValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        rule = EntropyRule("e")
        self.assertEqual((rule.min_length, rule.min_entropy), (20, 3.5))

    def test_int_entropy_is_converted_to_float(self) -> None:
        rule = EntropyRule("e", min_entropy=4)
        self.assertIsInstance(rule.min_entropy, float)
        self.assertEqual(rule.min_entropy, 4.0)

    def test_entropy_must_be_number(self) -> None:
        with self.assertRaises(TypeError):
            EntropyRule("e", min_entropy="3.5")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            EntropyRule("e", min_entropy=True)  # type: ignore[arg-type]

    def test_entropy_bounds(self) -> None:
        with self.assertRaises(ValueError):
            EntropyRule("e", min_entropy=-0.1)
        with self.assertRaises(ValueError):
            EntropyRule("e", min_entropy=8.5)
        with self.assertRaises(ValueError):
            EntropyRule("e", min_entropy=float("nan"))
        with self.assertRaises(ValueError):
            EntropyRule("e", min_entropy=float("inf"))

    def test_huge_int_entropy_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            EntropyRule("e", min_entropy=10**400)

    def test_entropy_bounds_inclusive(self) -> None:
        self.assertEqual(EntropyRule("e", min_entropy=0).min_entropy, 0.0)
        self.assertEqual(EntropyRule("e", min_entropy=8).min_entropy, 8.0)

    def test_min_length_validation(self) -> None:
        with self.assertRaises(TypeError):
            EntropyRule("e", min_length="20")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EntropyRule("e", min_length=0)
        with self.assertRaises(ValueError):
            EntropyRule("e", min_length=MAX_TOKEN_LENGTH + 1)


class TestDefaultRules(unittest.TestCase):
    def test_default_rules_cover_prefix_and_entropy(self) -> None:
        names = [rule.name for rule in DEFAULT_RULES]
        self.assertEqual(
            names,
            ["aws-access-key-id", "github-token", "slack-token", "high-entropy-token"],
        )
        self.assertIsInstance(DEFAULT_RULES[-1], EntropyRule)

    def test_default_rules_detect_each_shape(self) -> None:
        findings = scan_lines([AWS_KEY, GITHUB_TOKEN, SLACK_TOKEN])
        self.assertEqual([f.rule for f in findings], ["aws-access-key-id", "github-token", "slack-token"])


class TestHappyPath(unittest.TestCase):
    def test_prefix_finding_position_and_redaction(self) -> None:
        line = f"aws = {AWS_KEY}"
        (finding,) = scan_lines([line])
        self.assertEqual(finding.line_number, 1)
        self.assertEqual(finding.column, line.index(AWS_KEY) + 1)
        self.assertEqual(finding.rule, "aws-access-key-id")
        self.assertEqual(finding.redacted_line, "aws = [REDACTED:aws-access-key-id]")

    def test_raw_secret_never_in_findings(self) -> None:
        findings = scan_lines([f"{GITHUB_TOKEN} {SLACK_TOKEN}", f"x={AWS_KEY}"])
        for finding in findings:
            self.assertNotIn(GITHUB_TOKEN, finding.redacted_line)
            self.assertNotIn(SLACK_TOKEN, finding.redacted_line)
            self.assertNotIn(AWS_KEY, finding.redacted_line)

    def test_entropy_rule_detects_high_entropy_token(self) -> None:
        rules = (EntropyRule("ent", min_length=20, min_entropy=3.5),)
        (finding,) = scan_lines([f"token={HIGH_ENTROPY};"], rules=rules)
        self.assertEqual(finding.rule, "ent")
        self.assertEqual(finding.column, len("token=") + 1)
        self.assertEqual(finding.redacted_line, "token=[REDACTED:ent];")

    def test_multiple_findings_on_one_line_are_redacted_together(self) -> None:
        line = f"{AWS_KEY} and {SLACK_TOKEN}"
        findings = scan_lines([line])
        self.assertEqual(len(findings), 2)
        self.assertEqual(findings[0].redacted_line, "[REDACTED:aws-access-key-id] and [REDACTED:slack-token]")
        self.assertEqual(findings[0].redacted_line, findings[1].redacted_line)

    def test_custom_prefix_rule(self) -> None:
        rules = (PrefixRule("svc", "svc_", min_body_length=4),)
        (finding,) = scan_lines(["use svc_abcd1234 now"], rules=rules)
        self.assertEqual(finding, Finding(1, 5, "svc", "use [REDACTED:svc] now"))

    def test_list_and_tuple_rules_are_accepted(self) -> None:
        rules = [PrefixRule("svc", "svc_", min_body_length=4)]
        self.assertEqual(len(scan_lines(["svc_abcd"], rules=rules)), 1)

    def test_finding_is_frozen(self) -> None:
        (finding,) = scan_lines([AWS_KEY])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.column = 9  # type: ignore[misc]


class TestBoundaries(unittest.TestCase):
    def test_prefix_body_one_short_is_not_reported(self) -> None:
        short = "AKIA" + "A" * 15
        self.assertEqual(scan_lines([short], rules=(PrefixRule("aws", "AKIA", 16),)), ())

    def test_prefix_body_exact_length_is_reported(self) -> None:
        exact = "AKIA" + "A" * 16
        self.assertEqual(len(scan_lines([exact], rules=(PrefixRule("aws", "AKIA", 16),))), 1)

    def test_prefix_inside_longer_word_is_not_reported(self) -> None:
        glued = "XAKIA" + "A" * 16
        self.assertEqual(scan_lines([glued], rules=(PrefixRule("aws", "AKIA", 16),)), ())

    def test_prefix_at_line_start_and_end(self) -> None:
        self.assertEqual(len(scan_lines([AWS_KEY])), 1)
        self.assertEqual(scan_lines([AWS_KEY])[0].column, 1)

    def test_entropy_length_boundary(self) -> None:
        rules = (EntropyRule("e", min_length=20, min_entropy=0.0),)
        self.assertEqual(scan_lines(["a1" + "b2" * 8 + "c3"], rules=rules)[0].column, 1)
        self.assertEqual(scan_lines(["a1" + "b2" * 8], rules=rules), ())

    def test_entropy_threshold_boundary(self) -> None:
        # 20 chars with 2 distinct letters and digits evenly split: entropy exactly 1.0
        token = "a1" * 10
        self.assertEqual(scan_lines([token], rules=(EntropyRule("e", 20, 1.0),))[0].rule, "e")
        self.assertEqual(scan_lines([token], rules=(EntropyRule("e", 20, 1.01),)), ())

    def test_entropy_rule_requires_digit_and_letter(self) -> None:
        self.assertEqual(scan_lines([PLAIN_WORD], rules=(EntropyRule("e", 20, 0.0),)), ())
        self.assertEqual(scan_lines(["1" * 25], rules=(EntropyRule("e", 20, 0.0),)), ())

    def test_entropy_token_charset_includes_base64_symbols(self) -> None:
        token = "Qz9+/xRt4LmW8vKc2Nb7Hp"
        (finding,) = scan_lines([token], rules=(EntropyRule("e", 20, 3.5),))
        self.assertEqual(finding.redacted_line, "[REDACTED:e]")

    def test_entropy_run_is_maximal(self) -> None:
        # A longer run is reported once, from its first character.
        (finding,) = scan_lines(["x" + HIGH_ENTROPY], rules=(EntropyRule("e", 20, 3.5),))
        self.assertEqual(finding.column, 1)
        self.assertEqual(finding.redacted_line, "[REDACTED:e]")

    def test_key_equals_value_splits_into_separate_runs(self) -> None:
        (finding,) = scan_lines([f"key={HIGH_ENTROPY}"], rules=(EntropyRule("e", 20, 3.5),))
        self.assertEqual(finding.redacted_line, "key=[REDACTED:e]")

    def test_base64_padding_is_part_of_token(self) -> None:
        token = HIGH_ENTROPY + "=="
        (finding,) = scan_lines([token], rules=(EntropyRule("e", 20, 3.5),))
        self.assertEqual(finding.redacted_line, "[REDACTED:e]")

    def test_entropy_min_length_applies_to_whole_run(self) -> None:
        rules = (EntropyRule("e", 20, 3.5),)
        self.assertEqual(scan_lines([HIGH_ENTROPY[:19]], rules=rules), ())

    def test_low_entropy_repeated_token_not_reported(self) -> None:
        self.assertEqual(scan_lines([REPEATED], rules=(EntropyRule("e", 20, 3.5),)), ())


class TestAllowlist(unittest.TestCase):
    def test_allowlisted_fixture_is_not_reported(self) -> None:
        self.assertEqual(scan_lines([AWS_KEY], allowlist=[AWS_KEY]), ())

    def test_allowlist_does_not_hide_other_tokens(self) -> None:
        findings = scan_lines([f"{AWS_KEY} {GITHUB_TOKEN}"], allowlist={AWS_KEY})
        self.assertEqual([f.rule for f in findings], ["github-token"])

    def test_allowlisted_token_is_not_reported_by_later_entropy_rule(self) -> None:
        self.assertEqual(scan_lines([HIGH_ENTROPY], allowlist=[HIGH_ENTROPY]), ())

    def test_allowlist_matches_exact_token_only(self) -> None:
        findings = scan_lines([HIGH_ENTROPY + "x"], allowlist=[HIGH_ENTROPY])
        self.assertEqual(len(findings), 1)

    def test_allowlist_accepts_generators_and_none(self) -> None:
        self.assertEqual(scan_lines([AWS_KEY], allowlist=(t for t in [AWS_KEY])), ())
        self.assertEqual(len(scan_lines([AWS_KEY], allowlist=None)), 1)
        self.assertEqual(len(scan_lines([AWS_KEY], allowlist=())), 1)

    def test_allowlist_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=AWS_KEY)  # type: ignore[arg-type]

    def test_allowlist_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=b"x")  # type: ignore[arg-type]

    def test_allowlist_must_not_be_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=5)  # type: ignore[arg-type]

    def test_allowlist_entries_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=[["nested"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY], allowlist=[None])  # type: ignore[list-item]

    def test_allowlist_entries_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines([AWS_KEY], allowlist=[""])


class TestOrderingAndOverlap(unittest.TestCase):
    def test_results_sorted_by_line_column_rule(self) -> None:
        lines = [f"z {SLACK_TOKEN}", f"{GITHUB_TOKEN} {AWS_KEY}"]
        findings = scan_lines(lines)
        keys = [(f.line_number, f.column, f.rule) for f in findings]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([f.line_number for f in findings], [1, 2, 2])

    def test_earlier_rule_wins_overlap(self) -> None:
        rules = (PrefixRule("first", "AKIA", 4), EntropyRule("second", 20, 0.0))
        findings = scan_lines([AWS_KEY], rules=rules)
        self.assertEqual([f.rule for f in findings], ["first"])

    def test_rule_order_is_respected(self) -> None:
        rules = (EntropyRule("second", 20, 0.0), PrefixRule("first", "AKIA", 4))
        findings = scan_lines([AWS_KEY], rules=rules)
        self.assertEqual([f.rule for f in findings], ["second"])

    def test_same_line_findings_have_consistent_redacted_text(self) -> None:
        findings = scan_lines([f"{AWS_KEY}|{SLACK_TOKEN}"])
        self.assertTrue(all(f.redacted_line == findings[0].redacted_line for f in findings))

    def test_scan_is_deterministic(self) -> None:
        lines = [f"{AWS_KEY} {HIGH_ENTROPY}", "", f"{GITHUB_TOKEN}"]
        self.assertEqual(scan_lines(lines), scan_lines(list(lines)))


class TestEmptyAndNonMatching(unittest.TestCase):
    def test_empty_input_returns_empty_tuple(self) -> None:
        self.assertEqual(scan_lines([]), ())
        self.assertEqual(scan_lines(()), ())

    def test_empty_lines_are_counted_but_not_reported(self) -> None:
        findings = scan_lines(["", "", AWS_KEY])
        self.assertEqual(findings[0].line_number, 3)

    def test_clean_text_returns_no_findings(self) -> None:
        self.assertEqual(scan_lines(["hello world", "x = 1"]), ())

    def test_empty_rules_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["x"], rules=())
        with self.assertRaises(ValueError):
            scan_lines(["x"], rules=[])


class TestMalformedInput(unittest.TestCase):
    def test_lines_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(AWS_KEY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(iter([AWS_KEY]))  # type: ignore[arg-type]

    def test_line_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([b"bytes"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines([["nested"]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines([None])  # type: ignore[list-item]

    def test_line_must_not_contain_terminators(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines([f"{AWS_KEY}\n"])
        with self.assertRaises(ValueError):
            scan_lines(["a\rb"])

    def test_rules_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], rules=PrefixRule("n", "p_"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(["x"], rules=None)  # type: ignore[arg-type]

    def test_rules_must_hold_rule_objects(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines(["x"], rules=("AKIA",))  # type: ignore[arg-type]

    def test_duplicate_rule_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scan_lines(["x"], rules=(PrefixRule("n", "a_"), EntropyRule("n")))

    def test_rejected_input_never_partially_returns(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines([AWS_KEY, 5])  # type: ignore[list-item]


class TestRedactText(unittest.TestCase):
    def test_replaces_spans(self) -> None:
        self.assertEqual(redact_text("a SECRET b", [(2, 8, "r")]), "a [REDACTED:r] b")

    def test_no_spans_returns_text(self) -> None:
        self.assertEqual(redact_text("plain", []), "plain")

    def test_spans_may_be_unsorted(self) -> None:
        self.assertEqual(redact_text("xaay", [(2, 3, "b"), (1, 2, "a")]), "x[REDACTED:a][REDACTED:b]y")

    def test_overlapping_spans_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_text("abcdef", [(0, 3, "a"), (2, 4, "b")])

    def test_out_of_range_or_empty_span_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_text("abc", [(0, 4, "a")])
        with self.assertRaises(ValueError):
            redact_text("abc", [(1, 1, "a")])
        with self.assertRaises(ValueError):
            redact_text("abc", [(-1, 2, "a")])

    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(b"abc", [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
