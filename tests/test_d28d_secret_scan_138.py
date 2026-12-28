import dataclasses
import unittest

from repo_ready.d28d_secret_scan_138 import (
    LineFinding,
    TokenRule,
    redact_token,
    scan_line,
    scan_lines,
    shannon_entropy,
)

PREFIX_RULE = TokenRule("prefix_token", prefix="ghp_", min_length=8)
ENTROPY_RULE = TokenRule("entropy_token", min_length=8, min_entropy=3.0)


class TestTokenRule(unittest.TestCase):
    def test_defaults(self) -> None:
        rule = TokenRule("r", prefix="ab")
        self.assertEqual((rule.prefix, rule.min_length, rule.min_entropy), ("ab", 8, 0.0))

    def test_rule_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            PREFIX_RULE.prefix = "x"  # type: ignore[misc]

    def test_invalid_rule_id(self) -> None:
        with self.assertRaises(ValueError):
            TokenRule("  ", prefix="ab")
        with self.assertRaises(ValueError):
            TokenRule("", prefix="ab")
        with self.assertRaises(ValueError):
            TokenRule(3, prefix="ab")  # type: ignore[arg-type]

    def test_invalid_prefix(self) -> None:
        with self.assertRaises(TypeError):
            TokenRule("r", prefix=5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TokenRule("r", prefix="a b")
        with self.assertRaises(ValueError):
            TokenRule("r", prefix="\u00e9t")

    def test_invalid_min_length(self) -> None:
        with self.assertRaises(ValueError):
            TokenRule("r", prefix="ab", min_length=0)
        with self.assertRaises(TypeError):
            TokenRule("r", prefix="ab", min_length=True)
        with self.assertRaises(TypeError):
            TokenRule("r", prefix="ab", min_length=8.0)  # type: ignore[arg-type]

    def test_invalid_min_entropy(self) -> None:
        with self.assertRaises(ValueError):
            TokenRule("r", prefix="ab", min_entropy=-1.0)
        with self.assertRaises(ValueError):
            TokenRule("r", prefix="ab", min_entropy=float("nan"))
        with self.assertRaises(TypeError):
            TokenRule("r", prefix="ab", min_entropy="3")  # type: ignore[arg-type]

    def test_rule_needs_prefix_or_entropy(self) -> None:
        with self.assertRaises(ValueError):
            TokenRule("r")
        self.assertEqual(TokenRule("r", min_entropy=1.0).min_entropy, 1.0)


class TestHelpers(unittest.TestCase):
    def test_shannon_entropy(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertEqual(shannon_entropy("ab"), 1.0)
        self.assertEqual(shannon_entropy("abcdefgh"), 3.0)

    def test_shannon_entropy_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            shannon_entropy(None)  # type: ignore[arg-type]

    def test_redact_token(self) -> None:
        self.assertEqual(redact_token("ghp_abc123"), "ghp_****")
        self.assertEqual(redact_token("abc"), "abc****")

    def test_redact_token_errors(self) -> None:
        with self.assertRaises(ValueError):
            redact_token("")
        with self.assertRaises(TypeError):
            redact_token(b"abc")  # type: ignore[arg-type]


class TestScanLine(unittest.TestCase):
    def test_prefix_token_is_reported_and_redacted(self) -> None:
        findings = scan_line("key: ghp_abc123 end", 4, [PREFIX_RULE])
        self.assertEqual(
            findings,
            [LineFinding("prefix_token", 4, 6, "ghp_****", "key: ghp_**** end")],
        )

    def test_multiple_findings_are_ordered_by_column(self) -> None:
        findings = scan_line("ghp_abc123 ghp_zzzzzzzz", 1, [PREFIX_RULE])
        self.assertEqual(
            [(f.column, f.token_preview) for f in findings],
            [(1, "ghp_****"), (12, "ghp_****")],
        )
        self.assertEqual(findings[0].redacted_line, "ghp_**** ghp_****")

    def test_short_or_wrong_prefix_is_ignored(self) -> None:
        self.assertEqual(scan_line("ghp_abc ghp_x xghp_abc123", 1, [PREFIX_RULE]), [])

    def test_length_boundary_is_inclusive(self) -> None:
        self.assertEqual(len(scan_line("ghp_abcd", 1, [PREFIX_RULE])), 1)
        self.assertEqual(scan_line("ghp_abc", 1, [PREFIX_RULE]), [])

    def test_entropy_boundary_is_inclusive(self) -> None:
        findings = scan_line("abcdefgh aaaaaaaa abcdefg", 1, [ENTROPY_RULE])
        self.assertEqual([(f.column, f.token_preview) for f in findings], [(1, "abcd****")])

    def test_allowlisted_token_is_ignored(self) -> None:
        self.assertEqual(scan_line("ghp_abc123", 1, [PREFIX_RULE], ["ghp_abc123"]), [])
        self.assertEqual(
            len(scan_line("ghp_abc123 ghp_zzzzzzzz", 1, [PREFIX_RULE], ["ghp_abc123"])), 1
        )

    def test_first_matching_rule_wins(self) -> None:
        findings = scan_line("ghp_abcdefgh", 1, [PREFIX_RULE, ENTROPY_RULE])
        self.assertEqual([f.rule_id for f in findings], ["prefix_token"])

    def test_empty_inputs_yield_nothing(self) -> None:
        self.assertEqual(scan_line("", 1, [PREFIX_RULE]), [])
        self.assertEqual(scan_line("ghp_abc123", 1, []), [])
        self.assertEqual(scan_line("   ", 1, [PREFIX_RULE]), [])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            scan_line(None, 1, [PREFIX_RULE])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_line("x", True, [PREFIX_RULE])
        with self.assertRaises(ValueError):
            scan_line("x", 0, [PREFIX_RULE])
        with self.assertRaises(TypeError):
            scan_line("x", 1, "ghp_")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_line("x", 1, [object()])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            scan_line("x", 1, [PREFIX_RULE, TokenRule("prefix_token", prefix="a")])

    def test_invalid_allowlist(self) -> None:
        with self.assertRaises(TypeError):
            scan_line("x", 1, [PREFIX_RULE], "ghp_abc123")
        with self.assertRaises(ValueError):
            scan_line("x", 1, [PREFIX_RULE], [""])
        with self.assertRaises(TypeError):
            scan_line("x", 1, [PREFIX_RULE], [5])  # type: ignore[list-item]


class TestAwkwardCases(unittest.TestCase):
    def test_every_finding_carries_the_fully_redacted_line(self) -> None:
        findings = scan_line("a ghp_abc123 b ghp_zzzzzzzz", 2, [PREFIX_RULE])
        self.assertEqual(len(findings), 2)
        for finding in findings:
            self.assertEqual(finding.redacted_line, "a ghp_**** b ghp_****")
            self.assertEqual(finding.line_number, 2)

    def test_token_at_end_of_line(self) -> None:
        findings = scan_line("token ghp_abc123", 1, [PREFIX_RULE])
        self.assertEqual([(f.column, f.redacted_line) for f in findings], [(7, "token ghp_****")])

    def test_prefix_and_entropy_must_both_hold(self) -> None:
        rule = TokenRule("both", prefix="ghp_", min_length=8, min_entropy=3.0)
        self.assertEqual(scan_line("ghp_aaaaaaaa", 1, [rule]), [])
        self.assertEqual(len(scan_line("ghp_abcdefgh", 1, [rule])), 1)

    def test_mixed_rules_on_one_line_are_ordered_by_column(self) -> None:
        findings = scan_line("abcdefgh ghp_abc123", 1, [PREFIX_RULE, ENTROPY_RULE])
        self.assertEqual(
            [(f.rule_id, f.column) for f in findings],
            [("entropy_token", 1), ("prefix_token", 10)],
        )

    def test_tuple_of_lines_is_accepted(self) -> None:
        findings = scan_lines(("ghp_abc123",), (PREFIX_RULE,))
        self.assertEqual([f.line_number for f in findings], [1])


class TestScanLines(unittest.TestCase):
    def test_numbers_lines_from_one(self) -> None:
        findings = scan_lines(["", "ghp_abc123", "x ghp_abc123"], [PREFIX_RULE])
        self.assertEqual(
            [(f.line_number, f.column) for f in findings],
            [(2, 1), (3, 3)],
        )

    def test_empty_inputs(self) -> None:
        self.assertEqual(scan_lines([], [PREFIX_RULE]), [])
        self.assertEqual(scan_lines(["ghp_abc123"], []), [])

    def test_allowlist_applies_to_all_lines(self) -> None:
        self.assertEqual(scan_lines(["ghp_abc123", "ghp_abc123"], [PREFIX_RULE], ["ghp_abc123"]), [])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            scan_lines("ghp_abc123", [PREFIX_RULE])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            scan_lines(["ok", 7], [PREFIX_RULE])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            scan_lines(["ok"], None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
