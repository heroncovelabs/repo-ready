import unittest

from repo_ready.license_gate_d27n2_123 import (
    AndExpr,
    Component,
    Decision,
    LicenseExpressionError,
    LicensePolicy,
    LicenseRef,
    OrExpr,
    UnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"}),
    denied=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParserPrecedenceAndStructure(unittest.TestCase):
    """C1 / C4: nested AND/OR precedence and parentheses."""

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, OrExpr)
        self.assertEqual(node.operands[0], LicenseRef("MIT"))
        self.assertIsInstance(node.operands[1], AndExpr)

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, AndExpr)
        self.assertIsInstance(node.operands[0], OrExpr)

    def test_nested_and_or_precedence_evaluates_correctly(self) -> None:
        # OR(MIT, AND(GPL-2.0-only, AGPL-3.0-only)) -> best of allow and deny -> allow
        self.assertIs(
            evaluate_expression(
                "MIT OR GPL-2.0-only AND AGPL-3.0-only", POLICY
            ),
            Decision.ALLOW,
        )
        # AND(OR(AGPL-3.0-only, MIT), GPL-2.0-only) -> AND(allow, review) -> review
        self.assertIs(
            evaluate_expression(
                "(AGPL-3.0-only OR MIT) AND GPL-2.0-only", POLICY
            ),
            Decision.REVIEW,
        )
        # AND(OR(AGPL-3.0-only, Unknown), MIT) -> AND(deny, allow) -> deny
        self.assertIs(
            evaluate_expression("(AGPL-3.0-only OR Unknown-1.0) AND MIT", POLICY),
            Decision.DENY,
        )

    def test_operator_keywords_are_case_insensitive(self) -> None:
        self.assertIs(evaluate_expression("mit or agpl-3.0-only", POLICY), Decision.ALLOW)

    def test_plus_suffix_is_part_of_license_id(self) -> None:
        node = parse_expression("GPL-2.0-only+")
        self.assertEqual(node, LicenseRef("GPL-2.0-only+"))


class TestWithExceptions(unittest.TestCase):
    """C1 / C4: WITH exceptions."""

    def test_with_builds_license_ref_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node, LicenseRef("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_whole_with_entry_overrides_license_alone(self) -> None:
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        self.assertIs(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy),
            Decision.ALLOW,
        )
        # Without the exception the license alone is still denied.
        self.assertIs(evaluate_expression("GPL-2.0-only", policy), Decision.DENY)

    def test_with_falls_back_to_license_alone_when_whole_unlisted(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"GPL-2.0-only"}))
        self.assertIs(
            evaluate_expression("GPL-2.0-only WITH Some-exception", policy),
            Decision.ALLOW,
        )

    def test_whole_with_entry_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(
            allowed=frozenset({"MIT WITH Foo"}),
            denied=frozenset({"MIT WITH Foo"}),
        )
        self.assertIs(evaluate_expression("MIT WITH Foo", policy), Decision.DENY)

    def test_with_on_compound_group_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0) WITH Foo")

    def test_with_without_exception_id_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH")

    def test_double_with_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH A WITH B")


class TestPolicyDecisions(unittest.TestCase):
    """C2 / C4: policy pass/fail and per-license decisions."""

    def test_allowed_license_is_allowed(self) -> None:
        self.assertIs(evaluate_expression("MIT", POLICY), Decision.ALLOW)

    def test_review_license_needs_review(self) -> None:
        self.assertIs(evaluate_expression("GPL-2.0-only", POLICY), Decision.REVIEW)

    def test_denied_license_is_denied(self) -> None:
        self.assertIs(evaluate_expression("AGPL-3.0-only", POLICY), Decision.DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertIs(evaluate_expression("Unknown-1.0", POLICY), Decision.DENY)

    def test_denylist_wins_when_several_lists_name_license(self) -> None:
        policy = LicensePolicy(
            allowed=frozenset({"X-1.0"}),
            denied=frozenset({"X-1.0"}),
            review=frozenset({"X-1.0"}),
        )
        self.assertIs(evaluate_expression("X-1.0", policy), Decision.DENY)

    def test_or_with_one_forbidden_and_one_unknown_is_not_allowed(self) -> None:
        # Regression: one half denied, the other unlisted (denied). OR takes
        # the best of two denials, so the whole expression must not pass.
        self.assertIs(
            evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY),
            Decision.DENY,
        )

    def test_or_takes_best_of_its_parts(self) -> None:
        self.assertIs(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY), Decision.ALLOW
        )

    def test_and_takes_worst_of_its_parts(self) -> None:
        self.assertIs(
            evaluate_expression("MIT AND GPL-2.0-only", POLICY), Decision.REVIEW
        )
        self.assertIs(
            evaluate_expression("MIT AND AGPL-3.0-only", POLICY), Decision.DENY
        )

    def test_ids_match_case_insensitively(self) -> None:
        self.assertIs(evaluate_expression("mit", POLICY), Decision.ALLOW)
        self.assertIs(evaluate_expression("agpl-3.0-ONLY", POLICY), Decision.DENY)

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR MIT")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())
        self.assertEqual(report.review, ())

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "GPL-2.0-only"),
                Component("bad", "AGPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {"ok": Decision.ALLOW, "copyleft": Decision.REVIEW, "bad": Decision.DENY},
        )
        self.assertEqual([d.name for d in report.denied], ["bad"])
        self.assertEqual([d.name for d in report.review], ["copyleft"])
        self.assertTrue(all(d.reason for d in report.decisions))

    def test_inventory_accepts_mappings(self) -> None:
        report = evaluate_inventory(
            [{"name": "pkg", "license": "MIT"}], POLICY
        )
        self.assertTrue(report.passed)


class TestMissingAndMalformedLicenses(unittest.TestCase):
    """C3: fail-closed handling per component."""

    def test_missing_license_is_denied_with_reason(self) -> None:
        decision = evaluate_component(Component("nolic"), POLICY)
        self.assertIs(decision.decision, Decision.DENY)
        self.assertIn("missing", decision.reason)

    def test_blank_license_is_denied(self) -> None:
        decision = evaluate_component(Component("blank", "   "), POLICY)
        self.assertIs(decision.decision, Decision.DENY)

    def test_malformed_license_is_denied_and_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                Component("broken", "MIT AND (Apache-2.0"),
                Component("fine", "MIT"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        by_name = {d.name: d for d in report.decisions}
        self.assertIs(by_name["broken"].decision, Decision.DENY)
        self.assertIn("malformed", by_name["broken"].reason)
        self.assertIs(by_name["fine"].decision, Decision.ALLOW)

    def test_non_string_mapping_license_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": 42}], POLICY)
        self.assertIs(report.decisions[0].decision, Decision.DENY)

    def test_invalid_inventory_entry_is_denied(self) -> None:
        report = evaluate_inventory([42], POLICY)  # type: ignore[list-item]
        self.assertIs(report.decisions[0].decision, Decision.DENY)


class TestSyntaxErrors(unittest.TestCase):
    """C3 / C4: malformed expressions raise the dedicated error."""

    def test_empty_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("   ")

    def test_trailing_operator_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT AND")

    def test_leading_operator_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("OR MIT")

    def test_unclosed_parenthesis_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0")

    def test_unbalanced_closing_parenthesis_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT)")

    def test_empty_parentheses_raise(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("()")

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_unknown_operator_inside_parentheses_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("(MIT NOR Apache-2.0)")

    def test_unknown_symbol_operator_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT & Apache-2.0")

    def test_dedicated_error_is_a_license_expression_error(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))

    def test_non_string_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
