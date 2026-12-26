import unittest

from repo_ready.license_gate_d26o7b_110 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"}),
    denied=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_precedence_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.operands[0], License("MIT"))
        self.assertIsInstance(node.operands[1], And)

    def test_nested_parentheses_change_grouping(self):
        node = parse_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertIsInstance(node, And)
        self.assertIsInstance(node.operands[0], Or)
        self.assertIsInstance(node.operands[1], Or)

    def test_with_binds_to_single_license(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertIsInstance(node, Or)
        self.assertEqual(
            node.operands[0], License("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_or_later_plus_suffix_is_accepted(self):
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))


class TestWithExceptions(unittest.TestCase):
    def test_whole_pair_on_allowlist_overrides_denied_base(self):
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        result = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", policy
        )
        self.assertEqual(result.decision, ALLOW)

    def test_base_license_alone_decides_when_pair_not_listed(self):
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        result = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy)
        self.assertEqual(result.decision, DENY)

    def test_pair_match_is_case_insensitive(self):
        policy = LicensePolicy(
            allowed=frozenset({"gpl-2.0-only with classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        result = evaluate_expression(
            "GPL-2.0-ONLY WITH Classpath-Exception-2.0", policy
        )
        self.assertEqual(result.decision, ALLOW)


class TestEvaluation(unittest.TestCase):
    def test_denylist_wins_over_other_lists(self):
        policy = LicensePolicy(
            allowed=frozenset({"MIT"}),
            denied=frozenset({"MIT"}),
            review=frozenset({"MIT"}),
        )
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_review_wins_over_allow(self):
        policy = LicensePolicy(allowed=frozenset({"MPL-2.0"}), review=frozenset({"MPL-2.0"}))
        self.assertEqual(evaluate_expression("MPL-2.0", policy).decision, REVIEW)

    def test_unlisted_license_is_denied(self):
        result = evaluate_expression("Unknown-1.0", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("no policy list", result.reason)

    def test_matching_ignores_case(self):
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)

    def test_or_takes_best_operand(self):
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY).decision, REVIEW)

    def test_and_takes_worst_operand(self):
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)

    def test_or_with_denied_and_unknown_is_denied_not_passed(self):
        # Checking the whole expression against one list would wrongly pass this.
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, ALLOW
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY).decision, DENY
        )

    def test_nested_precedence_evaluates_correctly(self):
        # MIT OR (AGPL AND MIT): OR picks MIT -> allow.
        self.assertEqual(
            evaluate_expression("MIT OR (AGPL-3.0-only AND MIT)", POLICY).decision, ALLOW
        )
        # (MIT OR AGPL) AND MPL: AND picks MPL review.
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY).decision,
            REVIEW,
        )

    def test_reason_names_deciding_license(self):
        result = evaluate_expression("MIT OR AGPL-3.0-only", POLICY)
        self.assertIn("MIT", result.reason)


class TestSyntaxErrors(unittest.TestCase):
    def assertRaisesSyntax(self, expression):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(expression)

    def test_empty_expression(self):
        self.assertRaisesSyntax("")
        self.assertRaisesSyntax("   ")

    def test_unbalanced_parentheses(self):
        self.assertRaisesSyntax("(MIT OR ISC")
        self.assertRaisesSyntax("MIT OR ISC)")

    def test_dangling_operator(self):
        self.assertRaisesSyntax("MIT AND")
        self.assertRaisesSyntax("OR MIT")

    def test_with_without_exception(self):
        self.assertRaisesSyntax("GPL-2.0-only WITH")
        self.assertRaisesSyntax("GPL-2.0-only WITH AND MIT")

    def test_with_after_compound_expression(self):
        self.assertRaisesSyntax("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_missing_operator_between_licenses(self):
        self.assertRaisesSyntax("MIT Apache-2.0")

    def test_invalid_identifier_characters(self):
        self.assertRaisesSyntax("MIT,Apache-2.0")

    def test_empty_parentheses(self):
        self.assertRaisesSyntax("()")

    def test_non_string_expression(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_raises_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_unknown(self):
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT and Apache-2.0")

    def test_dedicated_error_is_a_license_expression_error(self):
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))

    def test_excessive_nesting_is_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * 200 + "MIT" + ")" * 200)

    def test_malformed_policy_entry_is_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(allowed=frozenset({"MIT AND ISC"}))


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self):
        report = evaluate_inventory(
            [Component("a", "MIT"), {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_denied_component_fails_gate(self):
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([c.name for c in report.denied], ["b"])

    def test_review_component_fails_gate(self):
        report = evaluate_inventory([Component("a", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.review[0].decision, REVIEW)

    def test_missing_license_denied_and_others_still_judged(self):
        report = evaluate_inventory(
            [Component("a", None), Component("b", "MIT"), Component("c", "  ")],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], [DENY, ALLOW, DENY])
        self.assertIn("missing", report.components[0].reason)

    def test_non_string_license_denied(self):
        report = evaluate_inventory([Component("a", ["MIT"]), Component("b", "MIT")], POLICY)
        self.assertEqual(report.components[0].decision, DENY)
        self.assertIn("not a string", report.components[0].reason)
        self.assertEqual(report.components[1].decision, ALLOW)

    def test_malformed_expression_denied_and_others_still_judged(self):
        report = evaluate_inventory(
            [Component("a", "MIT OR"), Component("b", "MIT")], POLICY
        )
        self.assertEqual(report.components[0].decision, DENY)
        self.assertIn("malformed license expression", report.components[0].reason)
        self.assertEqual(report.components[1].decision, ALLOW)

    def test_unknown_operator_in_component_is_denied(self):
        report = evaluate_inventory([Component("a", "MIT XOR ISC")], POLICY)
        self.assertEqual(report.components[0].decision, DENY)
        self.assertIn("unknown operator", report.components[0].reason)

    def test_with_pair_decision_in_inventory(self):
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        report = evaluate_inventory(
            [Component("a", "GPL-2.0-only WITH Classpath-exception-2.0")], policy
        )
        self.assertTrue(report.passed)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_bad_component_type_raises(self):
        with self.assertRaises(TypeError):
            evaluate_inventory(["MIT"], POLICY)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
