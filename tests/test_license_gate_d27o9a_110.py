import unittest

from repo_ready.license_gate_d27o9a_110 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionSyntaxError,
    LicensePolicy,
    Or,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_license_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "WTFPL", "BSD-3-Clause"}),
    denied=frozenset({"AGPL-3.0-only", "Proprietary"}),
    review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_license_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_change_grouping(self):
        node = parse_license_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertIsInstance(node, And)
        self.assertEqual(len(node.children), 2)
        self.assertIsInstance(node.children[0], Or)
        self.assertIsInstance(node.children[1], Or)

    def test_with_exception_attaches_to_license(self):
        node = parse_license_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and(self):
        node = parse_license_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node,
            And((License("MIT"), License("GPL-2.0-only", "Classpath-exception-2.0"))),
        )

    def test_or_later_plus_suffix_is_part_of_identifier(self):
        self.assertEqual(parse_license_expression("GPL-2.0+"), License("GPL-2.0+"))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_raises(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_license_expression("   ")

    def test_unbalanced_open_paren_raises(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_license_expression("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren_raises(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_license_expression("MIT OR Apache-2.0)")

    def test_dangling_operator_raises(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_license_expression("MIT AND")

    def test_missing_exception_after_with_raises(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_license_expression("GPL-2.0-only WITH")

    def test_with_on_parenthesised_group_raises(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_license_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_unknown_operator_raises_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError):
            parse_license_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_rejected(self):
        with self.assertRaises(UnknownOperatorError):
            parse_license_expression("MIT and Apache-2.0")

    def test_unknown_operator_inside_parentheses_raises_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError):
            parse_license_expression("(MIT XOR ISC)")

    def test_unknown_operator_is_a_syntax_error(self):
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionSyntaxError))

    def test_non_string_expression_raises(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_license_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_takes_best_part(self):
        # AGPL is denied, WTFPL is allowed: OR must pass.
        result = evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY)
        self.assertEqual(result.decision, ALLOW)

    def test_and_takes_worst_part(self):
        result = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(result.decision, DENY)

    def test_unknown_half_of_or_does_not_rescue_denied_half(self):
        # Unlisted licence is denied; OR with a denied half is still denied.
        result = evaluate_expression("AGPL-3.0-only OR Unlisted-1.0", POLICY)
        self.assertEqual(result.decision, DENY)

    def test_nested_precedence_decision(self):
        # MIT AND (AGPL OR WTFPL) -> ALLOW AND ALLOW
        self.assertEqual(
            evaluate_expression("MIT AND (AGPL-3.0-only OR WTFPL)", POLICY).decision,
            ALLOW,
        )
        # (MIT OR AGPL) AND GPL-2.0-only -> ALLOW AND REVIEW -> REVIEW
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND GPL-2.0-only", POLICY).decision,
            REVIEW,
        )

    def test_review_is_between_allow_and_deny(self):
        self.assertEqual(evaluate_expression("GPL-2.0-only OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only AND AGPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, REVIEW)

    def test_with_exception_whole_listed_overrides_base(self):
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy).decision, DENY)

    def test_with_exception_unlisted_whole_falls_back_to_base(self):
        policy = LicensePolicy(review=frozenset({"GPL-2.0-only"}))
        result = evaluate_expression("GPL-2.0-only WITH Some-exception", policy)
        self.assertEqual(result.decision, REVIEW)

    def test_denylist_wins_over_other_lists(self):
        policy = LicensePolicy(
            allowed=frozenset({"X-1.0"}),
            denied=frozenset({"X-1.0"}),
            review=frozenset({"X-1.0"}),
        )
        self.assertEqual(evaluate_expression("X-1.0", policy).decision, DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit OR agpl-3.0-ONLY", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("apache-2.0", POLICY).decision, ALLOW)

    def test_leaf_decisions_are_reported(self):
        result = evaluate_expression("MIT OR Unlisted-1.0", POLICY)
        self.assertEqual(
            [(leaf.license, leaf.decision) for leaf in result.leaves],
            [("MIT", ALLOW), ("UNLISTED-1.0", DENY)],
        )


class TestInventoryPolicy(unittest.TestCase):
    def test_all_allowed_passes(self):
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.count(ALLOW), 2)

    def test_denied_component_fails_policy(self):
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.components[1].decision, DENY)

    def test_review_component_fails_policy(self):
        report = evaluate_inventory([{"name": "g", "version": "1", "license": "GPL-2.0-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.components[0].decision, REVIEW)
        self.assertEqual(report.components[0].version, "1")

    def test_missing_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "ok", "license": "MIT"}], POLICY
        )
        self.assertEqual(report.components[0].decision, DENY)
        self.assertIn("missing", report.components[0].reason)
        self.assertEqual(report.components[1].decision, ALLOW)
        self.assertFalse(report.passed)

    def test_malformed_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT OR (Apache-2.0"}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.components[0].decision, DENY)
        self.assertIn("malformed", report.components[0].reason)
        self.assertEqual(report.components[1].decision, ALLOW)

    def test_unknown_operator_component_denied(self):
        report = evaluate_inventory([{"name": "x", "license": "MIT XOR ISC"}], POLICY)
        self.assertEqual(report.components[0].decision, DENY)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
