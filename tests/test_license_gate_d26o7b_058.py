import unittest

from repo_ready.license_gate_d26o7b_058 import (
    ALLOW,
    DENY,
    REVIEW,
    LicenseCompound,
    LicenseExpressionError,
    LicenseLeaf,
    LicensePolicy,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only"}),
    denied=frozenset({"AGPL-3.0-only", "Proprietary"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "GPL-3.0-only"}),
)


def decide(expr, policy=POLICY):
    return evaluate_expression(expr, policy).decision


class ParserStructureTests(unittest.TestCase):
    def test_single_license_is_leaf(self):
        self.assertEqual(parse_expression("MIT"), LicenseLeaf("MIT"))

    def test_and_binds_tighter_than_or(self):
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, LicenseCompound)
        self.assertEqual(tree.operator, "OR")
        self.assertEqual(tree.operands[0], LicenseLeaf("MIT"))
        inner = tree.operands[1]
        self.assertEqual(inner.operator, "AND")
        self.assertEqual(
            inner.operands, (LicenseLeaf("Apache-2.0"), LicenseLeaf("BSD-3-Clause"))
        )

    def test_parentheses_override_precedence(self):
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(tree.operator, "AND")
        self.assertEqual(tree.operands[0].operator, "OR")

    def test_nested_parentheses(self):
        tree = parse_expression("MIT AND ((Apache-2.0 OR BSD-3-Clause) AND ISC)")
        self.assertEqual(tree.operator, "AND")
        self.assertEqual(tree.operands[1].operator, "AND")
        self.assertEqual(tree.operands[1].operands[0].operator, "OR")

    def test_with_attaches_exception_to_leaf(self):
        leaf = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            leaf, LicenseLeaf("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_with_binds_tighter_than_and_and_or(self):
        tree = parse_expression("MIT OR GPL-2.0-only WITH X AND ISC")
        self.assertEqual(tree.operator, "OR")
        and_node = tree.operands[1]
        self.assertEqual(and_node.operator, "AND")
        self.assertEqual(and_node.operands[0], LicenseLeaf("GPL-2.0-only", "X"))

    def test_operators_case_insensitive(self):
        self.assertEqual(parse_expression("mit or isc").operator, "OR")

    def test_plus_suffix_accepted(self):
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseLeaf("GPL-2.0+"))


class NestedPrecedenceEvaluationTests(unittest.TestCase):
    def test_or_takes_best_option_even_when_other_is_denied(self):
        # AGPL is denied; OR lets the consumer take MIT.
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)

    def test_and_takes_worst_option(self):
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_agpl_or_unknown_is_not_passed(self):
        # Regression: one half forbidden, other unknown -> must not pass.
        self.assertEqual(decide("AGPL-3.0-only OR WTFPL"), DENY)

    def test_and_binds_tighter_than_or_in_evaluation(self):
        # Parsed as MIT OR (AGPL AND ISC): MIT wins.
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND ISC"), ALLOW)

    def test_parentheses_change_evaluation(self):
        # (MIT OR AGPL) AND WTFPL: WTFPL unknown -> deny.
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND WTFPL"), DENY)
        # Without the AND, the OR branch with MIT passes.
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) OR WTFPL"), ALLOW)

    def test_nested_and_or_mix(self):
        expr = "(MIT AND (Apache-2.0 OR AGPL-3.0-only)) OR (LGPL-2.1-only AND MIT)"
        # Left branch: MIT AND (Apache OR AGPL) = allow; OR takes best.
        self.assertEqual(decide(expr), ALLOW)
        # Left branch denied on its AND side, right branch needs review.
        expr2 = "(MIT AND (Apache-2.0 OR AGPL-3.0-only) AND AGPL-3.0-only) OR (LGPL-2.1-only AND MIT)"
        self.assertEqual(decide(expr2), REVIEW)

    def test_review_is_worse_than_allow_and_better_than_deny(self):
        self.assertEqual(decide("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(decide("LGPL-2.1-only OR AGPL-3.0-only"), REVIEW)
        self.assertEqual(decide("LGPL-2.1-only AND AGPL-3.0-only"), DENY)


class WithExceptionTests(unittest.TestCase):
    def test_whole_expression_allowed_although_license_denied(self):
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        result = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", policy
        )
        self.assertEqual(result.decision, ALLOW)
        self.assertIn("allowlist", result.reasons[0])

    def test_license_alone_decides_when_whole_not_listed(self):
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(
            decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW
        )

    def test_whole_listed_as_denied_overrides_allowed_license(self):
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only"}),
            denied=frozenset({"GPL-2.0-only WITH Bad-exception"}),
        )
        self.assertEqual(decide("GPL-2.0-only WITH Bad-exception", policy), DENY)
        self.assertEqual(decide("GPL-2.0-only", policy), ALLOW)

    def test_exception_match_is_case_insensitive(self):
        policy = LicensePolicy(
            allowed=frozenset({"gpl-2.0-only with classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(
            decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW
        )

    def test_with_without_exception_id_is_syntax_error(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH")


class PolicyDecisionTests(unittest.TestCase):
    def test_allowlisted_passes(self):
        self.assertEqual(decide("MIT"), ALLOW)

    def test_denylisted_fails(self):
        self.assertEqual(decide("AGPL-3.0-only"), DENY)

    def test_copyleft_review_needs_review(self):
        self.assertEqual(decide("LGPL-2.1-only"), REVIEW)

    def test_unlisted_license_is_denied(self):
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("not on any policy list", result.reasons[0])

    def test_denylist_wins_over_other_lists(self):
        policy = LicensePolicy(
            allowed=frozenset({"MIT"}),
            denied=frozenset({"MIT"}),
            copyleft_review=frozenset({"MIT"}),
        )
        self.assertEqual(decide("MIT", policy), DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("agpl-3.0-only"), DENY)

    def test_policy_built_with_lowercase_entries(self):
        policy = LicensePolicy(allowed=frozenset({"mit"}))
        self.assertEqual(decide("MIT", policy), ALLOW)


class InventoryGateTests(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self):
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "Apache-2.0 OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())

    def test_inventory_fails_with_per_component_decisions(self):
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "c", "version": "3", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = [(c.name, c.decision) for c in report.components]
        self.assertEqual([("a", ALLOW), ("b", DENY), ("c", REVIEW)], decisions)
        self.assertEqual(report.count(DENY), 1)
        self.assertEqual([c.name for c in report.failures], ["b", "c"])

    def test_missing_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [
                {"name": "no-license", "version": "1"},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        first, second = report.components
        self.assertEqual(first.decision, DENY)
        self.assertIn("missing", first.reasons[0])
        self.assertEqual(second.decision, ALLOW)
        self.assertFalse(report.passed)

    def test_malformed_license_denied_with_reason(self):
        component = evaluate_component(
            {"name": "x", "version": "1", "license": "MIT AND (ISC"}, POLICY
        )
        self.assertEqual(component.decision, DENY)
        self.assertIn("malformed license", component.reasons[0])

    def test_non_string_license_denied(self):
        component = evaluate_component(
            {"name": "x", "version": "1", "license": 42}, POLICY
        )
        self.assertEqual(component.decision, DENY)

    def test_non_mapping_component_denied(self):
        component = evaluate_component("MIT", POLICY)
        self.assertEqual(component.decision, DENY)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)


class SyntaxErrorTests(unittest.TestCase):
    def assertRaisesSyntax(self, expr, fragment=None):
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(expr)
        if fragment is not None:
            self.assertIn(fragment, str(ctx.exception))

    def test_empty_expression(self):
        self.assertRaisesSyntax("")
        self.assertRaisesSyntax("   ")

    def test_unbalanced_open_paren(self):
        self.assertRaisesSyntax("(MIT OR ISC", "')'")

    def test_unbalanced_close_paren(self):
        self.assertRaisesSyntax("MIT OR ISC)", "unbalanced")

    def test_empty_parentheses(self):
        self.assertRaisesSyntax("()")

    def test_dangling_and(self):
        self.assertRaisesSyntax("MIT AND")

    def test_dangling_or(self):
        self.assertRaisesSyntax("OR MIT")

    def test_unknown_operator_is_dedicated_error(self):
        self.assertRaisesSyntax("MIT XOR ISC", "unknown operator 'XOR'")

    def test_two_licenses_without_operator(self):
        self.assertRaisesSyntax("MIT ISC", "unknown operator 'ISC'")

    def test_with_on_group_rejected(self):
        self.assertRaisesSyntax("(MIT) WITH Classpath-exception-2.0")

    def test_invalid_character(self):
        self.assertRaisesSyntax("MIT & ISC", "unexpected character")

    def test_non_string_input(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_fails_closed(self):
        self.assertRaisesSyntax("(" * 200 + "MIT" + ")" * 200, "nested deeper")

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


if __name__ == "__main__":
    unittest.main()
