import unittest

from repo_ready.license_gate_m23_c04 import (
    FAIL,
    PASS,
    REVIEW,
    Compound,
    LicensePolicy,
    LicenseTerm,
    SPDXExpressionError,
    SPDXUnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    evaluate_policy,
    inventory_passes,
    parse_spdx,
)


class ParseTests(unittest.TestCase):
    def test_single_identifier(self):
        self.assertEqual(parse_spdx("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self):
        node = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Compound(
                "OR",
                (
                    LicenseTerm("MIT"),
                    Compound("AND", (LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                ),
            ),
        )

    def test_parentheses_override_precedence(self):
        node = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            Compound(
                "AND",
                (
                    Compound("OR", (LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    LicenseTerm("BSD-3-Clause"),
                ),
            ),
        )

    def test_with_exception_binds_to_identifier(self):
        node = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Compound(
                "OR",
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
            ),
        )

    def test_or_later_plus_suffix_is_kept(self):
        self.assertEqual(parse_spdx("GPL-2.0+").base, "GPL-2.0")

    def test_term_keys(self):
        self.assertEqual(LicenseTerm("MIT").key, "MIT")
        self.assertEqual(LicenseTerm("MIT", "X-exc").key, "MIT WITH X-exc")

    def test_whitespace_and_nested_parentheses(self):
        node = parse_spdx("  ( ( MIT ) )  ")
        self.assertEqual(node, LicenseTerm("MIT"))

    def test_same_operator_chain_is_flat(self):
        node = parse_spdx("A AND B AND C")
        self.assertEqual(len(node.children), 3)


class SyntaxErrorTests(unittest.TestCase):
    def assert_rejected(self, expression, exc=SPDXExpressionError):
        with self.assertRaises(exc):
            parse_spdx(expression)

    def test_empty_and_blank(self):
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_non_string(self):
        self.assert_rejected(None)
        self.assert_rejected(42)

    def test_dangling_operator(self):
        self.assert_rejected("MIT AND")
        self.assert_rejected("MIT OR")
        self.assert_rejected("AND MIT")

    def test_unbalanced_parentheses(self):
        self.assert_rejected("(MIT AND Apache-2.0")
        self.assert_rejected("MIT AND Apache-2.0)")
        self.assert_rejected("()")

    def test_missing_license_or_operator(self):
        self.assert_rejected("MIT Apache-2.0")
        self.assert_rejected("MIT WITH")
        self.assert_rejected("MIT WITH AND")
        self.assert_rejected("MIT WITH X WITH Y")

    def test_unexpected_character(self):
        self.assert_rejected("MIT; GPL")
        self.assert_rejected("-MIT")

    def test_unknown_operator_is_dedicated_error(self):
        self.assert_rejected("MIT XOR Apache-2.0", SPDXUnknownOperatorError)
        self.assert_rejected("MIT and Apache-2.0", SPDXUnknownOperatorError)

    def test_dedicated_error_is_a_value_error(self):
        self.assertTrue(issubclass(SPDXUnknownOperatorError, SPDXExpressionError))
        self.assertTrue(issubclass(SPDXExpressionError, ValueError))


class EvaluateExpressionTests(unittest.TestCase):
    def test_and_requires_all(self):
        self.assertTrue(evaluate_expression("MIT AND BSD-3-Clause", {"MIT", "BSD-3-Clause"}))
        self.assertFalse(evaluate_expression("MIT AND BSD-3-Clause", {"MIT"}))

    def test_or_requires_one(self):
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0", {"Apache-2.0"}))
        self.assertFalse(evaluate_expression("MIT OR Apache-2.0", set()))

    def test_nested_precedence(self):
        expr = "MIT OR Apache-2.0 AND BSD-3-Clause"
        self.assertTrue(evaluate_expression(expr, {"MIT"}))
        self.assertFalse(evaluate_expression(expr, {"Apache-2.0"}))
        self.assertTrue(evaluate_expression(expr, {"Apache-2.0", "BSD-3-Clause"}))

    def test_parentheses_change_result(self):
        expr = "(MIT OR Apache-2.0) AND BSD-3-Clause"
        self.assertFalse(evaluate_expression(expr, {"MIT"}))
        self.assertTrue(evaluate_expression(expr, {"MIT", "BSD-3-Clause"}))

    def test_with_exception_needs_full_key(self):
        expr = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expr, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertFalse(evaluate_expression(expr, {"GPL-2.0-only"}))

    def test_syntax_error_propagates(self):
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("MIT AND", {"MIT"})


class PolicyTests(unittest.TestCase):
    def test_allowlist_pass_and_fail(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT", "Apache-2.0"}), copyleft_review=False)
        self.assertEqual(evaluate_policy("a", "MIT", policy).decision, PASS)
        decision = evaluate_policy("b", "WTFPL", policy)
        self.assertEqual(decision.decision, FAIL)
        self.assertEqual(decision.reasons, ("not in allowlist: WTFPL",))

    def test_or_passes_when_one_alternative_is_allowed(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), copyleft_review=False)
        self.assertEqual(evaluate_policy("a", "WTFPL OR MIT", policy).decision, PASS)

    def test_and_fails_when_one_operand_is_not_allowed(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), copyleft_review=False)
        self.assertEqual(evaluate_policy("a", "MIT AND WTFPL", policy).decision, FAIL)

    def test_denylist_fails_and_is_fail_closed_with_exception(self):
        policy = LicensePolicy(denylist=frozenset({"GPL-3.0-only"}), copyleft_review=False)
        decision = evaluate_policy("a", "GPL-3.0-only WITH Some-exc", policy)
        self.assertEqual(decision.decision, FAIL)
        self.assertEqual(decision.reasons, ("denylisted: GPL-3.0-only WITH Some-exc",))
        self.assertEqual(evaluate_policy("b", "MIT", policy).decision, PASS)

    def test_denylist_or_alternative_still_passes(self):
        policy = LicensePolicy(denylist=frozenset({"GPL-3.0-only"}), copyleft_review=False)
        self.assertEqual(evaluate_policy("a", "GPL-3.0-only OR MIT", policy).decision, PASS)

    def test_copyleft_requires_review(self):
        policy = LicensePolicy()
        for expr in ("GPL-2.0-only", "LGPL-2.1-or-later", "AGPL-3.0", "MPL-2.0"):
            with self.subTest(expr=expr):
                self.assertEqual(evaluate_policy("a", expr, policy).decision, REVIEW)

    def test_copyleft_review_can_be_disabled(self):
        policy = LicensePolicy(copyleft_review=False)
        self.assertEqual(evaluate_policy("a", "GPL-3.0-only", policy).decision, PASS)

    def test_copyleft_or_permissive_passes(self):
        self.assertEqual(evaluate_policy("a", "GPL-3.0-only OR MIT", LicensePolicy()).decision, PASS)

    def test_and_with_copyleft_is_review(self):
        self.assertEqual(evaluate_policy("a", "MIT AND GPL-3.0-only", LicensePolicy()).decision, REVIEW)

    def test_fail_beats_review_in_and(self):
        policy = LicensePolicy(denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_policy("a", "GPL-3.0-only AND MIT", policy).decision, FAIL)

    def test_allowlist_with_copyleft_still_reviewed(self):
        policy = LicensePolicy(allowlist=frozenset({"GPL-3.0-only"}))
        self.assertEqual(evaluate_policy("a", "GPL-3.0-only", policy).decision, REVIEW)

    def test_allowlist_base_entry_does_not_cover_exception(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), copyleft_review=False)
        self.assertEqual(evaluate_policy("a", "MIT WITH Exc", policy).decision, FAIL)

    def test_policy_accepts_any_iterable(self):
        policy = LicensePolicy(allowlist=["MIT"], denylist=["GPL-3.0-only"])
        self.assertEqual(policy.allowlist, frozenset({"MIT"}))
        self.assertEqual(policy.denylist, frozenset({"GPL-3.0-only"}))


class InventoryTests(unittest.TestCase):
    def test_per_component_decisions_in_order(self):
        policy = LicensePolicy(
            allowlist=frozenset({"MIT", "Apache-2.0"}),
            denylist=frozenset({"WTFPL"}),
        )
        decisions = evaluate_inventory(
            {"core": "MIT", "lib": "Apache-2.0 OR GPL-2.0-only", "bad": "WTFPL", "gpl": "GPL-3.0-only"},
            policy,
        )
        self.assertEqual([d.name for d in decisions], ["core", "lib", "bad", "gpl"])
        self.assertEqual([d.decision for d in decisions], [PASS, PASS, FAIL, FAIL])
        self.assertFalse(inventory_passes(decisions))

    def test_review_blocks_gate(self):
        decisions = evaluate_inventory({"a": "MIT", "b": "GPL-2.0-only"}, LicensePolicy())
        self.assertEqual([d.decision for d in decisions], [PASS, REVIEW])
        self.assertFalse(inventory_passes(decisions))

    def test_clean_inventory_passes_gate(self):
        decisions = evaluate_inventory({"a": "MIT", "b": "BSD-3-Clause"}, LicensePolicy())
        self.assertTrue(inventory_passes(decisions))

    def test_empty_inventory_passes(self):
        self.assertEqual(evaluate_inventory({}, LicensePolicy()), ())
        self.assertTrue(inventory_passes(()))

    def test_malformed_component_fails_closed_with_name(self):
        with self.assertRaisesRegex(SPDXExpressionError, "component 'broken'"):
            evaluate_inventory({"ok": "MIT", "broken": "MIT AND"}, LicensePolicy())

    def test_unknown_operator_in_inventory_keeps_dedicated_type(self):
        with self.assertRaises(SPDXUnknownOperatorError):
            evaluate_inventory({"x": "MIT XOR BSD-3-Clause"}, LicensePolicy())


if __name__ == "__main__":
    unittest.main()
