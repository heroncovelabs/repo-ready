import unittest

from repo_ready.license_gate_m23_c04 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicensePolicy,
    Or,
    SPDXExpressionError,
    evaluate_inventory,
    evaluate_spdx_expression,
    gate_passes,
    parse_spdx_expression,
)


class TestParse(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_spdx_expression("MIT"), License("MIT"))

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_spdx_expression("GPL-2.0+"), License("GPL-2.0", or_later=True))

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_spdx_expression("GPL-2.0 WITH Classpath-exception-2.0"),
            License("GPL-2.0", exception="Classpath-exception-2.0"),
        )

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_deeply_nested_groups(self) -> None:
        node = parse_spdx_expression("((MIT))")
        self.assertEqual(node, License("MIT"))

    def test_with_binds_before_and(self) -> None:
        node = parse_spdx_expression("GPL-2.0 WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            And(License("GPL-2.0", exception="Classpath-exception-2.0"), License("MIT")),
        )


class TestEvaluate(unittest.TestCase):
    def test_or_needs_one_true_leaf(self) -> None:
        self.assertTrue(evaluate_spdx_expression("MIT OR GPL-3.0", lambda l: l.identifier == "MIT"))

    def test_and_needs_all_leaves(self) -> None:
        self.assertFalse(evaluate_spdx_expression("MIT AND GPL-3.0", lambda l: l.identifier == "MIT"))

    def test_precedence_in_evaluation(self) -> None:
        # MIT OR (Apache AND GPL): true when MIT alone is allowed.
        self.assertTrue(evaluate_spdx_expression("MIT OR Apache-2.0 AND GPL-3.0", lambda l: l.identifier == "MIT"))
        # (MIT OR Apache) AND GPL: false when GPL is not allowed.
        self.assertFalse(evaluate_spdx_expression("(MIT OR Apache-2.0) AND GPL-3.0", lambda l: l.identifier == "MIT"))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejects(self, text: str) -> None:
        with self.assertRaises(SPDXExpressionError, msg=repr(text)):
            parse_spdx_expression(text)

    def test_non_string_rejected(self) -> None:
        self.assertRaises(SPDXExpressionError, parse_spdx_expression, None)
        self.assertRaises(SPDXExpressionError, parse_spdx_expression, 42)

    def test_empty_and_whitespace(self) -> None:
        self.assertRejects("")
        self.assertRejects("   ")

    def test_dangling_operators(self) -> None:
        self.assertRejects("MIT AND")
        self.assertRejects("MIT OR")
        self.assertRejects("AND MIT")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejects("(MIT")
        self.assertRejects("MIT)")
        self.assertRejects("()")

    def test_missing_operator_between_licenses(self) -> None:
        self.assertRejects("MIT Apache-2.0")

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaisesRegex(SPDXExpressionError, "unknown operator 'XOR'"):
            parse_spdx_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_rejected(self) -> None:
        self.assertRejects("MIT and Apache-2.0")
        self.assertRejects("MIT or Apache-2.0")

    def test_unexpected_character_rejected(self) -> None:
        self.assertRejects("MIT & Apache-2.0")
        self.assertRejects("MIT | Apache-2.0")
        self.assertRejects("+MIT")

    def test_with_errors(self) -> None:
        self.assertRejects("MIT WITH")
        self.assertRejects("MIT WITH AND")
        self.assertRejects("(MIT) WITH Classpath-exception-2.0")
        self.assertRejects("MIT WITH Classpath-exception-2.0+")
        self.assertRejects("MIT WITH a WITH b")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SPDXExpressionError, ValueError))


class TestPolicyGate(unittest.TestCase):
    def test_allowlist_pass_and_fail(self) -> None:
        policy = LicensePolicy(allowlist=["MIT", "Apache-2.0"])
        decisions = evaluate_inventory([("a", "MIT"), ("b", "BSD-3-Clause")], policy)
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY])
        self.assertFalse(gate_passes(decisions))

    def test_allowlist_or_alternative_passes(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"])
        decisions = evaluate_inventory([("a", "GPL-3.0 OR MIT")], policy)
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_allowlist_and_requires_all_members(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"])
        decisions = evaluate_inventory([("a", "MIT AND BSD-3-Clause")], policy)
        self.assertEqual(decisions[0].decision, DENY)

    def test_denylist_pass_and_fail(self) -> None:
        policy = LicensePolicy(denylist=["AGPL-3.0"], copyleft_review=False)
        decisions = evaluate_inventory([("ok", "MIT"), ("bad", "AGPL-3.0")], policy)
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY])
        self.assertIn("denylisted license: AGPL-3.0", decisions[1].reasons)

    def test_denylist_or_alternative_still_passes(self) -> None:
        policy = LicensePolicy(denylist=["AGPL-3.0"], copyleft_review=False)
        decisions = evaluate_inventory([("a", "AGPL-3.0 OR MIT")], policy)
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_denylist_is_case_insensitive(self) -> None:
        policy = LicensePolicy(denylist=["agpl-3.0"], copyleft_review=False)
        decisions = evaluate_inventory([("a", "AGPL-3.0")], policy)
        self.assertEqual(decisions[0].decision, DENY)

    def test_denylist_with_exception_entry(self) -> None:
        policy = LicensePolicy(denylist=["GPL-2.0 WITH Classpath-exception-2.0"], copyleft_review=False)
        self.assertEqual(
            evaluate_inventory([("a", "GPL-2.0 WITH Classpath-exception-2.0")], policy)[0].decision,
            DENY,
        )
        self.assertEqual(evaluate_inventory([("a", "GPL-2.0")], policy)[0].decision, ALLOW)

    def test_copyleft_requires_review(self) -> None:
        decisions = evaluate_inventory([("gpl", "GPL-3.0-only")], LicensePolicy())
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertFalse(gate_passes(decisions))

    def test_copyleft_alternative_permissive_is_allowed(self) -> None:
        decisions = evaluate_inventory([("a", "GPL-3.0 OR MIT")], LicensePolicy())
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_copyleft_review_can_be_disabled(self) -> None:
        decisions = evaluate_inventory([("a", "LGPL-2.1")], LicensePolicy(copyleft_review=False))
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_allowlist_takes_precedence_over_copyleft_review(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"])
        decisions = evaluate_inventory([("a", "GPL-3.0")], policy)
        self.assertEqual(decisions[0].decision, DENY)

    def test_no_policy_allows_permissive(self) -> None:
        decisions = evaluate_inventory([("a", "MIT"), ("b", "Apache-2.0 WITH LLVM-exception")])
        self.assertEqual([d.decision for d in decisions], [ALLOW, ALLOW])
        self.assertTrue(gate_passes(decisions))

    def test_component_objects_supported(self) -> None:
        decisions = evaluate_inventory([Component("a", "MIT")], LicensePolicy(allowlist=["MIT"]))
        self.assertEqual(decisions[0].name, "a")
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(gate_passes(evaluate_inventory([])))

    def test_malformed_expression_fails_closed(self) -> None:
        decisions = evaluate_inventory([("a", "MIT XOR Apache-2.0"), ("b", "MIT")])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertTrue(decisions[0].reasons[0].startswith("invalid license expression"))
        self.assertEqual(decisions[1].decision, ALLOW)
        self.assertFalse(gate_passes(decisions))

    def test_missing_expression_denied(self) -> None:
        decisions = evaluate_inventory([("a", None)])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("missing license expression",))

    def test_decision_records_name_and_expression(self) -> None:
        decisions = evaluate_inventory([("pkg", "MIT")])
        self.assertEqual(decisions[0].name, "pkg")
        self.assertEqual(decisions[0].license_expression, "MIT")


if __name__ == "__main__":
    unittest.main()
