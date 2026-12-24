import unittest

from repo_ready.license_gate_d24a6_128 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_inventory,
    parse_expression,
    satisfies,
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree, Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause")))))
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree, And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause")))
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT AND (ISC OR 0BSD)) OR GPL-3.0-only)")
        self.assertEqual(
            tree,
            Or(
                (
                    And((License("MIT"), Or((License("ISC"), License("0BSD"))))),
                    License("GPL-3.0-only"),
                )
            ),
        )
        self.assertEqual(str(tree), "MIT AND (ISC OR 0BSD) OR GPL-3.0-only")

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")))
        )

    def test_license_ref_and_or_later(self) -> None:
        tree = parse_expression("LicenseRef-Custom AND GPL-2.0+")
        self.assertEqual(tree, And((License("LicenseRef-Custom"), License("GPL-2.0+"))))


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        self.assertIn(fragment, str(context.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "end of expression")

    def test_leading_operator(self) -> None:
        self.assert_rejected("OR MIT", "expected license")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_empty_parentheses(self) -> None:
        self.assert_rejected("()", "expected license")

    def test_with_requires_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "exception identifier")
        self.assert_rejected("GPL-2.0-only WITH (MIT)", "invalid exception")

    def test_invalid_identifier(self) -> None:
        self.assert_rejected("MIT OR Apache_2.0", "invalid license identifier")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(context.exception.position, 4)


class TestSatisfies(unittest.TestCase):
    def test_or_needs_one_operand(self) -> None:
        self.assertTrue(satisfies("MIT OR GPL-3.0-only", {"MIT"}))

    def test_and_needs_all_operands(self) -> None:
        self.assertFalse(satisfies("MIT AND GPL-3.0-only", {"MIT"}))

    def test_nested_precedence(self) -> None:
        # Parsed as MIT OR (GPL-3.0-only AND ISC).
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND ISC", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND ISC", {"MIT"}))

    def test_case_insensitive_identifiers(self) -> None:
        self.assertTrue(satisfies("mit", {"MIT"}))

    def test_with_exception_term(self) -> None:
        term = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(term, {term}))
        self.assertTrue(satisfies(term, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(term, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allowlist=frozenset(
                {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
            ),
            denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
            copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
        )

    def decide(self, expression: str) -> str:
        report = evaluate_inventory([Component("pkg", expression)], self.policy)
        return report.decisions[0].decision

    def test_allowlisted_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-3.0-only")], self.policy
        )
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)

    def test_denylisted_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "AGPL-3.0-only")], self.policy
        )
        self.assertEqual(report.decisions[1].decision, "deny")
        self.assertEqual(report.decisions[1].component.name, "b")
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)

    def test_copyleft_component_needs_review(self) -> None:
        report = evaluate_inventory([Component("a", "LGPL-2.1-only")], self.policy)
        self.assertEqual(report.decisions[0].decision, "review")
        self.assertIn("copyleft review", report.decisions[0].reason)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_and_takes_least_favourable(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(self.decide("MIT AND SSPL-1.0"), "deny")

    def test_or_takes_most_favourable(self) -> None:
        self.assertEqual(self.decide("SSPL-1.0 OR GPL-3.0-only"), "review")

    def test_nested_precedence_in_policy(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND GPL-3.0-only"), "allow")
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND GPL-3.0-only"), "review")

    def test_with_exception_can_be_allowlisted(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self.decide("GPL-2.0-only"), "review")
        self.assertEqual(self.decide("GPL-3.0-only WITH Classpath-exception-2.0"), "review")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        report = evaluate_inventory([Component("a", "MIT")], policy)
        self.assertEqual(report.decisions[0].decision, "deny")

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(self.decide("LicenseRef-Proprietary"), "deny")

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory([Component("bad", "MIT XOR Apache-2.0")], self.policy)
        decision = report.decisions[0]
        self.assertEqual(decision.decision, "deny")
        self.assertIn("malformed license expression", decision.reason)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], self.policy).passed)


if __name__ == "__main__":
    unittest.main()
