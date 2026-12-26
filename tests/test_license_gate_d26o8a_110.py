import unittest

from repo_ready.license_gate_d26o8a_110 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


def accepts(*license_ids: str):
    return lambda term: term.license_id in license_ids


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        expression = parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only")
        self.assertEqual(
            expression,
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-2.0-only"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        expression = parse_expression("(MIT OR Apache-2.0) AND GPL-2.0-only")
        self.assertIsInstance(expression, AndExpression)
        self.assertEqual(str(expression), "(MIT OR Apache-2.0) AND GPL-2.0-only")

    def test_nested_parentheses(self) -> None:
        expression = parse_expression("((MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0)")
        self.assertEqual(str(expression), "(MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0")

    def test_with_exception(self) -> None:
        expression = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expression,
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_or_later_and_license_ref(self) -> None:
        expression = parse_expression("GPL-2.0+ AND LicenseRef-internal")
        self.assertEqual(
            expression, AndExpression((LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-internal")))
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")
        self.assert_rejected("MIT & Apache-2.0")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")
        self.assert_rejected("GPL-2.0-only WITH")
        self.assert_rejected("GPL-2.0-only WITH (Classpath-exception-2.0)")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_nested_and_or(self) -> None:
        expression = parse_expression("MIT AND (GPL-2.0-only OR Apache-2.0)")
        self.assertTrue(evaluate(expression, accepts("MIT", "Apache-2.0")))
        self.assertFalse(evaluate(expression, accepts("Apache-2.0")))
        self.assertFalse(evaluate(expression, accepts("MIT")))

    def test_precedence_changes_result(self) -> None:
        unparenthesised = parse_expression("MIT OR GPL-2.0-only AND Apache-2.0")
        parenthesised = parse_expression("(MIT OR GPL-2.0-only) AND Apache-2.0")
        self.assertTrue(evaluate(unparenthesised, accepts("MIT")))
        self.assertFalse(evaluate(parenthesised, accepts("MIT")))


class TestPolicyGate(unittest.TestCase):
    def decide(self, expression: str):
        report = evaluate_inventory([Component("pkg", expression)], POLICY)
        return report.decisions[0]

    def test_allowlisted_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "apache-2.0 OR GPL-2.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        (denied,) = report.by_decision(DENY)
        self.assertEqual(denied.name, "b")
        self.assertIn("denylisted", denied.reason)

    def test_copyleft_requires_review(self) -> None:
        decision = self.decide("MIT AND MPL-2.0")
        self.assertEqual(decision.decision, REVIEW)
        self.assertIn("MPL-2.0", decision.reason)
        report = evaluate_inventory([Component("pkg", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)

    def test_and_takes_most_restrictive(self) -> None:
        self.assertEqual(self.decide("MIT AND (SSPL-1.0 OR LGPL-2.1-only)").decision, REVIEW)
        self.assertEqual(self.decide("(MIT OR LGPL-2.1-only) AND SSPL-1.0").decision, DENY)

    def test_with_exception_matches_full_form_first(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0").decision, ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0").decision, REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0").decision, DENY)

    def test_unknown_license_fails_closed(self) -> None:
        decision = self.decide("LicenseRef-mystery")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("not on any policy list", decision.reason)

    def test_malformed_expression_fails_closed(self) -> None:
        decision = self.decide("MIT XOR Apache-2.0")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed license expression", decision.reason)


if __name__ == "__main__":
    unittest.main()
