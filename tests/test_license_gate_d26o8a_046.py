import unittest

from repo_ready.license_gate_d26o8a_046 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            node,
            OrExpression(LicenseTerm("MIT"), AndExpression(LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-3.0-only))")
        self.assertEqual(
            node,
            AndExpression(
                OrExpression(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                OrExpression(LicenseTerm("BSD-3-Clause"), LicenseTerm("GPL-3.0-only")),
            ),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrExpression(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )
        self.assertEqual(node.licenses(), ("GPL-2.0-only", "MIT"))

    def test_license_refs_and_or_later(self) -> None:
        node = parse_expression("LicenseRef-Custom AND GPL-2.0+")
        self.assertEqual(node, AndExpression(LicenseTerm("LicenseRef-Custom"), LicenseTerm("GPL-2.0+")))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "GPL-2.0-only WITH A WITH B",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for expression in cases:
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT or Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def decide(self, expression: str) -> str:
        return parse_expression(expression).evaluate(POLICY)[0]

    def test_single_terms(self) -> None:
        self.assertEqual(self.decide("MIT"), ALLOW)
        self.assertEqual(self.decide("mit"), ALLOW)
        self.assertEqual(self.decide("GPL-3.0-only"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("WTFPL"), DENY)

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decide("AGPL-3.0-only OR GPL-3.0-only"), REVIEW)

    def test_and_picks_most_restrictive(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-3.0-only"), REVIEW)
        self.assertEqual(self.decide("MIT AND SSPL-1.0"), DENY)

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("(MIT OR (SSPL-1.0 AND Apache-2.0)) AND (GPL-3.0-only OR BSD-3-Clause)"), ALLOW)

    def test_with_exception_can_lift_copyleft(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0"), REVIEW)

    def test_with_exception_does_not_lift_denylisted_full_term(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"MIT"}),
            denylist=frozenset({"GPL-3.0-only WITH GCC-exception-3.1"}),
            copyleft_review=frozenset({"GPL-3.0-only"}),
        )
        decision, reason = parse_expression("GPL-3.0-only WITH GCC-exception-3.1").evaluate(policy)
        self.assertEqual(decision, DENY)
        self.assertIn("denylisted", reason)


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0", "2.32.0"),
                Component("click", "BSD-3-Clause"),
                Component("dual", "MIT OR GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("readline", "GPL-3.0-only"),
                Component("mongo", "SSPL-1.0"),
                Component("broken", "MIT AND (Apache-2.0"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.component.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["readline"].decision, REVIEW)
        self.assertIn("needs review", decisions["readline"].reason)
        self.assertEqual(decisions["mongo"].decision, DENY)
        self.assertIn("denylisted", decisions["mongo"].reason)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression", decisions["broken"].reason)
        self.assertEqual([d.component.name for d in report.by_decision(DENY)], ["mongo", "broken"])

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("ok", "MIT"), Component("lib", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
