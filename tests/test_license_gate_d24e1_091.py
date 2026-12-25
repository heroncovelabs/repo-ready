import unittest

from repo_ready.license_gate_d24e1_091 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    WithException,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_license_and_or_later(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0", or_later=True))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only")
        expected = Or((License("MIT"), And((License("Apache-2.0"), License("GPL-2.0-only")))))
        self.assertEqual(node, expected)

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        expected = And(
            (
                Or((License("MIT"), License("Apache-2.0"))),
                Or((License("BSD-3-Clause"), License("ISC"))),
            )
        )
        self.assertEqual(node, expected)
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_binds_tighter_than_and(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        expected = And(
            (WithException(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT"))
        )
        self.assertEqual(node, expected)

    def test_license_ref_identifiers(self) -> None:
        node = parse_expression("DocumentRef-spdx:LicenseRef-custom OR LicenseRef-internal")
        self.assertEqual(
            node,
            Or((License("DocumentRef-spdx:LicenseRef-custom"), License("LicenseRef-internal"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str) -> LicenseExpressionError:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        return context.exception

    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH Foo+",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
        ):
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, BSD"):
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_error_reports_position(self) -> None:
        error = self.assert_rejected("MIT XOR Apache-2.0")
        self.assertEqual(error.position, 4)
        self.assertIn("XOR", str(error))
        self.assertIsInstance(error, ValueError)


class TestEvaluateExpression(unittest.TestCase):
    def test_or_needs_one_operand(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only", {"mit"}))
        self.assertFalse(evaluate_expression("MIT OR GPL-3.0-only", {"ISC"}))

    def test_and_needs_all_operands(self) -> None:
        self.assertFalse(evaluate_expression("MIT AND GPL-3.0-only", {"MIT"}))
        self.assertTrue(evaluate_expression("MIT AND GPL-3.0-only", {"MIT", "GPL-3.0-only"}))

    def test_nested_precedence(self) -> None:
        expression = "MIT AND Apache-2.0 OR GPL-3.0-only"
        self.assertTrue(evaluate_expression(expression, {"GPL-3.0-only"}))
        self.assertFalse(evaluate_expression(expression, {"MIT"}))
        grouped = "MIT AND (Apache-2.0 OR GPL-3.0-only)"
        self.assertFalse(evaluate_expression(grouped, {"GPL-3.0-only"}))
        self.assertTrue(evaluate_expression(grouped, {"MIT", "GPL-3.0-only"}))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, {expression}))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression(expression, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def decide(self, expression: str) -> tuple[str, str]:
        report = evaluate_inventory([Component("pkg", "1.0", expression)], POLICY)
        decision = report.decisions[0]
        return decision.decision, decision.reason

    def test_allowlisted_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause"},
                Component("dual", "1.0", "MIT OR GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW] * 3)
        self.assertEqual(report.decisions[1].component, Component("click", "8.1.7", "BSD-3-Clause"))
        self.assertEqual(report.decisions[2].reason, "MIT (allowlisted)")

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_inventory(
            [Component("ok", "1", "MIT"), Component("bad", "2", "AGPL-3.0-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual([item.component.name for item in report.denied], ["bad"])
        self.assertEqual(report.denied[0].reason, "AGPL-3.0-only (denylisted)")

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(self.decide("WTFPL"), (DENY, "WTFPL (not allowlisted)"))

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([Component("lib", "1", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.needs_review), 1)
        self.assertEqual(report.needs_review[0].reason, "LGPL-2.1-only (copyleft review)")

    def test_and_takes_worst_or_takes_best(self) -> None:
        self.assertEqual(self.decide("MIT AND MPL-2.0")[0], REVIEW)
        self.assertEqual(self.decide("MIT AND SSPL-1.0")[0], DENY)
        self.assertEqual(self.decide("SSPL-1.0 OR MPL-2.0")[0], REVIEW)
        self.assertEqual(self.decide("(SSPL-1.0 OR MPL-2.0) AND (MIT OR SSPL-1.0)")[0], REVIEW)
        self.assertEqual(self.decide("SSPL-1.0 OR MPL-2.0 AND MIT")[0], REVIEW)

    def test_and_reason_lists_every_deciding_term(self) -> None:
        decision, reason = self.decide("MPL-2.0 AND MIT AND LGPL-2.1-only")
        self.assertEqual(decision, REVIEW)
        self.assertEqual(reason, "MPL-2.0 (copyleft review); LGPL-2.1-only (copyleft review)")

    def test_with_exception_uses_most_specific_entry(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0")[0], ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0")[0], REVIEW)

    def test_or_later_falls_back_to_base_license(self) -> None:
        self.assertEqual(self.decide("Apache-2.0+")[0], ALLOW)
        self.assertEqual(self.decide("AGPL-3.0-only+")[0], DENY)

    def test_malformed_or_missing_expression_is_denied(self) -> None:
        decision, reason = self.decide("MIT XOR Apache-2.0")
        self.assertEqual(decision, DENY)
        self.assertTrue(reason.startswith("malformed license expression"))
        self.assertEqual(self.decide(""), (DENY, "no license declared"))

    def test_policy_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.decide("mit")[0], ALLOW)
        self.assertEqual(self.decide("agpl-3.0-ONLY")[0], DENY)


if __name__ == "__main__":
    unittest.main()
