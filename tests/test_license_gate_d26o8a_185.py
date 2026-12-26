import unittest

from repo_ready.license_gate_d26o8a_185 import (
    AndExpression,
    ComponentDecision,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-or-later"],
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 AND MIT"),
            AndExpression((LicenseTerm("GPL-2.0-or-later", "Bison-exception-2.2"), LicenseTerm("MIT"))),
        )

    def test_license_ref_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme OR GPL-2.0+"),
            OrExpression((LicenseTerm("LicenseRef-acme"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str) -> LicenseExpressionError:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        return context.exception

    def test_malformed_expressions(self) -> None:
        for expression in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
        ]:
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_unknown_operator(self) -> None:
        error = self.assert_rejected("MIT XOR Apache-2.0")
        self.assertIn("unknown operator 'XOR'", str(error))
        self.assertEqual(error.position, 4)

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0")

    def test_unexpected_character(self) -> None:
        error = self.assert_rejected("MIT & Apache-2.0")
        self.assertEqual(error.position, 4)

    def test_error_is_value_error(self) -> None:
        self.assertIsInstance(self.assert_rejected("MIT |"), ValueError)


class TestEvaluateExpression(unittest.TestCase):
    def evaluate(self, expression: str) -> str:
        return evaluate_expression(parse_expression(expression), POLICY.decide)

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self.evaluate("MIT OR AGPL-3.0-only"), "allow")
        self.assertEqual(self.evaluate("MIT AND AGPL-3.0-only"), "deny")
        self.assertEqual(self.evaluate("MIT AND GPL-2.0-only"), "review")

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.evaluate("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(self.evaluate("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(self.evaluate("((SSPL-1.0 OR GPL-2.0-only) AND (MIT OR Apache-2.0))"), "review")

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(self.evaluate("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self.evaluate("GPL-2.0-only WITH LLVM-exception"), "review")
        self.assertEqual(self.evaluate("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.evaluate("mit"), "allow")
        self.assertEqual(self.evaluate("gpl-2.0-only WITH classpath-exception-2.0"), "allow")

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(self.evaluate("Unlicensed-Thing"), "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "click": "BSD-3-Clause OR MIT"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.component for d in report.decisions], ["click", "requests"])
        self.assertTrue(all(d.decision == "allow" for d in report.decisions))

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            {
                "ok": "MIT",
                "copyleft": "LGPL-2.1-or-later",
                "banned": "AGPL-3.0-only AND MIT",
                "broken": "MIT XOR Apache-2.0",
            },
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        decisions = {d.component: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertEqual(
            decisions["banned"],
            ComponentDecision("banned", "AGPL-3.0-only AND MIT", "deny", "AGPL-3.0-only=deny, MIT=allow"),
        )
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("invalid expression", decisions["broken"].reason)

    def test_copyleft_review_blocks_pass(self) -> None:
        report = evaluate_inventory({"lib": "GPL-2.0-only", "other": "MIT"}, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"], denylist=["mit"])
        self.assertEqual(evaluate_inventory({"x": "MIT"}, policy).status, "fail")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory({}, POLICY).passed)


if __name__ == "__main__":
    unittest.main()
