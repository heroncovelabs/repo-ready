import unittest

from repo_ready.license_gate_d25o6b_173 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicenseId,
    LicensePolicy,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"SSPL-1.0", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY).decision


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseId("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                LicenseId("MIT"),
                AndExpression(LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause")),
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        expression = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (GPL-2.0-only)))")
        self.assertEqual(
            expression,
            AndExpression(
                OrExpression(LicenseId("MIT"), LicenseId("Apache-2.0")),
                OrExpression(LicenseId("BSD-3-Clause"), LicenseId("GPL-2.0-only")),
            ),
        )
        self.assertEqual(str(expression), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-2.0-only)")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(LicenseId("GPL-2.0-only", "Classpath-exception-2.0"), LicenseId("MIT")),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-acme AND GPL-2.0+"),
            AndExpression(LicenseId("DocumentRef-spdx:LicenseRef-acme"), LicenseId("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        self.assertIn(fragment, str(context.exception))

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assert_rejected("(MIT XOR Apache-2.0)", "unknown operator 'XOR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced ')'")
        self.assert_rejected("()", "expected a license identifier")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND", "expected a license identifier, found end of expression")
        self.assert_rejected("OR MIT", "expected a license identifier, found 'OR'")
        self.assert_rejected("GPL-2.0-only WITH", "expected an exception identifier")
        self.assert_rejected("GPL-2.0-only WITH AND MIT", "expected an exception identifier")

    def test_with_after_group_rejected(self) -> None:
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", "WITH must follow")

    def test_empty_and_stray_characters(self) -> None:
        self.assert_rejected("   ", "empty license expression")
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(context.exception.position, 4)
        self.assertIsInstance(context.exception, ValueError)


class TestEvaluation(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertEqual(decide("mit"), "allow")
        self.assertEqual(decide("GPL-3.0-only"), "review")
        self.assertEqual(decide("SSPL-1.0"), "deny")
        self.assertEqual(decide("WTFPL"), "deny")

    def test_and_is_strictest_or_is_most_lenient(self) -> None:
        self.assertEqual(decide("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(decide("MIT OR SSPL-1.0"), "allow")
        self.assertEqual(decide("GPL-3.0-only OR SSPL-1.0"), "review")

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(decide("(MIT OR (SSPL-1.0 AND Apache-2.0)) AND (GPL-3.0-only OR BSD-3-Clause)"), "allow")

    def test_with_exception_pair_overrides_bare_license(self) -> None:
        evaluation = evaluate_expression(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), POLICY
        )
        self.assertEqual(evaluation.decision, "allow")
        self.assertEqual(evaluation.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: allowlisted",))

    def test_with_unknown_exception_falls_back_to_bare_license(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")
        self.assertEqual(decide("SSPL-1.0 WITH Classpath-exception-2.0"), "deny")
        self.assertEqual(decide("Zlib WITH LLVM-exception"), "deny")

    def test_and_collects_reasons(self) -> None:
        evaluation = evaluate_expression(parse_expression("MIT AND SSPL-1.0"), POLICY)
        self.assertEqual(evaluation.reasons, ("MIT: allowlisted", "SSPL-1.0: denylisted"))


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause OR SSPL-1.0"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("readline", "8.2", "GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual([item.component.name for item in report.by_decision("review")], ["readline"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("readline", "8.2", "GPL-3.0-only"),
                Component("mongo-thing", "1.0", "SSPL-1.0 AND MIT"),
                Component("mystery", "0.1", "Proprietary-Thing"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            [(item.component.name, item.decision) for item in report.decisions],
            [("requests", "allow"), ("readline", "review"), ("mongo-thing", "deny"), ("mystery", "deny")],
        )
        self.assertEqual(report.decisions[3].reasons, ("Proprietary-Thing: not in allowlist",))

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory([Component("broken", "1.0", "MIT XOR Apache-2.0")], POLICY)
        self.assertEqual(report.status, "fail")
        decision = report.decisions[0]
        self.assertEqual(decision.decision, "deny")
        self.assertIn("unknown operator 'XOR'", decision.reasons[0])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
