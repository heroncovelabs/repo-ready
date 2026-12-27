import unittest

from repo_ready.license_gate_d27o9a_122 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseExpressionError,
    LicenseNode,
    LicensePolicy,
    OrNode,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseNode("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode((LicenseNode("MIT"), AndNode((LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))))),
        )
        self.assertEqual(str(node), "MIT OR Apache-2.0 AND BSD-3-Clause")

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (GPL-3.0-only)))")
        self.assertIsInstance(node, AndNode)
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-3.0-only)")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrNode((LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"), LicenseNode("MIT"))),
        )

    def test_lowercase_operators_and_license_refs(self) -> None:
        node = parse_expression("LicenseRef-Internal and (MIT or DocumentRef-x:LicenseRef-y)")
        self.assertEqual(str(node), "LicenseRef-Internal AND (MIT OR DocumentRef-x:LicenseRef-y)")


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(message, str(context.exception))

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT And Apache-2.0", "unknown operator 'And'")

    def test_invalid_character(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "found end of expression")
        self.assertRejected("OR MIT", "found 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "missing ')'")
        self.assertRejected("MIT)", "unbalanced ')'")
        self.assertRejected("()", "found ')'")

    def test_with_requires_single_license_and_exception(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0) WITH Classpath-exception-2.0", "WITH must follow")
        self.assertRejected("GPL-2.0-only WITH", "expected exception id")

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_simple_decisions(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("GPL-3.0-only", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_unknown_license_fails_closed(self) -> None:
        result = evaluate_expression("LicenseRef-Mystery", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("not covered", result.reason)

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)

    def test_and_picks_most_restrictive(self) -> None:
        result = evaluate_expression("MIT AND GPL-3.0-only", POLICY)
        self.assertEqual(result.decision, REVIEW)
        self.assertEqual(result.reason, "GPL-3.0-only requires copyleft review")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND SSPL-1.0", POLICY).decision, DENY)
        self.assertEqual(
            evaluate_expression("(MIT AND (GPL-3.0-only OR BSD-3-Clause)) AND Apache-2.0", POLICY).decision,
            ALLOW,
        )

    def test_with_exception_matches_combined_term(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.decision, ALLOW)
        self.assertIn("WITH Classpath-exception-2.0 is allowlisted", result.reason)

    def test_with_unlisted_exception_falls_back_to_license(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)
        self.assertEqual(result.decision, REVIEW)

    def test_denied_combined_term_wins(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT WITH Foo-exception"}))
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", policy).decision, DENY)

    def test_deny_wins_over_allow(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_policy_review(self) -> None:
        report = evaluate_inventory([{"name": "readline", "version": "8.2", "license": "GPL-3.0-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "copyleft", "version": "2.0", "license": "LGPL-2.1-only"},
                {"name": "banned", "version": "3.0", "license": "SSPL-1.0"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "5.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertEqual(decisions["banned"].reason, "SSPL-1.0 is denylisted")
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression: unknown operator 'XOR'", decisions["broken"].reason)
        self.assertEqual(decisions["missing"].reason, "no license declared")
        self.assertEqual([item.name for item in report.by_decision(DENY)], ["banned", "broken", "missing"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
