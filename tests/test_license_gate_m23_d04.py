import unittest

from repo_ready.license_gate_m23_d04 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"AGPL-3.0-only", "GPL-3.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only"}),
)


def _decide(expression: str) -> str:
    return evaluate(parse_expression(expression), POLICY.classify).decision


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(
            parse_expression("LicenseRef-Custom-1.0"), License("LicenseRef-Custom-1.0")
        )

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            Or((License("MIT"), And((License("Apache-2.0"), License("GPL-3.0-only"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("GPL-3.0-only"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (BSD-3-Clause OR ISC)) OR Zlib)"),
            Or(
                (
                    And((License("MIT"), Or((License("BSD-3-Clause"), License("ISC"))))),
                    License("Zlib"),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(
            str(License("GPL-2.0-only", "Classpath-exception-2.0")),
            "GPL-2.0-only WITH Classpath-exception-2.0",
        )

    def test_lowercase_operators(self) -> None:
        self.assertEqual(
            parse_expression("mit or apache-2.0"),
            Or((License("mit"), License("apache-2.0"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(message, str(context.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty license expression")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT And Apache-2.0", "unknown operator 'And'")
        self.assertRejected("MIT && Apache-2.0", "invalid token '&&'")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND", "expected a license identifier but found end of expression")
        self.assertRejected("OR MIT", "expected a license identifier but found 'OR'")
        self.assertRejected("MIT WITH", "expected an exception identifier")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "expected ')' but found end of expression")
        self.assertRejected("MIT)", "unexpected ')'")
        self.assertRejected("()", "expected a license identifier but found ')'")

    def test_with_requires_single_license(self) -> None:
        self.assertRejected("(MIT OR ISC) WITH Foo-exception", "WITH must follow")
        self.assertRejected("MIT WITH A WITH B", "WITH must follow")
        self.assertRejected("MIT WITH (Foo)", "expected an exception identifier but found '('")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression("MIT XOR ISC")
        self.assertEqual(context.exception.position, 4)


class TestEvaluate(unittest.TestCase):
    def test_or_picks_most_favourable(self) -> None:
        self.assertEqual(_decide("GPL-3.0-only OR MIT"), "allow")
        self.assertEqual(_decide("GPL-3.0-only OR MPL-2.0"), "review")

    def test_and_takes_least_favourable(self) -> None:
        self.assertEqual(_decide("MIT AND Apache-2.0"), "allow")
        self.assertEqual(_decide("MIT AND MPL-2.0"), "review")
        self.assertEqual(_decide("MIT AND GPL-3.0-only"), "deny")

    def test_nested_precedence(self) -> None:
        self.assertEqual(_decide("MIT OR Apache-2.0 AND GPL-3.0-only"), "allow")
        self.assertEqual(_decide("(MIT OR Apache-2.0) AND GPL-3.0-only"), "deny")
        self.assertEqual(_decide("GPL-3.0-only AND (MIT OR (MPL-2.0 AND BSD-3-Clause))"), "deny")
        self.assertEqual(_decide("(GPL-3.0-only AND MIT) OR (MPL-2.0 AND BSD-3-Clause)"), "review")

    def test_and_reason_lists_every_cause(self) -> None:
        expression = parse_expression("GPL-3.0-only AND MIT AND AGPL-3.0-only")
        verdict = evaluate(expression, POLICY.classify)
        self.assertEqual(
            verdict.reason,
            "GPL-3.0-only: GPL-3.0-only is denylisted; AGPL-3.0-only: AGPL-3.0-only is denylisted",
        )

    def test_with_exception_policy(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            copyleft_review=frozenset({"GPL-2.0-only"}),
        )
        allowed = policy.classify(License("GPL-2.0-only", "Classpath-exception-2.0"))
        self.assertEqual(allowed.decision, "allow")
        fallback = policy.classify(License("GPL-2.0-only", "Autoconf-exception-2.0"))
        self.assertEqual(fallback.decision, "review")

    def test_with_exception_does_not_lift_denylist(self) -> None:
        self.assertEqual(_decide("GPL-3.0-only WITH GCC-exception-3.1"), "deny")

    def test_case_insensitive_and_unknown_denied(self) -> None:
        self.assertEqual(_decide("mit"), "allow")
        verdict = POLICY.classify(License("WTFPL"))
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.reason, "WTFPL: not in allowlist")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(policy.classify(License("MIT")).decision, "deny")


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause"),
                Component("dual", "1.0", "GPL-3.0-only OR MIT"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], ["allow"] * 3)

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")

    def test_copyleft_needs_review(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MIT"), Component("b", "2", "LGPL-2.1-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(
            report.decisions[1].reason, "LGPL-2.1-only: LGPL-2.1-only is copyleft and needs review"
        )

    def test_denied_component_fails(self) -> None:
        report = evaluate_inventory(
            [
                Component("a", "1", "MPL-2.0"),
                Component("b", "2", "AGPL-3.0-only"),
                Component("c", "3", "MIT"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            [(d.component.name, d.decision) for d in report.decisions],
            [("a", "review"), ("b", "deny"), ("c", "allow")],
        )

    def test_malformed_expression_fails_closed(self) -> None:
        decision = evaluate_component(Component("x", "1", "MIT XOR Apache-2.0"), POLICY)
        self.assertEqual(decision.decision, "deny")
        self.assertTrue(decision.reason.startswith("invalid license expression: unknown operator"))
        self.assertEqual(evaluate_inventory([Component("y", "1", "")], POLICY).status, "fail")


if __name__ == "__main__":
    unittest.main()
