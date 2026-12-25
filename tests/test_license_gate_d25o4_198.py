import unittest

from repo_ready.license_gate_d25o4_198 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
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
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-3.0-only)"),
            Or(
                (
                    And((License("MIT"), Or((License("ISC"), License("Zlib"))))),
                    License("GPL-3.0-only"),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND DocumentRef-spdx:LicenseRef-custom"),
            And((License("GPL-2.0+"), License("DocumentRef-spdx:LicenseRef-custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(message, str(context.exception))

    def test_empty_expression(self) -> None:
        self.assert_rejected("   ", "empty license expression")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_unknown_operator_inside_parentheses(self) -> None:
        self.assert_rejected("(MIT XOR ISC)", "unknown operator 'XOR'")

    def test_unexpected_character(self) -> None:
        self.assert_rejected("MIT / Apache-2.0", "unexpected character '/'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "got end of expression")

    def test_leading_operator(self) -> None:
        self.assert_rejected("OR MIT", "expected a license or '(', got 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR ISC", "expected ')'")
        self.assert_rejected("MIT OR ISC)", "unexpected ')'")

    def test_empty_parentheses(self) -> None:
        self.assert_rejected("()", "expected a license or '(', got ')'")

    def test_missing_or_invalid_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "expected a license exception")
        self.assert_rejected("GPL-2.0-only WITH (MIT)", "invalid license exception '('")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression("MIT XOR ISC")
        self.assertEqual(context.exception.position, 4)


class TestSatisfies(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND ISC", accepted))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND ISC", accepted))

    def test_case_insensitive(self) -> None:
        self.assertTrue(satisfies("apache-2.0 AND mit", {"Apache-2.0", "MIT"}))

    def test_exception_requires_base_or_exact_term(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only  WITH  Classpath-exception-2.0"}))
        self.assertFalse(satisfies(expression, {"MIT"}))
        self.assertFalse(satisfies("GPL-2.0-only", {expression}))


class TestPolicyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
            denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
            copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
        )

    def decide(self, expression: str):
        report = evaluate_inventory([{"name": "pkg", "license": expression}], self.policy)
        return report.decisions[0]

    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause"},
                {"name": "dual", "license": "MIT OR GPL-3.0-only"},
            ],
            self.policy,
        )
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW, ALLOW])
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "mongo", "license": "SSPL-1.0"},
            ],
            self.policy,
        )
        self.assertEqual(report.decisions[1].decision, DENY)
        self.assertEqual(report.decisions[1].reason, "SSPL-1.0 is on the denylist")
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)

    def test_copyleft_component_needs_review(self) -> None:
        report = evaluate_inventory([{"name": "readline", "license": "GPL-3.0-only"}], self.policy)
        self.assertEqual(report.decisions[0].decision, REVIEW)
        self.assertEqual(report.decisions[0].reason, "GPL-3.0-only requires copyleft review")
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_unlisted_license_is_denied(self) -> None:
        decision = self.decide("WTFPL")
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "WTFPL is not on the allowlist")

    def test_or_takes_best_and_and_takes_worst(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR LGPL-2.1-only").decision, REVIEW)
        decision = self.decide("MIT AND (AGPL-3.0-only OR SSPL-1.0)")
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("AGPL-3.0-only is on the denylist",))

    def test_nested_precedence_in_policy(self) -> None:
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only AND Apache-2.0").decision, ALLOW)
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND SSPL-1.0").decision, DENY)

    def test_exact_exception_entry_overrides_base_license(self) -> None:
        decision = self.decide("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reason, "GPL-2.0-only WITH Classpath-exception-2.0 is on the allowlist")
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-3.1").decision, REVIEW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        report = evaluate_inventory([{"name": "pkg", "license": "MIT"}], policy)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_malformed_expression_fails_closed(self) -> None:
        decision = self.decide("MIT XOR Apache-2.0")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed license expression: unknown operator 'XOR'", decision.reason)

    def test_missing_license_fails_closed(self) -> None:
        report = evaluate_inventory([{"name": "mystery"}, {"name": "blank", "license": " "}], self.policy)
        self.assertEqual([d.decision for d in report.decisions], [DENY, DENY])
        self.assertEqual(report.decisions[0].reason, "no license declared")
        self.assertEqual(report.status, "fail")


if __name__ == "__main__":
    unittest.main()
