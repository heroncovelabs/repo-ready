import unittest

from repo_ready.license_gate_d27o9a_046 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"},
    allowed_exceptions={"Classpath-exception-2.0"},
)


def decide(expression):
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self):
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self):
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self):
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )

    def test_with_exception_and_or_later(self):
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0+", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_license_ref(self):
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            LicenseTerm("DocumentRef-spdx:LicenseRef-custom"),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression, fragment):
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        self.assertIn(fragment, str(caught.exception))

    def test_empty(self):
        self.assert_rejected("   ", "empty expression")

    def test_unknown_operator(self):
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self):
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_symbolic_operator(self):
        self.assert_rejected("MIT | Apache-2.0", "unexpected character '|'")

    def test_dangling_operator(self):
        self.assert_rejected("MIT AND", "expression ended")
        self.assert_rejected("OR MIT", "expected a license but found 'OR'")

    def test_unbalanced_parentheses(self):
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced ')'")
        self.assert_rejected("()", "expected a license but found ')'")

    def test_bad_with_clause(self):
        self.assert_rejected("MIT WITH", "expression ended")
        self.assert_rejected("GPL-2.0-only WITH (Classpath-exception-2.0)", "invalid exception")
        self.assert_rejected("GPL-2.0-only WITH A WITH B", "unexpected 'WITH'")

    def test_error_reports_position(self):
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)


class TestEvaluation(unittest.TestCase):
    def test_term_decisions(self):
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("Unlisted-1.0"), DENY)

    def test_or_picks_most_favourable(self):
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR GPL-2.0-only"), REVIEW)

    def test_and_picks_least_favourable(self):
        self.assertEqual(decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("MIT AND SSPL-1.0"), DENY)

    def test_nested_precedence_changes_outcome(self):
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("MIT AND (SSPL-1.0 OR (GPL-2.0-only AND Apache-2.0))"), REVIEW)

    def test_approved_exception_clears_copyleft_review(self):
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_unapproved_exception_keeps_review(self):
        self.assertEqual(decide("GPL-2.0-only WITH LLVM-exception"), REVIEW)

    def test_exception_does_not_rescue_denylisted_license(self):
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_exact_with_term_on_denylist(self):
        policy = LicensePolicy(
            allowlist={"Apache-2.0"}, denylist={"Apache-2.0 WITH LLVM-exception"}
        )
        expression = parse_expression("Apache-2.0 WITH LLVM-exception")
        self.assertEqual(evaluate_expression(expression, policy)[0], DENY)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self):
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause OR GPL-2.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_gate_fails_with_per_component_decisions(self):
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "2.0", "LGPL-2.1-only"),
                Component("banned", "3.0", "MIT AND AGPL-3.0-only"),
                Component("broken", "4.0", "MIT XOR Apache-2.0"),
                Component("missing", "5.0", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertIn("requires review", decisions["copyleft"].reasons[0])
        self.assertEqual(decisions["banned"].decision, DENY)
        self.assertIn("AGPL-3.0-only is denylisted", decisions["banned"].reasons)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("malformed license expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertEqual([item.name for item in report.by_decision(DENY)], ["banned", "broken", "missing"])

    def test_review_alone_fails_gate(self):
        report = evaluate_inventory([Component("lib", "1.0", "GPL-3.0-or-later")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.by_decision(REVIEW)[0].name, "lib")


if __name__ == "__main__":
    unittest.main()
