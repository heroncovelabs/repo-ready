import unittest

from repo_ready.license_gate_d26o8a_034 import (
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression((LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression(
                        (LicenseTerm("BSD-3-Clause"), AndExpression((LicenseTerm("ISC"), LicenseTerm("Zlib"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            OrExpression((LicenseTerm("GPL-2.0-or-later", "Bison-exception-2.2"), LicenseTerm("MIT"))),
        )

    def test_license_ref_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme:Custom-1 AND GPL-2.0+"),
            AndExpression((LicenseTerm("LicenseRef-acme:Custom-1"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        self.assertIn(message, str(context.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT or Apache-2.0", "unknown operator 'or'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced ')'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end")
        self.assert_rejected("OR MIT", "expected a license identifier")

    def test_with_requires_simple_license_and_exception(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0) WITH Classpath-exception-2.0", "unknown operator 'WITH'")
        self.assert_rejected("MIT WITH AND", "expected an exception identifier")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT / Apache-2.0", "invalid character '/'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def decide(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)[0]

    def test_or_takes_most_permissive_branch(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only OR MIT"), "allow")

    def test_and_takes_most_restrictive_operand(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-2.0-only"), "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND SSPL-1.0"), "deny")

    def test_with_exception_matched_in_full(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")

    def test_with_exception_falls_back_to_license(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(self.decide("WTFPL"), "deny")

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.decide("mit"), "allow")

    def test_deny_overrides_allow(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(evaluate_expression(LicenseTerm("MIT"), policy)[0], "deny")

    def test_and_reports_driving_terms(self) -> None:
        _, terms = evaluate_expression(parse_expression("MIT AND MPL-2.0 AND LGPL-2.1-only"), POLICY)
        self.assertEqual(terms, (LicenseTerm("MPL-2.0"), LicenseTerm("LGPL-2.1-only")))


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "click": "BSD-3-Clause OR GPL-2.0-only"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[1].reason, "allowed: BSD-3-Clause")

    def test_policy_review(self) -> None:
        report = evaluate_inventory([("libfoo", "MIT AND MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.decisions[0].reason, "copyleft review required: MPL-2.0")

    def test_policy_fail(self) -> None:
        report = evaluate_inventory(
            {"ok": "MIT", "db": "SSPL-1.0", "mystery": "Unlicensed-Thing", "lib": "GPL-2.0-only"}, POLICY
        )
        self.assertEqual(report.status, "fail")
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(decisions, {"ok": "allow", "db": "deny", "mystery": "deny", "lib": "review"})

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory({"broken": "MIT XOR Apache-2.0"}, POLICY)
        decision = report.decisions[0]
        self.assertEqual(decision.decision, "deny")
        self.assertTrue(decision.reason.startswith("malformed license expression:"))
        self.assertEqual(report.status, "fail")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory({}, POLICY).passed)


if __name__ == "__main__":
    unittest.main()
