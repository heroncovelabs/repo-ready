import unittest

from repo_ready.license_gate_d27o9b_098 import (
    ALLOW,
    DENY,
    REVIEW,
    ComponentDecision,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction(License("MIT"), Conjunction(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            Conjunction(Disjunction(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)))"),
            Conjunction(License("MIT"), Disjunction(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Disjunction(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            Conjunction(License("LicenseRef-acme"), License("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH AND",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT Apache-2.0", "MIT and Apache-2.0", "MIT AND or"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("mpl-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_unlisted_license_is_denied(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertEqual(verdict.reasons, ("WTFPL is not covered by the policy",))

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY).decision, REVIEW)

    def test_and_picks_most_restrictive(self) -> None:
        verdict = evaluate_expression("MIT AND MPL-2.0 AND LGPL-2.1-only", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(
            verdict.reasons,
            ("MPL-2.0 is copyleft and requires review", "LGPL-2.1-only is copyleft and requires review"),
        )

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only", POLICY).decision, DENY)

    def test_with_exception_term_overrides_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, DENY)
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted",))

    def test_with_unlisted_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT WITH Custom-exception", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Custom-exception", POLICY).decision, DENY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "click": "BSD-3-Clause OR MIT"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.name for item in report.decisions], ["click", "requests"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "certifi": "MPL-2.0"}, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            {"good": "MIT", "copyleft": "LGPL-2.1-only", "bad": "AGPL-3.0-only", "broken": "MIT XOR"},
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["good"], ComponentDecision("good", "MIT", ALLOW, ("MIT is allowlisted",)))
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertEqual(decisions["bad"].reasons, ("AGPL-3.0-only is denylisted",))
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertTrue(decisions["broken"].reasons[0].startswith("malformed license expression:"))

    def test_empty_expression_fails_closed(self) -> None:
        report = evaluate_inventory({"mystery": "", "unknown": None}, POLICY)
        self.assertEqual([item.decision for item in report.decisions], [DENY, DENY])
        self.assertEqual(report.status, "fail")


if __name__ == "__main__":
    unittest.main()
