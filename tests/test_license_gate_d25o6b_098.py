import unittest

from repo_ready.license_gate_d25o6b_098 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        expression = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expression,
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(expression), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme"),
            And((License("GPL-2.0+"), License("LicenseRef-acme"))),
        )

    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH AND",
            "MIT/Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & ISC", "MIT || ISC"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_nested_and_or(self) -> None:
        accepted = {"MIT", "BSD-3-Clause"}

        def is_acceptable(term: License) -> bool:
            return term.identifier in accepted

        self.assertTrue(evaluate(parse_expression("GPL-3.0-only OR MIT AND BSD-3-Clause"), is_acceptable))
        self.assertFalse(evaluate(parse_expression("(GPL-3.0-only OR MIT) AND ISC"), is_acceptable))
        self.assertTrue(evaluate(parse_expression("(GPL-3.0-only OR MIT) AND (ISC OR BSD-3-Clause)"), is_acceptable))


class TestPolicyGate(unittest.TestCase):
    def decide(self, expression: str) -> tuple[str, tuple[str, ...]]:
        report = evaluate_inventory([Component("pkg", expression)], POLICY)
        decision = report.decisions[0]
        return decision.verdict, decision.reasons

    def test_allowlisted_passes(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "Apache-2.0 AND bsd-3-clause")], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.verdict for d in report.decisions], ["allow", "allow"])

    def test_denylisted_fails(self) -> None:
        verdict, reasons = self.decide("MIT AND SSPL-1.0")
        self.assertEqual(verdict, "deny")
        self.assertEqual(reasons, ("SSPL-1.0 is denylisted",))

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(self.decide("WTFPL"), ("deny", ("WTFPL is not on the allowlist",)))

    def test_copyleft_requires_review(self) -> None:
        self.assertEqual(self.decide("LGPL-2.1-or-later"), ("review", ("LGPL-2.1-or-later requires copyleft review",)))

    def test_or_picks_most_lenient_choice(self) -> None:
        self.assertEqual(self.decide("SSPL-1.0 OR MIT"), ("allow", ("MIT is allowlisted",)))
        self.assertEqual(self.decide("SSPL-1.0 OR GPL-2.0-only")[0], "review")

    def test_precedence_changes_decision(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND Apache-2.0")[0], "allow")
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND WTFPL")[0], "deny")

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(
            self.decide("GPL-2.0-only WITH Classpath-exception-2.0"),
            ("allow", ("GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted",)),
        )
        # An exception the policy does not know falls back to the bare license.
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-3.1")[0], "review")

    def test_malformed_expression_is_denied(self) -> None:
        verdict, reasons = self.decide("MIT XOR Apache-2.0")
        self.assertEqual(verdict, "deny")
        self.assertTrue(reasons[0].startswith("malformed license expression"))

    def test_report_status_is_strictest_verdict(self) -> None:
        review = evaluate_inventory([Component("a", "MIT"), Component("b", "GPL-2.0-only")], POLICY)
        self.assertEqual(review.status, "review")
        self.assertFalse(review.passed)
        failed = evaluate_inventory([Component("a", "GPL-2.0-only"), Component("b", "SSPL-1.0")], POLICY)
        self.assertEqual(failed.status, "deny")
        self.assertEqual([d.component.name for d in failed.decisions], ["a", "b"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
