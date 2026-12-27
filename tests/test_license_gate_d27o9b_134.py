import unittest

from repo_ready.license_gate_d27o9b_134 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate,
    evaluate_inventory,
    parse_expression,
)


def _allowing(*license_ids: str):
    return lambda term: ALLOW if str(term) in license_ids else DENY


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR ISC) AND (Apache-2.0 OR BSD-3-Clause))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("ISC"))),
                    OrExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_chains_are_flattened(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND ISC AND Zlib"),
            AndExpression((LicenseTerm("MIT"), LicenseTerm("ISC"), LicenseTerm("Zlib"))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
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

    def test_lowercase_operator(self) -> None:
        self.assert_rejected("MIT or Apache-2.0", "must be uppercase")

    def test_invalid_characters(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "invalid token '&'")

    def test_missing_operand(self) -> None:
        self.assert_rejected("MIT AND", "got end of expression")
        self.assert_rejected("OR MIT", "expected license identifier")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR ISC", "expected ')'")
        self.assert_rejected("MIT OR ISC)", "unexpected ')'")
        self.assert_rejected("()", "expected license identifier")

    def test_bad_with_usage(self) -> None:
        self.assert_rejected("MIT WITH", "expected exception identifier")
        self.assert_rejected("(GPL-2.0-only) WITH Classpath-exception-2.0", "unexpected 'WITH'")
        self.assert_rejected("GPL-2.0-only WITH Foo+", "invalid exception identifier")

    def test_excessive_nesting(self) -> None:
        self.assert_rejected("(" * 100 + "MIT" + ")" * 100, "nested deeper")


class TestEvaluate(unittest.TestCase):
    def test_nested_and_or_precedence(self) -> None:
        expression = "MIT OR Apache-2.0 AND GPL-3.0-only"
        self.assertEqual(evaluate(expression, _allowing("MIT")), ALLOW)
        self.assertEqual(evaluate(expression, _allowing("Apache-2.0")), DENY)
        self.assertEqual(evaluate(expression, _allowing("Apache-2.0", "GPL-3.0-only")), ALLOW)

    def test_parentheses_change_result(self) -> None:
        expression = "(MIT OR Apache-2.0) AND GPL-3.0-only"
        self.assertEqual(evaluate(expression, _allowing("MIT")), DENY)
        self.assertEqual(evaluate(expression, _allowing("MIT", "GPL-3.0-only")), ALLOW)

    def test_with_exception_is_part_of_the_term(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertEqual(evaluate(expression, _allowing("GPL-2.0-only")), DENY)
        self.assertEqual(
            evaluate(expression, _allowing("GPL-2.0-only WITH Classpath-exception-2.0")), ALLOW
        )

    def test_or_picks_best_and_picks_worst(self) -> None:
        def decide(term: LicenseTerm) -> str:
            return {"MIT": ALLOW, "LGPL-2.1-only": REVIEW}.get(term.license_id, DENY)

        self.assertEqual(evaluate("LGPL-2.1-only OR GPL-3.0-only", decide), REVIEW)
        self.assertEqual(evaluate("MIT AND LGPL-2.1-only", decide), REVIEW)
        self.assertEqual(evaluate("MIT AND (LGPL-2.1-only OR GPL-3.0-only)", decide), REVIEW)


POLICY = LicensePolicy(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestLicensePolicy(unittest.TestCase):
    def test_list_precedence_and_default_deny(self) -> None:
        self.assertEqual(POLICY.decide(LicenseTerm("mit")), ALLOW)
        self.assertEqual(POLICY.decide(LicenseTerm("MPL-2.0")), REVIEW)
        self.assertEqual(POLICY.decide(LicenseTerm("AGPL-3.0-only")), DENY)
        self.assertEqual(POLICY.decide(LicenseTerm("LicenseRef-Custom")), DENY)
        both = LicensePolicy(allowlist=["MIT"], denylist=["MIT"])
        self.assertEqual(both.decide(LicenseTerm("MIT")), DENY)

    def test_exact_with_entry_overrides_base_license(self) -> None:
        self.assertEqual(
            POLICY.decide(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0")), ALLOW
        )
        self.assertEqual(POLICY.decide(LicenseTerm("GPL-2.0-only", "Other-exception")), DENY)
        self.assertEqual(POLICY.decide(LicenseTerm("Apache-2.0", "LLVM-exception")), ALLOW)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0"),
                Component("click", "BSD-3-Clause OR AGPL-3.0-only"),
                Component("jna", "GPL-2.0-only WITH Classpath-exception-2.0"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.outcome, "pass")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "allowed: BSD-3-Clause")

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "MIT AND (LGPL-2.1-only OR AGPL-3.0-only)")],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.outcome, "review")
        self.assertEqual([d.name for d in report.needs_review], ["b"])
        self.assertEqual(report.needs_review[0].reason, "copyleft review required: LGPL-2.1-only")

    def test_policy_fail(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("bad", "MIT AND AGPL-3.0-only AND LicenseRef-Custom"),
                Component("lgpl", "LGPL-2.1-only"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.outcome, "fail")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, DENY, REVIEW])
        self.assertEqual(
            report.denied[0].reason,
            "denied: AGPL-3.0-only is denylisted; LicenseRef-Custom is not allowlisted",
        )

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory(
            [Component("weird", "MIT XOR Apache-2.0"), Component("blank", "")], POLICY
        )
        self.assertEqual(report.outcome, "fail")
        self.assertEqual([d.decision for d in report.decisions], [DENY, DENY])
        self.assertTrue(report.decisions[0].reason.startswith("invalid license expression:"))
        self.assertIn("unknown operator 'XOR'", report.decisions[0].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
