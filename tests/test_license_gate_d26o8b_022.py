import unittest

from repo_ready.license_gate_d26o8b_022 import (
    AndExpression,
    Component,
    Decision,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception_binds_tighter_than_and(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            AndExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_plus_and_license_ref_identifiers(self) -> None:
        node = parse_expression("GPL-2.0+ OR LicenseRef-Custom-1")
        self.assertEqual(node, OrExpression((LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-Custom-1"))))


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(expression)
        self.assertIn(fragment, str(ctx.exception))

    def test_empty_expression(self) -> None:
        self.assert_rejected("   ", "empty expression")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_symbolic_operator(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&' at position 4")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "unexpected end of expression")
        self.assert_rejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end of expression")
        self.assert_rejected("OR MIT", "expected license identifier")

    def test_with_requires_license_and_exception(self) -> None:
        self.assert_rejected("(MIT) WITH Classpath-exception-2.0", "WITH must follow a license identifier")
        self.assert_rejected("GPL-2.0-only WITH (MIT)", "expected exception identifier")
        self.assert_rejected("GPL-2.0-only WITH", "unexpected end of expression")

    def test_error_is_value_error_with_position(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_expression("MIT OR OR Apache-2.0")
        self.assertIsInstance(ctx.exception, LicenseExpressionError)
        self.assertEqual(ctx.exception.position, 7)


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_most_permissive_alternative(self) -> None:
        decision, terms, _ = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        self.assertEqual(terms, (LicenseTerm("MIT"),))

    def test_and_requires_every_operand(self) -> None:
        decision, _, reasons = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertIs(decision, Decision.DENY)
        self.assertIn("AGPL-3.0-only is denylisted", reasons)

    def test_nested_precedence_changes_outcome(self) -> None:
        unparenthesized, _, _ = evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY)
        grouped, _, _ = evaluate_expression("(MIT OR SSPL-1.0) AND SSPL-1.0", POLICY)
        self.assertIs(unparenthesized, Decision.ALLOW)
        self.assertIs(grouped, Decision.DENY)

    def test_copyleft_requires_review(self) -> None:
        decision, _, reasons = evaluate_expression("GPL-3.0-or-later AND MIT", POLICY)
        self.assertIs(decision, Decision.REVIEW)
        self.assertIn("GPL-3.0-or-later is copyleft and requires review", reasons)

    def test_listed_with_exception_overrides_base_license(self) -> None:
        decision, terms, _ = evaluate_expression("gpl-2.0-only WITH classpath-exception-2.0", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        self.assertEqual(str(terms[0]), "gpl-2.0-only WITH classpath-exception-2.0")

    def test_unlisted_with_exception_falls_back_to_base_license(self) -> None:
        review, _, _ = evaluate_expression("LGPL-2.1-only WITH OCaml-LGPL-linking-exception", POLICY)
        denied, _, _ = evaluate_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(review, Decision.REVIEW)
        self.assertIs(denied, Decision.DENY)

    def test_unknown_license_fails_closed(self) -> None:
        decision, _, reasons = evaluate_expression("LicenseRef-Proprietary", POLICY)
        self.assertIs(decision, Decision.DENY)
        self.assertEqual(reasons, ("LicenseRef-Proprietary is not in the allowlist",))

    def test_invalid_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                Component("dual", "1.0.0", "(MIT OR GPL-3.0-or-later) AND BSD-3-Clause"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertIs(report.decision, Decision.ALLOW)
        self.assertEqual(report.decisions[1].selected_licenses, ("MIT", "BSD-3-Clause"))

    def test_inventory_reports_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "2.0", "GPL-2.0-only"),
                Component("banned", "3.0", "SSPL-1.0"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertIs(report.decision, Decision.DENY)
        self.assertEqual(
            [(item.component.name, item.decision) for item in report.decisions],
            [("ok", Decision.ALLOW), ("copyleft", Decision.REVIEW), ("banned", Decision.DENY)],
        )
        self.assertEqual([item.component.name for item in report.by_decision(Decision.REVIEW)], ["copyleft"])

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("copyleft", "2.0", "LGPL-2.1-only")], POLICY)
        self.assertIs(report.decision, Decision.REVIEW)
        self.assertFalse(report.passed)

    def test_malformed_expression_is_denied(self) -> None:
        result = evaluate_component(Component("broken", "0.1", "MIT XOR Apache-2.0"), POLICY)
        self.assertIs(result.decision, Decision.DENY)
        self.assertEqual(result.selected_licenses, ())
        self.assertIn("invalid license expression", result.reasons[0])
        self.assertIn("unknown operator", result.reasons[0])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
