import unittest

from repo_ready.license_gate_d26o7c_134 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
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
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            str(tree), "((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib)))"
        )

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            OrExpression(
                (LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_license_ref_and_or_later(self) -> None:
        tree = parse_expression("LicenseRef-Internal AND GPL-2.0+")
        self.assertEqual(
            tree, AndExpression((LicenseTerm("LicenseRef-Internal"), LicenseTerm("GPL-2.0+")))
        )

    def test_syntax_errors(self) -> None:
        cases = {
            "": "empty",
            "   ": "empty",
            "MIT AND": "end of expression",
            "OR MIT": "license identifier",
            "(MIT OR Apache-2.0": "missing ')'",
            "MIT OR Apache-2.0)": "unbalanced ')'",
            "()": "license identifier",
            "MIT WITH": "exception identifier",
            "(MIT OR ISC) WITH Classpath-exception-2.0": "unexpected 'WITH'",
            "MIT WITH Foo WITH Bar": "unexpected 'WITH'",
            "MIT Apache-2.0": "unknown operator",
            "MIT@1 OR ISC": "license identifier",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError) as caught:
                    parse_expression(text)
                self.assertIn(message, str(caught.exception))

    def test_unknown_operators_are_rejected(self) -> None:
        for text in ("MIT XOR ISC", "MIT and ISC", "MIT & ISC", "GPL-2.0-only with Foo"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT OR ISC XOR Zlib")
        self.assertEqual(caught.exception.position, 11)


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND ISC", {"MIT"}))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND ISC", {"MIT"}))
        self.assertTrue(evaluate_expression("(MIT OR GPL-3.0-only) AND ISC", {"mit", "ISC"}))

    def test_with_exception_accepted_by_term_or_base_license(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, {expression}))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression(expression, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestPolicy(unittest.TestCase):
    def decide(self, expression: str):
        return evaluate_component(Component("pkg", "1.0", expression), POLICY)

    def test_allowlisted_license_passes(self) -> None:
        result = self.decide("MIT")
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(result.reason, "MIT is on the allowlist")

    def test_denylisted_license_fails(self) -> None:
        result = self.decide("AGPL-3.0-only")
        self.assertEqual(result.decision, DENY)
        self.assertIn("denylist", result.reason)

    def test_copyleft_license_needs_review(self) -> None:
        result = self.decide("LGPL-2.1-only")
        self.assertEqual(result.decision, REVIEW)
        self.assertIn("copyleft-review", result.reason)

    def test_unknown_license_fails_closed(self) -> None:
        result = self.decide("WTFPL")
        self.assertEqual(result.decision, DENY)
        self.assertEqual(result.reason, "WTFPL is not on the allowlist")

    def test_or_picks_most_permissive_and_and_most_restrictive(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT").decision, ALLOW)
        self.assertEqual(self.decide("MIT AND MPL-2.0").decision, REVIEW)
        self.assertEqual(self.decide("MIT OR MPL-2.0 AND AGPL-3.0-only").decision, ALLOW)
        self.assertEqual(self.decide("(MIT OR MPL-2.0) AND AGPL-3.0-only").decision, DENY)
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND (MPL-2.0 OR WTFPL)").decision, REVIEW)

    def test_with_exception_matches_full_term_before_base(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0").decision, ALLOW)
        result = self.decide("GPL-2.0-only WITH GCC-exception-2.0")
        self.assertEqual(result.decision, DENY)
        self.assertEqual(result.reason, "GPL-2.0-only is on the denylist")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        self.assertEqual(evaluate_component(Component("pkg", "1", "MIT"), policy).decision, DENY)

    def test_malformed_expression_is_denied(self) -> None:
        result = self.decide("MIT XOR ISC")
        self.assertEqual(result.decision, DENY)
        self.assertIn("invalid license expression", result.reason)
        self.assertIn("unknown operator 'XOR'", result.reason)


class TestInventory(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MIT"), {"name": "b", "version": "2", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.component.name for d in report.decisions], ["a", "b"])

    def test_inventory_needs_review(self) -> None:
        report = evaluate_inventory([Component("a", "1", "MIT"), Component("b", "1", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("a", "1", "MIT"),
                Component("b", "1", "MPL-2.0"),
                Component("c", "1", "AGPL-3.0-only"),
                {"name": "d", "version": "1"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW, DENY, DENY])
        self.assertIn("empty license expression", report.decisions[3].reason)


if __name__ == "__main__":
    unittest.main()
