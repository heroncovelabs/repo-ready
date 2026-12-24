import unittest

from repo_ready.license_gate_d24a6_079 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseTerm("MIT")
APACHE = LicenseTerm("Apache-2.0")
BSD = LicenseTerm("BSD-3-Clause")

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), MIT)

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression((MIT, AndExpression((APACHE, BSD)))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            OrExpression((AndExpression((MIT, APACHE)), BSD)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            AndExpression((OrExpression((MIT, APACHE)), BSD)),
        )

    def test_nested_parentheses(self) -> None:
        expression = parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)) OR GPL-2.0-or-later)")
        self.assertEqual(
            expression,
            OrExpression((AndExpression((MIT, OrExpression((APACHE, BSD)))), LicenseTerm("GPL-2.0-or-later"))),
        )
        self.assertEqual(str(expression), "(MIT AND (Apache-2.0 OR BSD-3-Clause)) OR GPL-2.0-or-later")

    def test_with_exception_binds_to_license(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), MIT)),
        )

    def test_license_refs_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            AndExpression((LicenseTerm("LicenseRef-acme"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator_raises(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT NOT Apache-2.0"]:
            with self.subTest(text=text), self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_best_operand(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY).decision, REVIEW)

    def test_and_imposes_worst_operand(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND SSPL-1.0", POLICY).decision, DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND SSPL-1.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND SSPL-1.0", POLICY).decision, DENY)

    def test_with_exception_listed_as_full_term(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertIn("Classpath-exception-2.0", verdict.reason)

    def test_with_exception_falls_back_to_license_id(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("SSPL-1.0 WITH Classpath-exception-2.0", POLICY).decision, DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertIn("not on any policy list", verdict.reason)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_policy_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "2.0", "license": "MPL-2.0"},
                {"name": "bad", "version": "3.0", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR GPL"},
                {"name": "missing", "version": "5.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["weak"].decision, REVIEW)
        self.assertIn("requires review", decisions["weak"].reason)
        self.assertEqual(decisions["bad"].decision, DENY)
        self.assertIn("denylist", decisions["bad"].reason)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("malformed", decisions["broken"].reason)
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertEqual([d.name for d in report.by_decision(DENY)], ["bad", "broken", "missing"])

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "LGPL-2.1-only AND MIT"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
