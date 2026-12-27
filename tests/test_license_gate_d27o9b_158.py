import unittest

from repo_ready.license_gate_d27o9b_158 import (
    And,
    Decision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    deny=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset(
        {"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
)


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("MPL-2.0"))),
                )
            ),
        )

    def test_with_exception_binds_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(node), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_precedence_changes_evaluation(self) -> None:
        # Without parentheses AND groups first, so MIT alone satisfies the OR.
        self.assertIs(
            evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).decision,
            Decision.ALLOW,
        )
        self.assertIs(
            evaluate_expression("AGPL-3.0-only AND (MIT OR Apache-2.0)", POLICY).decision,
            Decision.DENY,
        )
        self.assertIs(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY).decision,
            Decision.REVIEW,
        )


class TestEvaluateWithExceptions(unittest.TestCase):
    def test_exception_pair_overrides_bare_license(self) -> None:
        self.assertIs(evaluate_expression("GPL-2.0-only", POLICY).decision, Decision.DENY)
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(verdict.decision, Decision.REVIEW)
        self.assertIn("copyleft review", verdict.reasons[0])

    def test_unlisted_exception_falls_back_to_base_license(self) -> None:
        verdict = evaluate_expression("MIT WITH Some-exception", POLICY)
        self.assertIs(verdict.decision, Decision.ALLOW)
        verdict = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertIs(verdict.decision, Decision.DENY)

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertIs(evaluate_expression("mit AND apache-2.0", POLICY).decision, Decision.ALLOW)


class TestPolicyGate(unittest.TestCase):
    def test_gate_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([c.decision for c in report.components], [Decision.ALLOW] * 2)

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "2.0", "license": "LGPL-2.1-only"},
                {"name": "strong", "version": "3.0", "license": "AGPL-3.0-only"},
                {"name": "mystery", "version": "4.0", "license": "WTFPL"},
                {"name": "broken", "version": "5.0", "license": "MIT AND"},
                {"name": "bare", "version": "6.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {c.name: c.decision for c in report.components}
        self.assertEqual(
            decisions,
            {
                "ok": Decision.ALLOW,
                "weak": Decision.REVIEW,
                "strong": Decision.DENY,
                "mystery": Decision.DENY,
                "broken": Decision.DENY,
                "bare": Decision.DENY,
            },
        )
        self.assertEqual([c.name for c in report.needs_review], ["weak"])
        reasons = {c.name: c.reasons[0] for c in report.denied}
        self.assertIn("denylisted", reasons["strong"])
        self.assertIn("not in the allowlist", reasons["mystery"])
        self.assertIn("malformed", reasons["broken"])
        self.assertIn("missing", reasons["bare"])

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "m", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.denied, ())

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertIs(evaluate_expression("MIT", policy).decision, Decision.DENY)


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
            "MIT AND AND Apache-2.0",
        ]:
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "(MIT NOT BSD-3-Clause)"]:
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_as_identifier_is_rejected(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "must be uppercase"):
            parse_expression("MIT OR with")

    def test_evaluate_expression_fails_closed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR (Apache-2.0", POLICY)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


if __name__ == "__main__":
    unittest.main()
