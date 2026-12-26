import unittest

from repo_ready.license_gate_d26o8a_198 import (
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

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        expr = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            expr,
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        expr = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))")
        self.assertIsInstance(expr, AndExpression)
        self.assertEqual(str(expr), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))")

    def test_with_exception(self) -> None:
        expr = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expr,
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_license_ref_and_or_later(self) -> None:
        expr = parse_expression("LicenseRef-Custom AND GPL-2.0+")
        self.assertEqual(expr, AndExpression((LicenseTerm("LicenseRef-Custom"), LicenseTerm("GPL-2.0+"))))

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT && Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT, Apache-2.0",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator_message(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND SSPL-1.0", POLICY).decision, DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND AGPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(
            evaluate_expression("(SSPL-1.0 OR (MPL-2.0 AND MIT)) AND Apache-2.0", POLICY).decision,
            REVIEW,
        )

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, ALLOW
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, REVIEW)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY).decision, REVIEW
        )
        self.assertEqual(evaluate_expression("MIT WITH Some-exception", POLICY).decision, ALLOW)

    def test_unlisted_license_denied_and_matching_is_case_insensitive(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertIn("not on the allowlist", verdict.reasons[0])
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "Apache-2.0 OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_policy_review(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "LGPL-2.1-only AND MIT"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertIn("copyleft review", report.components[0].reasons[0])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "bad", "version": "1", "license": "SSPL-1.0"},
                {"name": "broken", "version": "1", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "1"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {c.name: c.decision for c in report.components}
        self.assertEqual(decisions, {"ok": ALLOW, "bad": DENY, "broken": DENY, "missing": DENY})
        broken = report.components[2]
        self.assertIn("malformed license expression", broken.reasons[0])
        self.assertEqual(report.components[3].reasons, ("no license declared",))


if __name__ == "__main__":
    unittest.main()
