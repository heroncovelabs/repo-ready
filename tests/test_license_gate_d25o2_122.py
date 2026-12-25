import unittest

from repo_ready.license_gate_d25o2_122 import (
    AndExpr,
    Component,
    LicenseExpressionError,
    LicenseId,
    LicensePolicy,
    OrExpr,
    Verdict,
    WithException,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
    allowed_exceptions=frozenset({"Classpath-exception-2.0"}),
)


class ParseTests(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseId("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpr((LicenseId("MIT"), AndExpr((LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause"))))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            OrExpr((AndExpr((LicenseId("MIT"), LicenseId("Apache-2.0"))), LicenseId("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only AND ISC))"),
            AndExpr(
                (
                    OrExpr((LicenseId("MIT"), LicenseId("Apache-2.0"))),
                    OrExpr(
                        (
                            LicenseId("BSD-3-Clause"),
                            AndExpr((LicenseId("GPL-2.0-only"), LicenseId("ISC"))),
                        )
                    ),
                )
            ),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            AndExpr(
                (
                    WithException(LicenseId("GPL-2.0-only"), "Classpath-exception-2.0"),
                    LicenseId("MIT"),
                )
            ),
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR BSD-3-Clause) WITH Classpath-exception-2.0",
            "MIT Apache-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_rejected(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "(MIT NOT BSD-3-Clause)"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class EvaluateTests(unittest.TestCase):
    def test_allowlisted_license_is_allowed_case_insensitively(self) -> None:
        self.assertIs(evaluate_expression("mit", POLICY).verdict, Verdict.ALLOW)

    def test_unknown_license_denied(self) -> None:
        decision = evaluate_expression("WTFPL", POLICY)
        self.assertIs(decision.verdict, Verdict.DENY)
        self.assertIn("not on the allowlist", decision.reasons[0])

    def test_or_picks_most_permissive(self) -> None:
        decision = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertIs(decision.verdict, Verdict.ALLOW)
        self.assertEqual(decision.licenses, ("MIT",))

    def test_and_takes_most_restrictive(self) -> None:
        decision = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertIs(decision.verdict, Verdict.REVIEW)
        self.assertEqual(decision.licenses, ("MIT", "GPL-2.0-only"))

    def test_precedence_changes_outcome(self) -> None:
        self.assertIs(
            evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).verdict, Verdict.ALLOW
        )
        self.assertIs(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND WTFPL", POLICY).verdict, Verdict.DENY
        )

    def test_approved_exception_clears_copyleft_review(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(decision.verdict, Verdict.ALLOW)
        self.assertEqual(decision.licenses, ("GPL-2.0-only WITH Classpath-exception-2.0",))

    def test_unapproved_exception_denied(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)
        self.assertIs(decision.verdict, Verdict.DENY)
        self.assertIn("not approved", decision.reasons[-1])

    def test_exception_does_not_rescue_denylisted_license(self) -> None:
        decision = evaluate_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(decision.verdict, Verdict.DENY)

    def test_denylist_overrides_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertIs(evaluate_expression("MIT", policy).verdict, Verdict.DENY)


class InventoryTests(unittest.TestCase):
    def test_inventory_passes_with_allowed_components(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0", "2.32.0"),
                Component("click", "BSD-3-Clause OR MIT"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.component.name for d in report.decisions], ["click", "requests"])
        self.assertTrue(all(d.verdict is Verdict.ALLOW for d in report.decisions))

    def test_inventory_fails_with_denied_component(self) -> None:
        report = evaluate_inventory(
            [Component("ok", "MIT"), Component("bad", "AGPL-3.0-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.component.name for d in report.by_verdict(Verdict.DENY)], ["bad"])
        self.assertIn("denylisted", report.by_verdict(Verdict.DENY)[0].reasons[0])

    def test_review_components_only_fail_when_requested(self) -> None:
        components = [Component("readline", "GPL-2.0-only")]
        self.assertTrue(evaluate_inventory(components, POLICY).passed)
        strict = evaluate_inventory(components, POLICY, fail_on_review=True)
        self.assertFalse(strict.passed)
        self.assertEqual(len(strict.by_verdict(Verdict.REVIEW)), 1)

    def test_malformed_expression_fails_closed(self) -> None:
        decision = evaluate_component(Component("weird", "MIT XOR Apache-2.0"), POLICY)
        self.assertIs(decision.verdict, Verdict.DENY)
        self.assertEqual(decision.licenses, ())
        self.assertIn("invalid license expression", decision.reasons[0])
        self.assertFalse(evaluate_inventory([Component("empty", "")], POLICY).passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
