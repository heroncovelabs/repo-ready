import unittest

from repo_ready.license_gate_d25o1_102 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
)


def _accepts(*names):
    allowed = set(names)
    return lambda term: str(term) in allowed


class TestParsing(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        expr = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            expr,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        expr = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            expr,
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )
        self.assertEqual(str(expr), "(MIT OR Apache-2.0) AND BSD-3-Clause")

    def test_nested_evaluation(self) -> None:
        expr = parse_expression("((MIT OR GPL-3.0-only) AND (Apache-2.0 OR (BSD-3-Clause AND ISC)))")
        self.assertTrue(expr.evaluate(_accepts("MIT", "Apache-2.0")))
        self.assertTrue(expr.evaluate(_accepts("GPL-3.0-only", "BSD-3-Clause", "ISC")))
        self.assertFalse(expr.evaluate(_accepts("MIT", "BSD-3-Clause")))

    def test_precedence_changes_evaluation(self) -> None:
        accepts = _accepts("MIT")
        self.assertTrue(parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause").evaluate(accepts))
        self.assertFalse(parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause").evaluate(accepts))

    def test_with_exception(self) -> None:
        expr = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(expr, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))))
        self.assertTrue(expr.evaluate(_accepts("GPL-2.0-only WITH Classpath-exception-2.0")))
        self.assertFalse(expr.evaluate(_accepts("GPL-2.0-only")))

    def test_license_ref_and_or_later(self) -> None:
        expr = parse_expression("LicenseRef-Custom AND GPL-2.0+")
        self.assertEqual(expr, And((License("LicenseRef-Custom"), License("GPL-2.0+"))))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT && Apache-2.0", "MIT / Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR MIT")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual(report.decisions[1].selected, ("BSD-3-Clause",))

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_inventory([Component("ok", "MIT"), Component("bad", "MIT AND AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        denied = report.by_decision(DENY)
        self.assertEqual([d.component.name for d in denied], ["bad"])
        self.assertIn("AGPL-3.0-only is denylisted", denied[0].reason)

    def test_unlisted_license_is_denied(self) -> None:
        decision = evaluate_inventory([Component("x", "WTFPL")], POLICY).decisions[0]
        self.assertEqual(decision.decision, DENY)
        self.assertIn("not on the allowlist", decision.reason)

    def test_or_picks_best_alternative(self) -> None:
        decision = evaluate_inventory([Component("dual", "AGPL-3.0-only OR GPL-2.0-only OR MIT")], POLICY).decisions[0]
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.selected, ("MIT",))

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([Component("lib", "LGPL-2.1-only", "1.0"), Component("ok", "MIT")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(report.decisions[0].decision, REVIEW)
        self.assertIn("requires copyleft review", report.decisions[0].reason)

    def test_with_exception_term_overrides_base_license(self) -> None:
        decisions = evaluate_inventory(
            [
                Component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0"),
                Component("other", "GPL-2.0-only WITH Autoconf-exception-2.0"),
            ],
            POLICY,
        ).decisions
        self.assertEqual(decisions[0].decision, ALLOW)
        self.assertEqual(decisions[1].decision, REVIEW)

    def test_policy_matches_case_insensitively(self) -> None:
        decision = evaluate_inventory([Component("x", "mit")], POLICY).decisions[0]
        self.assertEqual(decision.decision, ALLOW)

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory([Component("broken", "MIT OR"), Component("weird", "MIT XOR BSD-3-Clause")], POLICY)
        self.assertEqual(report.status, DENY)
        for decision in report.decisions:
            self.assertEqual(decision.decision, DENY)
            self.assertTrue(decision.reason.startswith("invalid license expression"))
            self.assertEqual(decision.selected, ())

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
