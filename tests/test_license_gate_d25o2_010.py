import unittest

from repo_ready.license_gate_d25o2_010 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or(And(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(Or(License("MIT"), License("Apache-2.0")), Or(License("BSD-3-Clause"), License("ISC"))),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            And(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme OR GPL-2.0+"),
            Or(License("LicenseRef-acme"), License("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in [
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
            "MIT WITH A WITH B",
            "MIT AND AND ISC",
        ]:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ["MIT and ISC", "MIT XOR ISC", "MIT & ISC", "MIT | ISC", "MIT, ISC"]:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestSatisfies(unittest.TestCase):
    def test_nested_and_or(self) -> None:
        expression = "MIT AND (Apache-2.0 OR GPL-3.0-only)"
        self.assertTrue(satisfies(expression, {"MIT", "Apache-2.0"}))
        self.assertTrue(satisfies(expression, {"mit", "gpl-3.0-only"}))
        self.assertFalse(satisfies(expression, {"Apache-2.0", "GPL-3.0-only"}))
        self.assertFalse(satisfies(expression, {"MIT"}))

    def test_precedence_changes_outcome(self) -> None:
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND ISC", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND ISC", {"MIT"}))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"GPL-2.0-only  WITH  Classpath-exception-2.0"}))
        self.assertFalse(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies("GPL-2.0-only", {"GPL-2.0-only WITH Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def test_allowlisted_component_passes(self) -> None:
        decision = evaluate_component(Component("left-pad", "1.0.0", "MIT"), POLICY)
        self.assertEqual(decision.verdict, ALLOW)
        self.assertEqual(decision.licenses, ("MIT",))
        self.assertEqual(decision.reasons, ("MIT is allowlisted",))

    def test_or_picks_best_option(self) -> None:
        decision = evaluate_component(Component("dual", "2.0", "AGPL-3.0-only OR (MPL-2.0 OR Apache-2.0)"), POLICY)
        self.assertEqual(decision.verdict, ALLOW)
        self.assertEqual(decision.licenses, ("Apache-2.0",))

    def test_and_imposes_worst_term(self) -> None:
        decision = evaluate_component(Component("mixed", "1.0", "MIT AND (LGPL-2.1-only OR SSPL-1.0)"), POLICY)
        self.assertEqual(decision.verdict, REVIEW)
        self.assertEqual(decision.licenses, ("MIT", "LGPL-2.1-only"))

    def test_with_exception_is_judged_as_a_term(self) -> None:
        exempt = evaluate_component(Component("jdk", "1", "GPL-2.0-only WITH Classpath-exception-2.0"), POLICY)
        self.assertEqual(exempt.verdict, ALLOW)
        other = evaluate_component(Component("gcc", "1", "GPL-2.0-only WITH GCC-exception-3.1"), POLICY)
        self.assertEqual(other.verdict, REVIEW)
        self.assertEqual(other.licenses, ("GPL-2.0-only WITH GCC-exception-3.1",))

    def test_denylist_and_unknown_fail(self) -> None:
        denied = evaluate_component(Component("db", "7", "SSPL-1.0"), POLICY)
        self.assertEqual(denied.verdict, DENY)
        self.assertEqual(denied.reasons, ("SSPL-1.0 is denylisted",))
        unknown = evaluate_component(Component("odd", "0.1", "WTFPL"), POLICY)
        self.assertEqual(unknown.verdict, DENY)
        self.assertEqual(unknown.reasons, ("WTFPL is not on any policy list",))

    def test_malformed_expression_fails_closed(self) -> None:
        decision = evaluate_component(Component("broken", "1", "MIT and ISC"), POLICY)
        self.assertEqual(decision.verdict, DENY)
        self.assertEqual(decision.licenses, ())
        self.assertTrue(decision.reasons[0].startswith("malformed license expression"))

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MIT"), Component("b", "2", "apache-2.0 OR GPL-2.0-only")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)

    def test_inventory_review_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("a", "1", "MIT"), Component("b", "2", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_inventory_fails_on_denied_component(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MPL-2.0"), Component("b", "2", "AGPL-3.0-only"), Component("c", "3", "MIT")],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual([d.verdict for d in report.decisions], [REVIEW, DENY, ALLOW])
        self.assertEqual([d.component.name for d in report.decisions], ["a", "b", "c"])

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(evaluate_component(Component("x", "1", "MIT"), policy).verdict, DENY)

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)


if __name__ == "__main__":
    unittest.main()
