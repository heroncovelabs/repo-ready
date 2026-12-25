import unittest

from repo_ready.license_gate_d25o2_173 import (
    And,
    Component,
    Decision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later"}),
    allowed_exceptions=frozenset({"Classpath-exception-2.0"}),
)


def _accepts(*identifiers: str):
    return lambda term: term.identifier in identifiers and term.exception is None


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (GPL-2.0-only)))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("GPL-2.0-only"))),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-x:LicenseRef-acme AND GPL-2.0+"),
            And((License("DocumentRef-x:LicenseRef-acme"), License("GPL-2.0+"))),
        )


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        accepted = _accepts("MIT")
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND BSD-3-Clause", accepted))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", accepted))

    def test_with_exception_is_part_of_the_term(self) -> None:
        self.assertFalse(evaluate_expression("MIT WITH LLVM-exception", _accepts("MIT")))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT OR BSD-3-Clause) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
            "MIT and Apache-2.0",
            "MIT Apache-2.0",
            "MIT AND and",
            "(" * 100 + "MIT" + ")" * 100,
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operator_is_named(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_too_many_alternatives_fail_closed(self) -> None:
        expression = " AND ".join(["(MIT OR Apache-2.0)"] * 10)
        decision = evaluate_component(Component("big", "1", expression), POLICY)
        self.assertIs(decision.decision, Decision.DENY)

    def test_wide_and_is_rejected_before_expansion(self) -> None:
        wide = "(" + " OR ".join(f"L{i}" for i in range(100)) + ")"
        decision = evaluate_component(Component("wide", "1", " AND ".join([wide] * 4)), POLICY)
        self.assertIs(decision.decision, Decision.DENY)
        self.assertIn("too many alternatives", decision.reasons[0])


class TestPolicyGate(unittest.TestCase):
    def _decide(self, expression: str):
        return evaluate_component(Component("pkg", "1.0", expression), POLICY)

    def test_allowlisted_license_is_allowed(self) -> None:
        result = self._decide("mit")
        self.assertIs(result.decision, Decision.ALLOW)
        self.assertEqual(result.reasons, ("mit is allowlisted",))

    def test_denylisted_license_is_denied(self) -> None:
        self.assertIs(self._decide("AGPL-3.0-only").decision, Decision.DENY)

    def test_unlisted_license_is_denied(self) -> None:
        result = self._decide("WTFPL")
        self.assertIs(result.decision, Decision.DENY)
        self.assertIn("not on the allowlist", result.reasons[0])

    def test_or_picks_most_permissive_choice(self) -> None:
        self.assertIs(self._decide("SSPL-1.0 OR MIT").decision, Decision.ALLOW)
        self.assertIs(self._decide("SSPL-1.0 OR GPL-2.0-only").decision, Decision.REVIEW)

    def test_and_requires_every_term(self) -> None:
        self.assertIs(self._decide("MIT AND SSPL-1.0").decision, Decision.DENY)
        self.assertIs(self._decide("MIT AND LGPL-2.1-or-later").decision, Decision.REVIEW)

    def test_nested_precedence_under_policy(self) -> None:
        self.assertIs(self._decide("MIT AND SSPL-1.0 OR Apache-2.0").decision, Decision.ALLOW)
        self.assertIs(self._decide("MIT AND (SSPL-1.0 OR AGPL-3.0-only)").decision, Decision.DENY)

    def test_with_exception_policy(self) -> None:
        self.assertIs(
            self._decide("GPL-2.0-only WITH Classpath-exception-2.0").decision, Decision.REVIEW
        )
        result = self._decide("MIT WITH Unknown-exception")
        self.assertIs(result.decision, Decision.DENY)
        self.assertEqual(result.reasons, ("exception Unknown-exception is not allowed",))

    def test_malformed_expression_is_denied(self) -> None:
        result = self._decide("MIT XOR Apache-2.0")
        self.assertIs(result.decision, Decision.DENY)
        self.assertIn("invalid license expression", result.reasons[0])

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MIT"), Component("b", "2", "Apache-2.0 OR GPL-2.0-only")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [Decision.ALLOW, Decision.ALLOW])

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        components = [
            Component("ok", "1", "BSD-3-Clause"),
            Component("copyleft", "2", "GPL-2.0-only"),
            Component("bad", "3", "SSPL-1.0"),
            Component("broken", "4", "MIT AND (Apache-2.0"),
        ]
        report = evaluate_inventory(components, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.component.name, d.decision) for d in report.decisions],
            [
                ("ok", Decision.ALLOW),
                ("copyleft", Decision.REVIEW),
                ("bad", Decision.DENY),
                ("broken", Decision.DENY),
            ],
        )
        self.assertEqual([d.component.name for d in report.by_decision(Decision.DENY)], ["bad", "broken"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
