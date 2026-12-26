import unittest

from repo_ready.license_gate_d26o7b_022 import (
    AndExpression,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    OrExpression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression((License("MIT"), AndExpression((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        expression = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            expression,
            AndExpression(
                (
                    OrExpression((License("MIT"), License("Apache-2.0"))),
                    OrExpression((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )
        self.assertEqual(str(expression), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            OrExpression((License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_plus_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            AndExpression((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT & Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH Foo WITH Bar",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestPolicyEvaluation(unittest.TestCase):
    def test_or_picks_most_lenient_option(self) -> None:
        verdict, licenses = POLICY.evaluate(parse_expression("GPL-2.0-only OR MIT"))
        self.assertEqual(verdict, "allow")
        self.assertEqual(licenses, (License("MIT"),))

    def test_and_takes_strictest_operand(self) -> None:
        verdict, _ = POLICY.evaluate(parse_expression("MIT AND MPL-2.0"))
        self.assertEqual(verdict, "review")

    def test_precedence_changes_verdict(self) -> None:
        self.assertEqual(POLICY.evaluate(parse_expression("MIT OR MIT AND AGPL-3.0-only"))[0], "allow")
        self.assertEqual(POLICY.evaluate(parse_expression("(MIT OR MIT) AND AGPL-3.0-only"))[0], "deny")

    def test_exception_listed_in_full_overrides_base_license(self) -> None:
        self.assertEqual(POLICY.verdict_for(License("GPL-2.0-only", "Classpath-exception-2.0")), "allow")
        self.assertEqual(POLICY.verdict_for(License("GPL-2.0-only", "Other-exception")), "deny")

    def test_unlisted_license_is_denied_and_matching_ignores_case(self) -> None:
        self.assertEqual(POLICY.verdict_for(License("Unlisted-1.0")), "deny")
        self.assertEqual(POLICY.verdict_for(License("mit")), "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(policy.verdict_for(License("MIT")), "deny")


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR MIT")], POLICY
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([decision.verdict for decision in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[1].reason, "allowed: BSD-3-Clause")

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([Component("mit-lib", "MIT"), Component("chardet", "LGPL-2.1-only")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[1].reason, "copyleft review required: LGPL-2.1-only")

    def test_denied_component_fails(self) -> None:
        report = evaluate_inventory(
            [Component("ok", "MIT"), Component("bad", "MIT AND AGPL-3.0-only"), Component("lgpl", "LGPL-2.1-only")],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        bad = report.decisions[1]
        self.assertEqual(bad.name, "bad")
        self.assertEqual(bad.verdict, "deny")
        self.assertEqual(bad.licenses, ("MIT", "AGPL-3.0-only"))
        self.assertIn("AGPL-3.0-only", bad.reason)
        self.assertNotIn("MIT", bad.reason)

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory([Component("weird", "MIT XOR Apache-2.0")], POLICY)
        decision = report.decisions[0]
        self.assertEqual(decision.verdict, "deny")
        self.assertEqual(decision.licenses, ())
        self.assertTrue(decision.reason.startswith("malformed license expression:"))
        self.assertEqual(report.status, "fail")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
