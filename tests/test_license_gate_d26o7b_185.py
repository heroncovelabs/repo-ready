import unittest

from repo_ready.license_gate_d26o7b_185 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("GPL-2.0-only"))),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            AndExpression((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0+"))

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
            "MIT / Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text), self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                parse_expression(text)


class TestEvaluateExpression(unittest.TestCase):
    def decide(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)[0]

    def test_single_terms(self) -> None:
        self.assertEqual(self.decide("MIT"), "allow")
        self.assertEqual(self.decide("mit"), "allow")
        self.assertEqual(self.decide("GPL-2.0-only"), "review")
        self.assertEqual(self.decide("AGPL-3.0-only"), "deny")

    def test_unknown_license_denied(self) -> None:
        decision, reason = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, "deny")
        self.assertIn("not on the allowlist", reason)

    def test_or_picks_most_favourable(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(self.decide("AGPL-3.0-only OR GPL-2.0-only"), "review")

    def test_and_picks_least_favourable(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(self.decide("MIT AND SSPL-1.0"), "deny")

    def test_nested_precedence(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(self.decide("(SSPL-1.0 OR (GPL-2.0-only AND MIT)) AND Apache-2.0"), "review")

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression(LicenseTerm("MIT"), policy)[0], "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR GPL-2.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])

    def test_policy_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-or-later"),
                Component("banned", "MIT AND AGPL-3.0-only"),
                Component("broken", "MIT OR"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(item.name, item.decision) for item in report.decisions],
            [("ok", "allow"), ("copyleft", "review"), ("banned", "deny"), ("broken", "deny")],
        )
        self.assertIn("copyleft review", report.decisions[1].reason)
        self.assertIn("AGPL-3.0-only is on the denylist", report.decisions[2].reason)
        self.assertIn("malformed license expression", report.decisions[3].reason)
        self.assertEqual([item.name for item in report.by_decision("deny")], ["banned", "broken"])

    def test_review_alone_fails_gate(self) -> None:
        report = evaluate_inventory([Component("lib", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
