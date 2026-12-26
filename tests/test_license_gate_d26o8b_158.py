import unittest

from repo_ready.license_gate_d26o8b_158 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0)))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("MPL-2.0")),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_operators_chain_left_associatively(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 AND ISC"),
            And(And(License("MIT"), License("Apache-2.0")), License("ISC")),
        )

    def test_syntax_errors(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT & Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operator_is_named(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")


class TestEvaluation(unittest.TestCase):
    def test_or_picks_least_restrictive_option(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only OR MIT", POLICY)[0], ALLOW)

    def test_and_picks_most_restrictive_operand(self) -> None:
        decision, reasons = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(decision, REVIEW)
        self.assertEqual(reasons, ("MPL-2.0 requires copyleft review",))

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MPL-2.0", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY)[0], REVIEW)
        nested = "(Apache-2.0 AND (AGPL-3.0-only OR LGPL-2.1-only)) OR GPL-2.0-only"
        self.assertEqual(evaluate_expression(nested, POLICY)[0], REVIEW)

    def test_with_exception_allowed_in_full_form(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY)[0], DENY)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0], ALLOW
        )

    def test_with_unlisted_exception_falls_back_to_base_license(self) -> None:
        decision, reasons = evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("GPL-2.0-only is on the denylist",))

    def test_unlisted_license_is_denied(self) -> None:
        decision, reasons = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("WTFPL is not on the allowlist",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY)[0], ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy)[0], DENY)


class TestInventoryGate(unittest.TestCase):
    def test_policy_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause OR GPL-2.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, ALLOW)

    def test_policy_fails_with_per_component_decisions(self) -> None:
        components = [
            Component("ok", "1.0", "MIT"),
            Component("weak", "2.0", "MPL-2.0"),
            Component("strong", "3.0", "AGPL-3.0-only"),
            Component("broken", "4.0", "MIT OR"),
            Component("missing", "5.0", None),
        ]
        report = evaluate_inventory(components, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, DENY)
        self.assertEqual(
            [(item.component.name, item.decision) for item in report.decisions],
            [("ok", ALLOW), ("weak", REVIEW), ("strong", DENY), ("broken", DENY), ("missing", DENY)],
        )
        self.assertEqual([item.component.name for item in report.by_decision(REVIEW)], ["weak"])
        self.assertTrue(report.decisions[3].reasons[0].startswith("malformed license expression"))
        self.assertEqual(report.decisions[4].reasons, ("no license declared",))

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("lib", "1.0", "LGPL-2.1-only")], POLICY)
        self.assertEqual(report.decision, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
