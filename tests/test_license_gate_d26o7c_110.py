import unittest

from repo_ready.license_gate_d26o7c_110 import (
    And,
    Component,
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
    denylist=frozenset({"SSPL-1.0", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-3.0-only", "LGPL-2.1-only"}),
    accepted_exceptions=frozenset({"LLVM-exception"}),
)


def _decision(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(parse_expression(expression), policy)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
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
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 WITH LLVM-exception OR MIT"),
            Or(License("Apache-2.0", "LLVM-exception"), License("MIT")),
        )

    def test_license_refs_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Internal AND GPL-2.0+"),
            And(License("LicenseRef-Internal"), License("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT OR Apache-2.0) WITH LLVM-exception",
            "MIT WITH AND",
            "MIT & Apache-2.0",
            "GPL+2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_licenses(self) -> None:
        self.assertEqual(_decision("MIT"), "allow")
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("GPL-3.0-only"), "review")
        self.assertEqual(_decision("SSPL-1.0"), "deny")
        self.assertEqual(_decision("Unknown-1.0"), "deny")

    def test_or_picks_most_lenient_and_picks_strictest(self) -> None:
        self.assertEqual(_decision("SSPL-1.0 OR MIT"), "allow")
        self.assertEqual(_decision("SSPL-1.0 AND MIT"), "deny")
        self.assertEqual(_decision("GPL-3.0-only AND MIT"), "review")

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(_decision("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(_decision("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("(GPL-3.0-only OR SSPL-1.0) AND (MIT OR ISC)"), "review")

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decision("Apache-2.0 WITH LLVM-exception"), "allow")
        decision, reason = evaluate_expression(
            parse_expression("Apache-2.0 WITH Custom-exception"), POLICY
        )
        self.assertEqual(decision, "deny")
        self.assertIn("Custom-exception is not accepted", reason)

    def test_full_with_entry_is_more_specific(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            copyleft_review=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(_decision("GPL-2.0-only WITH Classpath-exception-2.0", policy), "allow")
        self.assertEqual(_decision("GPL-2.0-only", policy), "review")

    def test_and_reason_lists_all_strictest_terms(self) -> None:
        _, reason = evaluate_expression(parse_expression("SSPL-1.0 AND AGPL-3.0-only"), POLICY)
        self.assertEqual(reason, "SSPL-1.0 is denylisted; AGPL-3.0-only is denylisted")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause"),
                Component("dual", "1.0", "MIT OR GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow"] * 3)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "2.0", "LGPL-2.1-only"),
                Component("banned", "3.0", "SSPL-1.0"),
                Component("broken", "4.0", "MIT OR"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("ok", "allow"), ("copyleft", "review"), ("banned", "deny"), ("broken", "deny")],
        )
        self.assertIn("malformed license expression", report.decisions[3].reason)

    def test_review_status_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("gpl", "1.0", "GPL-3.0-only")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertIn("requires review", report.decisions[0].reason)

    def test_missing_license_is_denied(self) -> None:
        decision = evaluate_component(Component("anon", "0.1", ""), POLICY)
        self.assertEqual(decision.decision, "deny")
        self.assertEqual(decision.expression, "")


if __name__ == "__main__":
    unittest.main()
