import unittest

from repo_ready.license_gate_d27o9b_185 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"],
)


def _decision(expression: str) -> str:
    return evaluate(parse_expression(expression), POLICY)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-3.0-only))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("GPL-3.0-only"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_syntax_errors(self) -> None:
        cases = (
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
        )
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT | BSD"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(_decision("MIT OR AGPL-3.0-only"), "allow")
        self.assertEqual(_decision("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(_decision("MIT AND AGPL-3.0-only"), "deny")

    def test_nested_precedence(self) -> None:
        # AND binds tighter: MIT OR (AGPL AND Apache) -> allow.
        self.assertEqual(_decision("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        # Parentheses force (MIT OR AGPL) AND SSPL -> deny.
        self.assertEqual(_decision("(MIT OR AGPL-3.0-only) AND SSPL-1.0"), "deny")
        self.assertEqual(_decision("(GPL-3.0-only OR (MIT AND SSPL-1.0)) AND Apache-2.0"), "review")

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(_decision("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decision("GPL-2.0-only"), "review")
        # An unlisted exception falls back to the bare license.
        self.assertEqual(_decision("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")
        self.assertEqual(_decision("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_unlisted_license_fails_closed(self) -> None:
        decision, reasons = evaluate(parse_expression("Made-Up-1.0"), POLICY)
        self.assertEqual(decision, "deny")
        self.assertEqual(reasons, ["Made-Up-1.0 is not on any policy list"])

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("gpl-2.0-only WITH classpath-exception-2.0"), "allow")

    def test_deny_wins_over_allow(self) -> None:
        policy = LicensePolicy(allow=["MIT"], deny=["MIT"])
        self.assertEqual(evaluate(LicenseTerm("MIT"), policy)[0], "deny")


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
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow"] * 3)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        components = [
            Component("ok", "1.0", "MIT"),
            Component("copyleft", "2.0", "LGPL-2.1-only"),
            Component("blocked", "3.0", "AGPL-3.0-only"),
            Component("broken", "4.0", "MIT XOR Apache-2.0"),
        ]
        report = evaluate_inventory(components, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        self.assertEqual(
            [(d.component.name, d.decision) for d in report.decisions],
            [("ok", "allow"), ("copyleft", "review"), ("blocked", "deny"), ("broken", "deny")],
        )
        self.assertEqual(report.decisions[1].reasons, ("LGPL-2.1-only requires copyleft review",))
        self.assertEqual(report.decisions[2].reasons, ("AGPL-3.0-only is denylisted",))
        self.assertTrue(report.decisions[3].reasons[0].startswith("invalid license expression:"))

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("gpl", "1.0", "GPL-3.0-only")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_reasons_follow_the_deciding_operands(self) -> None:
        decision = evaluate_component(
            Component("mixed", "1.0", "GPL-3.0-only AND (MIT OR SSPL-1.0)"), POLICY
        )
        self.assertEqual(decision.decision, "review")
        self.assertEqual(decision.reasons, ("GPL-3.0-only requires copyleft review",))


if __name__ == "__main__":
    unittest.main()
