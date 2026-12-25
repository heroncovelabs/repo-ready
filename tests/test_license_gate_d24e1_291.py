import unittest

from repo_ready.license_gate_d24e1_291 import (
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

POLICY = LicensePolicy.from_lists(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause"],
    denied=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-only"],
    allowed_exceptions=["Classpath-exception-2.0"],
)


def _decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(LicenseTerm("MIT"), AndExpression(LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only AND ISC))"),
            AndExpression(
                OrExpression(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                OrExpression(
                    LicenseTerm("BSD-3-Clause"),
                    AndExpression(LicenseTerm("GPL-2.0-only"), LicenseTerm("ISC")),
                ),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            AndExpression(LicenseTerm("LicenseRef-acme"), LicenseTerm("GPL-2.0+")),
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(_decide("MIT"), "allow")
        self.assertEqual(_decide("mit"), "allow")
        self.assertEqual(_decide("GPL-2.0-only"), "review")
        self.assertEqual(_decide("AGPL-3.0-only"), "deny")
        self.assertEqual(_decide("WTFPL"), "deny")

    def test_and_takes_most_restrictive(self) -> None:
        self.assertEqual(_decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(_decide("MIT AND SSPL-1.0"), "deny")

    def test_or_takes_least_restrictive(self) -> None:
        self.assertEqual(_decide("SSPL-1.0 OR GPL-2.0-only"), "review")
        self.assertEqual(_decide("SSPL-1.0 OR MIT"), "allow")

    def test_precedence_changes_decision(self) -> None:
        self.assertEqual(_decide("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        self.assertEqual(_decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decide("SSPL-1.0 AND (MIT OR Apache-2.0)"), "deny")

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decide("GPL-2.0-only WITH LLVM-exception"), "review")
        self.assertEqual(_decide("Apache-2.0 WITH LLVM-exception"), "review")
        self.assertEqual(_decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0", "2.32.0"),
                Component("click", "BSD-3-Clause"),
                Component("jdk-lib", "GPL-2.0-only WITH Classpath-exception-2.0"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, "allow")
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow", "allow"])
        self.assertEqual(report.decisions[0].version, "2.32.0")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("denied", "SSPL-1.0"),
                Component("broken", "MIT XOR Apache-2.0"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, "deny")
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertIn("copyleft review", decisions["copyleft"].reason)
        self.assertEqual(decisions["denied"].decision, "deny")
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("malformed license expression", decisions["broken"].reason)
        self.assertIn("XOR", decisions["broken"].reason)

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("gpl", "GPL-2.0-only")], POLICY)
        self.assertEqual(report.decision, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
