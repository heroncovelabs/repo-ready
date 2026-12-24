import unittest

from repo_ready.license_gate_d24e1_064 import (
    And,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(LicenseTerm("MIT"), And(LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or(And(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")), LicenseTerm("BSD-3-Clause")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(
                Or(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                Or(LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC")),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme"),
            And(LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-acme")),
        )

    def test_syntax_errors(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
            "MIT Apache-2.0",
            "MIT & Apache-2.0",
        ]
        for expression in malformed:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "(MIT NOT BSD-3-Clause)"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("mit", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY)[0], "review")
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY)[0], "deny")

    def test_unknown_license_is_denied(self) -> None:
        decision, reasons = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision, "deny")
        self.assertEqual(reasons, ("WTFPL is not in the allowlist",))

    def test_or_picks_most_lenient(self) -> None:
        decision, reasons = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(decision, "allow")
        self.assertEqual(reasons, ("MIT is allowlisted",))

    def test_and_picks_strictest(self) -> None:
        decision, reasons = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertEqual(decision, "review")
        self.assertEqual(reasons, ("GPL-2.0-only requires copyleft review",))

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND Apache-2.0", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only OR WTFPL", POLICY)[0], "deny")
        self.assertEqual(
            evaluate_expression("MIT AND (AGPL-3.0-only OR GPL-2.0-only)", POLICY)[0], "review"
        )

    def test_with_exception_listed_explicitly(self) -> None:
        decision, reasons = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(decision, "allow")
        self.assertEqual(reasons, ("GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)[0], "review"
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY)[0], "deny"
        )

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause"},
                Component("dual", "1.0", "AGPL-3.0-only OR MIT"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.decision for item in report.decisions], ["allow"] * 3)
        self.assertEqual(report.decisions[1].component, Component("click", "8.1.7", "BSD-3-Clause"))

    def test_review_inventory(self) -> None:
        report = evaluate_inventory(
            [Component("ok", "1", "MIT"), Component("gpl", "1", "LGPL-2.1-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual([item.component.name for item in report.by_decision("review")], ["gpl"])

    def test_failing_inventory_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1", "MIT"),
                Component("gpl", "1", "GPL-2.0-only"),
                Component("agpl", "1", "AGPL-3.0-only"),
                Component("broken", "1", "MIT XOR Apache-2.0"),
                Component("missing", "1", ""),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        decisions = {item.component.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["gpl"].decision, "review")
        self.assertEqual(decisions["agpl"].reasons, ("AGPL-3.0-only is denylisted",))
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("invalid license expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].reasons, ("no license declared",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
