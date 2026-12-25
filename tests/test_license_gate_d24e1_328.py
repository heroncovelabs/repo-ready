import unittest

from repo_ready.license_gate_d24e1_328 import (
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
    allowlist=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denylist=frozenset({"SSPL-1.0", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


def _decision(expression: str) -> str:
    return evaluate_expression(expression, POLICY).decision


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))
        self.assertEqual(parse_expression("  GPL-2.0+ "), LicenseTerm("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression(
                        (
                            LicenseTerm("BSD-3-Clause"),
                            AndExpression((LicenseTerm("ISC"), LicenseTerm("Zlib"))),
                        )
                    ),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )
        self.assertEqual(
            str(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0")),
            "GPL-2.0-only WITH Classpath-exception-2.0",
        )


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
            "(MIT) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(_decision("MIT"), "allow")
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("GPL-3.0-only"), "review")
        self.assertEqual(_decision("SSPL-1.0"), "deny")

    def test_unlisted_license_fails_closed(self) -> None:
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertEqual(result.reason, "WTFPL is not on the allowlist")

    def test_or_picks_least_restrictive_and_picks_most_restrictive(self) -> None:
        self.assertEqual(_decision("SSPL-1.0 OR MIT"), "allow")
        self.assertEqual(_decision("SSPL-1.0 AND MIT"), "deny")
        self.assertEqual(_decision("GPL-3.0-only AND MIT"), "review")

    def test_nested_precedence(self) -> None:
        # AND binds tighter: MIT OR (SSPL-1.0 AND Apache-2.0) -> allow.
        self.assertEqual(_decision("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        # Parentheses regroup: (MIT OR SSPL-1.0) AND SSPL-1.0 -> deny.
        self.assertEqual(_decision("(MIT OR SSPL-1.0) AND SSPL-1.0"), "deny")
        self.assertEqual(
            _decision("(GPL-3.0-only OR (SSPL-1.0 AND MIT)) AND (Apache-2.0 OR AGPL-3.0-only)"),
            "review",
        )

    def test_with_exception_lookup(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.decision, "allow")
        self.assertEqual(result.reason, "GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted")
        # An exception the policy does not name falls back to the bare license.
        self.assertEqual(_decision("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")
        self.assertEqual(_decision("SSPL-1.0 WITH Classpath-exception-2.0"), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")

    def test_reason_comes_from_deciding_operand(self) -> None:
        result = evaluate_expression("MIT AND GPL-3.0-only", POLICY)
        self.assertEqual(result.reason, "GPL-3.0-only requires copyleft review")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0"),
                {"name": "click", "license": "BSD-3-Clause"},
                Component("dual", "MIT OR SSPL-1.0"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow", "allow"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [Component("ok", "MIT"), Component("readline", "GPL-3.0-only")], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.by_decision("review")], ["readline"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("readline", "GPL-3.0-only"),
                Component("mongo", "SSPL-1.0"),
                Component("broken", "MIT XOR Apache-2.0"),
                Component("bare", None),
                {"name": "blank", "license": "  "},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.name: (d.decision, d.reason) for d in report.decisions}
        self.assertEqual(decisions["ok"], ("allow", "MIT is allowlisted"))
        self.assertEqual(decisions["readline"], ("review", "GPL-3.0-only requires copyleft review"))
        self.assertEqual(decisions["mongo"], ("deny", "SSPL-1.0 is denylisted"))
        self.assertEqual(decisions["broken"][0], "deny")
        self.assertIn("invalid license expression", decisions["broken"][1])
        self.assertEqual(decisions["bare"], ("deny", "no license declared"))
        self.assertEqual(decisions["blank"], ("deny", "no license declared"))

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
