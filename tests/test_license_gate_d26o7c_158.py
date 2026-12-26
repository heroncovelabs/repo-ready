import unittest

from repo_ready.license_gate_d26o7c_158 import (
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
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY).decision


class TestParse(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression(
                        (LicenseTerm("BSD-3-Clause"), AndExpression((LicenseTerm("ISC"), LicenseTerm("Zlib"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            OrExpression((LicenseTerm("GPL-2.0-or-later", "Bison-exception-2.2"), LicenseTerm("MIT"))),
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ or mit"),
            OrExpression((LicenseTerm("GPL-2.0+"), LicenseTerm("mit"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(fragment, str(context.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty expression")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "unbalanced '('")
        self.assert_rejected("MIT OR Apache-2.0)", "unexpected ')'")
        self.assert_rejected("()", "expected a license identifier but found ')'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "expected a license identifier but expression ended")
        self.assert_rejected("OR MIT", "expected a license identifier but found 'OR'")

    def test_misplaced_with(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "expected an exception identifier")
        self.assert_rejected("(GPL-2.0-only) WITH Classpath-exception-2.0", "unexpected 'WITH'")
        self.assert_rejected("MIT WITH (Classpath-exception-2.0)", "expected an exception identifier")

    def test_error_is_a_value_error_with_position(self) -> None:
        with self.assertRaises(ValueError) as context:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(context.exception.position, 4)


class TestEvaluate(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("mit"), "allow")
        self.assertEqual(decide("GPL-3.0-or-later"), "review")
        self.assertEqual(decide("SSPL-1.0"), "deny")
        self.assertEqual(decide("WTFPL"), "deny")

    def test_or_picks_most_permissive_and_and_picks_strictest(self) -> None:
        self.assertEqual(decide("SSPL-1.0 OR MIT"), "allow")
        self.assertEqual(decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(decide("MIT AND SSPL-1.0 OR Apache-2.0"), "allow")
        self.assertEqual(decide("MIT AND (SSPL-1.0 OR Apache-2.0)"), "allow")
        self.assertEqual(decide("SSPL-1.0 AND (MIT OR Apache-2.0)"), "deny")

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(decide("GPL-2.0-only WITH LLVM-exception"), "review")
        self.assertEqual(decide("SSPL-1.0 WITH LLVM-exception"), "deny")

    def test_reasons(self) -> None:
        verdict = evaluate_expression(parse_expression("MIT AND (SSPL-1.0 AND WTFPL)"), POLICY)
        self.assertEqual(verdict.reasons, ("SSPL-1.0: denylisted", "WTFPL: not in allowlist"))


class TestInventory(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "2.32.0", "Apache-2.0"), Component("six", "1.16.0", "MIT OR GPL-3.0-or-later")],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[1].reasons, ("MIT: allowlisted",))

    def test_review_inventory(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MIT"), Component("chardet", "5.0", "LGPL-2.1-only")], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[1].reasons, ("LGPL-2.1-only: copyleft review required",))

    def test_failing_inventory_is_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1", "MIT"),
                Component("db", "2", "SSPL-1.0"),
                Component("broken", "3", "MIT XOR Apache-2.0"),
                Component("unlicensed", "4", None),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual([item.decision for item in report.decisions], ["allow", "deny", "deny", "deny"])
        self.assertIn("invalid license expression: unknown operator 'XOR'", report.decisions[2].reasons[0])
        self.assertEqual(report.decisions[3].reasons, ("missing license expression",))

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
