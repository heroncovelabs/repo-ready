import unittest

from repo_ready.license_gate_d27n2_084 import (
    Conjunction,
    Disjunction,
    License,
    LicensePolicy,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"SSPL-1.0", "AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
    allowed_exceptions={"LLVM-exception"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("  GPL-2.0+ "), License("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception(self) -> None:
        node = parse_expression("Apache-2.0 WITH LLVM-exception OR MIT")
        self.assertEqual(node, Disjunction((License("Apache-2.0", "LLVM-exception"), License("MIT"))))
        self.assertEqual(str(node.operands[0]), "Apache-2.0 WITH LLVM-exception")


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, fragment: str) -> None:
        with self.assertRaises(SpdxSyntaxError) as caught:
            parse_expression(expression)
        self.assertIn(fragment, str(caught.exception))

    def test_malformed_expressions(self) -> None:
        self.assert_rejected("", "empty expression")
        self.assert_rejected("MIT AND", "expected a license identifier but the expression ended")
        self.assert_rejected("OR MIT", "expected a license identifier but found 'OR'")
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')' but the expression ended")
        self.assert_rejected("MIT)", "expected an operator but found ')'")
        self.assert_rejected("MIT WITH", "expected an exception identifier")
        self.assert_rejected("(MIT) WITH LLVM-exception", "expected an operator but found 'WITH'")
        self.assert_rejected("MIT & Apache-2.0", "invalid character '&'")
        self.assert_rejected("GPL+2.0", "invalid license identifier")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("(MIT NOT Apache-2.0)", "unknown operator 'NOT'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(SpdxSyntaxError) as caught:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)

    def test_excessive_nesting_is_rejected(self) -> None:
        self.assert_rejected("(" * 100 + "MIT" + ")" * 100, "nested deeper")


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), ("allow", "mit is allowlisted"))
        self.assertEqual(evaluate_expression("GPL-3.0-only", POLICY)[0], "review")
        self.assertEqual(evaluate_expression("SSPL-1.0", POLICY)[0], "deny")
        self.assertEqual(evaluate_expression("WTFPL", POLICY), ("deny", "WTFPL is not allowlisted"))

    def test_or_picks_most_lenient_and_picks_strictest(self) -> None:
        self.assertEqual(evaluate_expression("SSPL-1.0 OR MIT", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0-only", POLICY)[0], "review")
        self.assertEqual(
            evaluate_expression("MIT AND SSPL-1.0 AND AGPL-3.0-only", POLICY),
            ("deny", "SSPL-1.0 is denylisted; AGPL-3.0-only is denylisted"),
        )

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND GPL-3.0-only", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND GPL-3.0-only", POLICY)[0], "review")
        self.assertEqual(evaluate_expression("(MIT AND (SSPL-1.0 OR WTFPL)) OR LGPL-2.1-only", POLICY)[0], "review")

    def test_with_exceptions(self) -> None:
        self.assertEqual(evaluate_expression("Apache-2.0 WITH LLVM-exception", POLICY)[0], "allow")
        self.assertEqual(
            evaluate_expression("MIT WITH Custom-exception", POLICY),
            ("deny", "exception Custom-exception is not allowed"),
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY),
            ("allow", "GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted"),
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH LLVM-exception", POLICY)[0], "review")

    def test_syntax_error_propagates(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "requests", "license": "Apache-2.0"}, {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-only"}],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)

    def test_copyleft_review(self) -> None:
        report = evaluate_inventory([{"name": "readline", "license": "GPL-3.0-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reason, "GPL-3.0-only requires copyleft review")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "mongo", "license": "SSPL-1.0"},
                {"name": "gpl", "license": "GPL-2.0-only"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "license": ""},
            ],
            POLICY,
        )
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions, {"ok": "allow", "mongo": "deny", "gpl": "review", "broken": "deny", "missing": "deny"}
        )
        reasons = {d.name: d.reason for d in report.decisions}
        self.assertIn("malformed license expression: unknown operator 'XOR'", reasons["broken"])
        self.assertEqual(reasons["missing"], "no license declared")
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
