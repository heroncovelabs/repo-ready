import unittest

from repo_ready.license_gate_d27n2_072 import (
    And,
    ComponentDecision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


def _decision(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(parse_expression("LicenseRef-acme"), License("LicenseRef-acme"))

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
            And(Or(License("MIT"), License("Apache-2.0")), Or(License("BSD-3-Clause"), License("ISC"))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 OR GPL-2.0-only WITH Classpath-exception-2.0"),
            Or(License("Apache-2.0"), License("GPL-2.0-only", "Classpath-exception-2.0")),
        )

    def test_lowercase_operators(self) -> None:
        self.assertEqual(
            parse_expression("mit and (isc or 0BSD)"),
            And(License("mit"), Or(License("isc"), License("0BSD"))),
        )

    def test_syntax_errors(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT",
            "MIT)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Foo)",
            "MIT AND AND ISC",
            "MIT, ISC",
            "MIT/Apache-2.0",
        ):
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_unknown_operators_fail_closed(self) -> None:
        for expression in ("MIT XOR ISC", "(MIT NOT ISC)", "MIT & ISC", "MIT And ISC"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR ISC")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(_decision("MIT"), "allow")
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("GPL-3.0-only"), "review")
        self.assertEqual(_decision("AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("Unlisted-1.0"), "deny")

    def test_or_picks_most_lenient_and_picks_strictest(self) -> None:
        self.assertEqual(_decision("MIT OR AGPL-3.0-only"), "allow")
        self.assertEqual(_decision("MIT AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("MIT AND GPL-3.0-only"), "review")

    def test_nested_precedence(self) -> None:
        # MIT OR (GPL-3.0-only AND AGPL-3.0-only) -> allow via MIT.
        self.assertEqual(_decision("MIT OR GPL-3.0-only AND AGPL-3.0-only"), "allow")
        # (MIT OR GPL-3.0-only) AND AGPL-3.0-only -> deny.
        self.assertEqual(_decision("(MIT OR GPL-3.0-only) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("(AGPL-3.0-only OR (GPL-3.0-only AND (MIT OR SSPL-1.0)))"), "review")

    def test_with_exception_decisions(self) -> None:
        self.assertEqual(_decision("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decision("GPL-2.0-only WITH LLVM-exception"), "review")
        self.assertEqual(_decision("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")
        self.assertEqual(_decision("MIT WITH Unlisted-exception"), "allow")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR GPL-3.0-only"},
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow", "allow"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "ok", "license": "MIT"}, {"name": "readline", "license": "GPL-3.0-only"}], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(
            report.decisions[1],
            ComponentDecision("readline", "GPL-3.0-only", "review", "GPL-3.0-only requires copyleft review"),
        )

    def test_policy_fail_with_per_component_reasons(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "mongo", "license": "SSPL-1.0"},
                {"name": "mystery", "license": "Unlisted-1.0"},
                {"name": "broken", "license": "MIT XOR ISC"},
                {"name": "blank"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["mongo"].reason, "SSPL-1.0 is denylisted")
        self.assertEqual(decisions["mystery"].reason, "Unlisted-1.0 is not allowlisted")
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("unknown operator 'XOR'", decisions["broken"].reason)
        self.assertEqual(decisions["blank"].reason, "no license declared")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
