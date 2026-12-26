import unittest

from repo_ready.license_gate_d26o7a_022 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"],
)


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("gpl-2.0+ and LicenseRef-Custom"),
            And((License("gpl-2.0+"), License("LicenseRef-Custom"))),
        )

    def test_str_round_trips(self) -> None:
        text = "(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertEqual(str(parse_expression(text)), text)


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str) -> LicenseExpressionError:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        return context.exception

    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT AND OR ISC",
        ):
            with self.subTest(expression=expression):
                self.assertRejected(expression)

    def test_unknown_operators(self) -> None:
        error = self.assertRejected("MIT XOR Apache-2.0")
        self.assertIn("unknown operator 'XOR'", str(error))
        self.assertEqual(error.position, 4)
        self.assertIn("'&'", str(self.assertRejected("MIT & Apache-2.0")))
        self.assertRejected("MIT And Apache-2.0")

    def test_error_is_value_error(self) -> None:
        self.assertIsInstance(self.assertRejected("MIT,"), ValueError)


class TestEvaluate(unittest.TestCase):
    def decide(self, expression: str) -> str:
        return evaluate(parse_expression(expression), POLICY)

    def test_single_terms(self) -> None:
        self.assertEqual(self.decide("mit"), "allow")
        self.assertEqual(self.decide("GPL-2.0-only"), "review")
        self.assertEqual(self.decide("AGPL-3.0-only"), "deny")
        self.assertEqual(self.decide("WTFPL"), "deny")

    def test_or_picks_most_lenient_and_and_strictest(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(self.decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(self.decide("MIT AND SSPL-1.0"), "deny")

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND SSPL-1.0"), "deny")
        self.assertEqual(
            self.decide("((GPL-3.0-or-later OR SSPL-1.0) AND (MIT OR (ISC AND BSD-3-Clause)))"),
            "review",
        )

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")
        self.assertEqual(self.decide("LicenseRef-X WITH Classpath-exception-2.0"), "deny")


class TestPolicyGate(unittest.TestCase):
    def test_inventory_passes(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "attrs": "MIT OR GPL-3.0-or-later"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([item.name for item in report.decisions], ["attrs", "requests"])

    def test_inventory_needs_review(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "LGPL-2.1-only"}, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.decisions[1].decision, "review")
        self.assertIn("copyleft review", report.decisions[1].reason)

    def test_inventory_fails_on_denied_license(self) -> None:
        report = evaluate_inventory({"a": "GPL-2.0-only", "b": "SSPL-1.0", "c": "MIT"}, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        self.assertEqual(
            [item.decision for item in report.decisions], ["review", "deny", "allow"]
        )

    def test_malformed_expression_fails_closed(self) -> None:
        decision = evaluate_component("weird", "MIT XOR Apache-2.0", POLICY)
        self.assertEqual(decision.decision, "deny")
        self.assertIn("invalid license expression", decision.reason)
        self.assertFalse(evaluate_inventory({"weird": "(MIT"}, POLICY).passed)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allowlist=["MIT"], denylist=["mit"])
        self.assertEqual(evaluate_component("x", "MIT", policy).decision, "deny")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory({}, POLICY).passed)


if __name__ == "__main__":
    unittest.main()
