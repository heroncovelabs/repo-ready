import unittest

from repo_ready.license_gate_d24a6_140 import (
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
    allow={"MIT", "Apache-2.0", "BSD-3-Clause"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
    accepted_exceptions={"Classpath-exception-2.0"},
)


def _decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParse(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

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
            parse_expression("MIT OR GPL-2.0-only WITH Classpath-exception-2.0"),
            Or(License("MIT"), License("GPL-2.0-only", "Classpath-exception-2.0")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Or Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_single_licenses(self) -> None:
        self.assertEqual(_decide("MIT"), "allow")
        self.assertEqual(_decide("mit"), "allow")
        self.assertEqual(_decide("GPL-2.0-only"), "review")
        self.assertEqual(_decide("AGPL-3.0-only"), "deny")
        self.assertEqual(_decide("WTFPL"), "deny")

    def test_and_or_precedence(self) -> None:
        # MIT OR (AGPL AND Apache) -> allow; (MIT OR AGPL) AND GPL -> review.
        self.assertEqual(_decide("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(_decide("(MIT OR AGPL-3.0-only) AND GPL-2.0-only"), "review")
        self.assertEqual(_decide("MIT AND AGPL-3.0-only OR GPL-2.0-only"), "review")
        self.assertEqual(_decide("MIT AND (AGPL-3.0-only OR SSPL-1.0)"), "deny")

    def test_with_exception(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decide("GPL-2.0-only WITH LLVM-exception"), "review")
        self.assertEqual(_decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_reasons(self) -> None:
        decision, reasons = evaluate_expression(
            parse_expression("MIT AND (SSPL-1.0 OR AGPL-3.0-only)"), POLICY
        )
        self.assertEqual(decision, "deny")
        self.assertEqual(reasons, ("SSPL-1.0 is on the denylist",))


class TestInventory(unittest.TestCase):
    def test_policy_passes(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause OR GPL-2.0-only"),
                Component("jdk-lib", "1.0", "GPL-2.0-only WITH Classpath-exception-2.0"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow"] * 3)

    def test_policy_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "2.0", "LGPL-2.1-only"),
                Component("banned", "3.0", "MIT AND SSPL-1.0"),
                Component("broken", "4.0", "MIT OR (Apache-2.0"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            {item.name: item.decision for item in report.decisions},
            {"ok": "allow", "copyleft": "review", "banned": "deny", "broken": "deny"},
        )
        self.assertEqual([item.name for item in report.by_decision("deny")], ["banned", "broken"])
        broken = report.by_decision("deny")[1]
        self.assertTrue(broken.reasons[0].startswith("invalid license expression"))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
