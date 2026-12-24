import unittest

from repo_ready.license_gate_d24a6_191 import (
    ALLOW,
    DENY,
    REVIEW,
    UNKNOWN,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.build(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause"],
    deny=["AGPL-3.0-only"],
    copyleft_review=["GPL-2.0-only", "LGPL-3.0-only"],
    allowed_exceptions=["Classpath-exception-2.0"],
)


class TestParser(unittest.TestCase):
    def test_precedence_and_over_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )
        self.assertEqual(parse_expression("((MIT))"), License("MIT"))

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node.left, License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_syntax_errors(self) -> None:
        for bad in ["", "   ", "MIT AND", "AND MIT", "(MIT", "MIT)", "MIT XOR GPL", "MIT MIT",
                    "MIT WITH", "MIT WITH AND", "()", "MIT & Apache", "MIT OR OR GPL"]:
            with self.subTest(bad=bad), self.assertRaises(LicenseExpressionError):
                parse_expression(bad)


class TestEvaluation(unittest.TestCase):
    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY), DENY)
        self.assertEqual(evaluate_expression("MIT AND (GPL-2.0-only OR Apache-2.0)", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT AND Foo-1.0", POLICY), UNKNOWN)

    def test_with_exception(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY), REVIEW)

    def test_error_propagates(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT XOR Apache-2.0", POLICY)


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "Apache-2.0 OR GPL-2.0-only"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual([d.name for d in report.decisions], ["a", "b"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            {"ok": "MIT", "bad": "AGPL-3.0-only", "rev": "LGPL-3.0-only",
             "broken": "MIT XOR X", "none": None, "unk": "Foo"},
            POLICY,
        )
        self.assertFalse(report.passed)
        by = {d.name: d for d in report.decisions}
        self.assertEqual(by["ok"].decision, ALLOW)
        self.assertEqual(by["bad"].decision, DENY)
        self.assertEqual(by["rev"].decision, REVIEW)
        self.assertEqual(by["broken"].decision, DENY)
        self.assertIn("invalid", by["broken"].reason)
        self.assertEqual(by["none"].decision, DENY)
        self.assertEqual(by["unk"].decision, UNKNOWN)
        self.assertEqual(len(report.failures), 5)

    def test_component(self) -> None:
        self.assertTrue(evaluate_component("x", "MIT", POLICY).passed)


if __name__ == "__main__":
    unittest.main()
