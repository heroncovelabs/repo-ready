import unittest

from repo_ready.license_gate_d26o8b_010 import (
    FAIL,
    PASS,
    REVIEW,
    BinOp,
    License,
    LicenseExpressionError,
    Policy,
    evaluate_expression,
    evaluate_inventory,
    evaluate_policy,
    parse_expression,
)


class TestParser(unittest.TestCase):
    def test_precedence_and_over_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(node.op, "OR")
        self.assertIsInstance(node.right, BinOp)
        self.assertEqual(node.right.op, "AND")

    def test_nested_parens(self):
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND BSD-3-Clause", ["MIT"]))
        self.assertTrue(evaluate_expression("(MIT OR GPL-3.0-only) AND BSD-3-Clause", ["MIT", "BSD-3-Clause"]))
        self.assertTrue(evaluate_expression("((MIT))", ["MIT"]))

    def test_with(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, License("GPL-2.0-only", "Classpath-exception-2.0"))
        self.assertTrue(evaluate_expression(node, ["GPL-2.0-only WITH Classpath-exception-2.0"]))

    def test_syntax_errors(self):
        for bad in ["", "MIT AND", "(MIT", "MIT)", "MIT XOR GPL", "MIT OR OR GPL",
                    "(MIT) WITH Foo", "MIT WITH", "MIT $", "MIT and Apache-2.0", "AND MIT", "()"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)


class TestPolicy(unittest.TestCase):
    policy = Policy.build(
        allowlist=["MIT", "Apache-2.0"],
        denylist=["AGPL-3.0-only"],
        copyleft_review=["GPL-3.0-only", "LGPL-2.1-only"],
    )

    def test_statuses(self):
        self.assertEqual(evaluate_policy("MIT", self.policy)[0], PASS)
        self.assertEqual(evaluate_policy("AGPL-3.0-only", self.policy)[0], FAIL)
        self.assertEqual(evaluate_policy("GPL-3.0-only", self.policy)[0], REVIEW)
        self.assertEqual(evaluate_policy("Unknown-1", self.policy)[0], FAIL)
        self.assertEqual(evaluate_policy("MIT OR AGPL-3.0-only", self.policy)[0], PASS)
        self.assertEqual(evaluate_policy("MIT AND GPL-3.0-only", self.policy)[0], REVIEW)
        self.assertEqual(evaluate_policy("MIT AND AGPL-3.0-only", self.policy)[0], FAIL)

    def test_inventory(self):
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "1", "license": "GPL-3.0-only"},
                {"name": "c", "version": "1", "license": "MIT AND"},
                {"name": "d", "version": "1"},
            ],
            self.policy,
        )
        self.assertEqual([d.status for d in report.decisions], [PASS, REVIEW, FAIL, FAIL])
        self.assertFalse(report.passed)
        self.assertTrue(report.needs_review)
        ok = evaluate_inventory([{"name": "a", "version": "1", "license": "MIT"}], self.policy)
        self.assertTrue(ok.passed)


if __name__ == "__main__":
    unittest.main()
