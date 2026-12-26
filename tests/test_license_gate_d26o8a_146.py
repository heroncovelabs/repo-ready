import unittest

from repo_ready.license_gate_d26o8a_146 import (
    ALLOW, DENY, REVIEW, BinOp, License, LicenseExpressionError, Policy,
    evaluate_components, evaluate_expression, parse_expression,
)


class TestParse(unittest.TestCase):
    def test_precedence_and_over_or(self):
        n = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(n.op, "OR")
        self.assertIsInstance(n.right, BinOp)
        self.assertEqual(n.right.op, "AND")

    def test_nested(self):
        n = parse_expression("(MIT OR ISC) AND (BSD-2-Clause OR (Zlib AND X11))")
        self.assertEqual(n.op, "AND")

    def test_with(self):
        self.assertEqual(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
                         License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_errors(self):
        for bad in ["", "MIT AND", "(MIT", "MIT)", "MIT XOR ISC", "AND MIT",
                    "MIT WITH", "MIT WITH AND", "MIT ISC", "()", "MIT $ ISC",
                    "MIT OR OR ISC", "(MIT) WITH X"]:
            with self.assertRaises(LicenseExpressionError, msg=bad):
                parse_expression(bad)


class TestEvaluate(unittest.TestCase):
    def test_satisfiable(self):
        self.assertTrue(evaluate_expression("GPL-3.0-only OR (MIT AND ISC)", ["mit", "isc"]))
        self.assertFalse(evaluate_expression("GPL-3.0-only AND MIT", ["MIT"]))

    def test_with_exception(self):
        e = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(e, ["GPL-2.0-only WITH Classpath-exception-2.0"]))
        self.assertFalse(evaluate_expression("GPL-2.0-only", ["GPL-2.0-only WITH Classpath-exception-2.0"]))


class TestGate(unittest.TestCase):
    def setUp(self):
        self.policy = Policy.create(["MIT", "Apache-2.0"], ["blocked-word"],
                                    ["GPL-3.0-only", "LGPL-2.1-only"])

    def run_one(self, expr):
        return evaluate_components([{"name": "pkg", "license": expr}], self.policy)

    def test_pass(self):
        r = self.run_one("MIT OR GPL-3.0-only")
        self.assertTrue(r.passed)
        self.assertEqual(r.decisions[0].verdict, ALLOW)

    def test_deny(self):
        r = self.run_one("MIT AND blocked-word")
        self.assertFalse(r.passed)
        self.assertEqual(r.decisions[0].verdict, DENY)

    def test_review(self):
        r = self.run_one("MIT AND GPL-3.0-only")
        self.assertTrue(r.passed)
        self.assertTrue(r.needs_review)
        self.assertEqual(r.decisions[0].verdict, REVIEW)

    def test_unknown_denied(self):
        self.assertEqual(self.run_one("Unknown-1.0").decisions[0].verdict, DENY)

    def test_syntax_error(self):
        with self.assertRaises(LicenseExpressionError):
            self.run_one("MIT XOR Apache-2.0")


if __name__ == "__main__":
    unittest.main()
