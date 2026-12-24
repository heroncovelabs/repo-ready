import unittest

from repo_ready.license_gate_m23_d04 import (
    ALLOW,
    DENY,
    INVALID,
    REVIEW,
    UNKNOWN,
    BinOp,
    License,
    LicenseExpressionError,
    evaluate_components,
    evaluate_expression,
    make_policy,
    parse_expression,
)

POLICY = make_policy(
    allowlist=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only"],
    copyleft_review=["GPL-3.0-only", "GPL-2.0-only"],
)


class TestParse(unittest.TestCase):
    def test_precedence(self):
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertIsInstance(node, BinOp)
        self.assertEqual(node.op, "OR")
        self.assertEqual(node.right.op, "AND")

    def test_parentheses(self):
        node = parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.left.op, "OR")
        parse_expression("((MIT))")

    def test_with(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_syntax_errors(self):
        for bad in ["", "   ", "MIT AND", "OR MIT", "(MIT", "MIT)", "MIT MIT",
                    "MIT XOR Apache-2.0", "MIT WITH", "(MIT) WITH foo",
                    "MIT WITH AND", "MIT & X", "()", "MIT and Apache-2.0"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)


class TestEvaluate(unittest.TestCase):
    def test_and_or(self):
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT", POLICY), DENY)
        self.assertEqual(
            evaluate_expression("MIT OR (AGPL-3.0-only AND Foo)", POLICY), ALLOW
        )
        self.assertEqual(
            evaluate_expression("(Foo OR GPL-3.0-only) AND MIT", POLICY), REVIEW
        )
        self.assertEqual(evaluate_expression("Foo", POLICY), UNKNOWN)

    def test_with(self):
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), ALLOW
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Other", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT WITH Other", POLICY), UNKNOWN)

    def test_components(self):
        res = evaluate_components(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "1", "license": "AGPL-3.0-only"},
                {"name": "c", "version": "1", "license": "GPL-3.0-only"},
                {"name": "d", "version": "1", "license": "MIT AND"},
                {"name": "e", "version": "1"},
            ],
            POLICY,
        )
        self.assertEqual(
            [d.decision for d in res.decisions], [ALLOW, DENY, REVIEW, INVALID, INVALID]
        )
        self.assertFalse(res.passed)

    def test_pass(self):
        res = evaluate_components(
            [{"name": "a", "version": "1", "license": "MIT OR GPL-3.0-only"}], POLICY
        )
        self.assertTrue(res.passed)

    def test_bad_policy(self):
        with self.assertRaises(LicenseExpressionError):
            make_policy(allowlist=[""])


if __name__ == "__main__":
    unittest.main()
