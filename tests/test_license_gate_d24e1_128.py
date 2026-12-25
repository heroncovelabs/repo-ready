import unittest

from repo_ready.license_gate_d24e1_128 import (
    ALLOW,
    DENY,
    REVIEW,
    BoolOp,
    License,
    LicenseExpressionError,
    Policy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = Policy(
    allow={"MIT", "Apache-2.0"},
    deny={"AGPL-3.0-only"},
    allowed_exceptions={"Classpath-exception-2.0"},
)


def decide(expr):
    return evaluate_expression(parse_expression(expr), POLICY)[0]


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(node.op, "OR")
        self.assertIsInstance(node.operands[1], BoolOp)
        self.assertEqual(node.operands[1].op, "AND")

    def test_nested_parentheses(self):
        node = parse_expression("(MIT OR (Apache-2.0 AND ISC)) AND BSD-3-Clause")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.operands[0].op, "OR")

    def test_with_exception(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_syntax_errors(self):
        for bad in [
            "", "   ", "MIT AND", "(MIT", "MIT)", "MIT XOR Apache-2.0",
            "AND MIT", "MIT WITH", "MIT AND OR ISC", "MIT $", "()",
            "(MIT AND ISC) WITH foo", "MIT Apache-2.0",
        ]:
            with self.assertRaises(LicenseExpressionError, msg=bad):
                parse_expression(bad)

    def test_non_string(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)


class TestEvaluate(unittest.TestCase):
    def test_or_picks_best_and_picks_worst(self):
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only AND MIT"), DENY)
        self.assertEqual(decide("MIT AND (GPL-3.0-only OR Apache-2.0)"), ALLOW)
        self.assertEqual(decide("MIT AND GPL-3.0-only"), REVIEW)

    def test_with_exception(self):
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), REVIEW)
        self.assertEqual(decide("MIT WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("MIT WITH Other-exception"), REVIEW)

    def test_unknown_license_denied(self):
        self.assertEqual(decide("Weird-1.0"), DENY)


class TestGate(unittest.TestCase):
    def test_pass_and_fail(self):
        ok = evaluate_components([{"name": "a", "version": "1", "license": "MIT"}], POLICY)
        self.assertTrue(ok.passed)
        rep = evaluate_components(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-3.0-only"},
                {"name": "c", "license": "AGPL-3.0-only"},
                {"name": "d", "license": "MIT XOR ISC"},
                {"name": "e"},
            ],
            POLICY,
        )
        self.assertFalse(rep.passed)
        self.assertEqual(
            [d.decision for d in rep.decisions], [ALLOW, REVIEW, DENY, DENY, DENY]
        )
        self.assertEqual([d.name for d in rep.review], ["b"])
        self.assertEqual(len(rep.denied), 3)


if __name__ == "__main__":
    unittest.main()
