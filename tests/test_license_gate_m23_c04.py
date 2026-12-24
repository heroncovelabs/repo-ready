import unittest

from repo_ready.license_gate_m23_c04 import (
    ALLOW, DENY, REVIEW, And, License, LicenseExpressionError, Or, Policy, With,
    evaluate_expression, evaluate_inventory, parse_expression,
)

POLICY = Policy.build(
    allowlist=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only"],
    copyleft_review=["GPL-3.0-only", "GPL-2.0-only"],
)


def ev(text):
    return evaluate_expression(parse_expression(text), POLICY.classify)


class ParseTests(unittest.TestCase):
    def test_precedence(self):
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(node, Or((License("MIT"), And((License("Apache-2.0"), License("GPL-3.0-only"))))))

    def test_nested(self):
        node = parse_expression("(MIT OR (ISC AND BSD-2-Clause))")
        self.assertIsInstance(node, Or)
        self.assertEqual(ev("(MIT OR AGPL-3.0-only) AND Apache-2.0"), ALLOW)
        self.assertEqual(ev("(GPL-3.0-only OR AGPL-3.0-only) AND MIT"), REVIEW)

    def test_with(self):
        self.assertEqual(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
                         With("GPL-2.0-only", "Classpath-exception-2.0"))
        self.assertEqual(ev("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(ev("GPL-2.0-only WITH Other-exception"), DENY)
        self.assertEqual(ev("MIT WITH Bogus-exception"), DENY)
        p = Policy.build(allowlist=["MIT"], allowed_exceptions=["LLVM-exception"])
        self.assertEqual(evaluate_expression(parse_expression("MIT WITH LLVM-exception"), p.classify), ALLOW)
        self.assertEqual(evaluate_expression(parse_expression("MIT WITH Bogus"), p.classify), DENY)

    def test_syntax_errors(self):
        for bad in ["", "   ", "MIT AND", "(MIT", "MIT)", "MIT XOR ISC", "MIT ISC",
                    "MIT WITH", "WITH MIT", "(MIT) WITH foo", "MIT AND OR ISC", "MIT & ISC",
                    "MIT and ISC", "()"]:
            with self.assertRaises(LicenseExpressionError, msg=bad):
                parse_expression(bad)


class GateTests(unittest.TestCase):
    def test_decisions(self):
        res = evaluate_inventory([
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "AGPL-3.0-only"},
            {"name": "c", "license": "GPL-3.0-only"},
            {"name": "d", "license": "Unknown-1.0"},
            {"name": "e", "license": "MIT OR AGPL-3.0-only"},
            {"name": "f", "license": "MIT +"},
            {"name": "g"},
        ], POLICY)
        got = {d.name: d.decision for d in res.decisions}
        self.assertEqual(got, {"a": ALLOW, "b": DENY, "c": REVIEW, "d": DENY,
                               "e": ALLOW, "f": DENY, "g": DENY})
        self.assertFalse(res.passed)

    def test_pass(self):
        res = evaluate_inventory([{"name": "a", "license": "MIT AND Apache-2.0"}], POLICY)
        self.assertTrue(res.passed)


if __name__ == "__main__":
    unittest.main()
