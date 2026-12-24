import unittest

from repo_ready.license_gate_m23_c04 import (
    ALLOW, DENY, REVIEW, BoolOp, LicenseExpressionError, Term,
    evaluate_expression, evaluate_inventory, make_policy, parse_expression,
)

POLICY = make_policy(
    allowlist=["MIT", "Apache-2.0", "Classpath-exception-2.0"],
    denylist=["AGPL-3.0"],
    copyleft_review=["GPL-2.0", "LGPL-3.0"],
)


class TestLicenseGate(unittest.TestCase):
    def test_precedence(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-2.0")
        self.assertIsInstance(node, BoolOp)
        self.assertEqual(node.op, "OR")
        self.assertEqual(node.operands[1].op, "AND")
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND AGPL-3.0", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0) AND GPL-2.0", POLICY)[0], REVIEW)
        self.assertEqual(evaluate_expression("((MIT AND AGPL-3.0))", POLICY)[0], DENY)

    def test_with(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0 WITH Classpath-exception-2.0"),
                         Term("GPL-2.0", "Classpath-exception-2.0"))
        self.assertEqual(evaluate_expression("GPL-2.0 WITH Classpath-exception-2.0", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0", POLICY)[0], REVIEW)

    def test_inventory(self) -> None:
        rep = evaluate_inventory([
            {"name": "a", "version": "1", "license": "MIT"},
            {"name": "b", "version": "1", "license": "LGPL-3.0"},
            {"name": "c", "version": "1", "license": "AGPL-3.0"},
            {"name": "d", "version": "1", "license": "Unknown-1.0"},
            {"name": "e", "version": "1", "license": "MIT AND"},
            {"name": "f", "version": "1"},
        ], POLICY)
        self.assertEqual([d.decision for d in rep.decisions],
                         [ALLOW, REVIEW, DENY, DENY, DENY, DENY])
        self.assertFalse(rep.passed)
        self.assertTrue(rep.failed)
        ok = evaluate_inventory([{"name": "a", "version": "1", "license": "MIT"}], POLICY)
        self.assertTrue(ok.passed)

    def test_syntax_errors(self) -> None:
        for bad in ["", "   ", "MIT AND", "AND MIT", "(MIT", "MIT)", "MIT XOR GPL-2.0",
                    "MIT Apache-2.0", "MIT WITH", "MIT WITH AND", "mit and apache-2.0",
                    "MIT & X", "()", "MIT OR OR X", "MIT WITH A+"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
