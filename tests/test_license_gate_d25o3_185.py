import unittest

from repo_ready.license_gate_d25o3_185 import (
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    gate_passes,
    parse_expression,
)


class ExprTests(unittest.TestCase):
    def test_precedence(self):
        ok = lambda i: i == "MIT"
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND X", ok))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND X", ok))

    def test_nested(self):
        ok = lambda i: i in {"MIT", "Apache-2.0"}
        self.assertTrue(evaluate_expression("(MIT AND (Apache-2.0 OR GPL-2.0)) OR BSD", ok))

    def test_with(self):
        ok = lambda i: i == "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", ok))
        self.assertFalse(evaluate_expression("GPL-2.0-only", ok))

    def test_syntax_errors(self):
        for bad in ["", "MIT AND", "(MIT", "MIT)", "MIT XOR GPL", "AND MIT",
                    "MIT WITH", "MIT MIT", "MIT $", "()"]:
            with self.assertRaises(LicenseExpressionError, msg=bad):
                parse_expression(bad)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.p = LicensePolicy.build(
            allow=["MIT", "Apache-2.0"], deny=["AGPL-3.0-only"], copyleft=["GPL-3.0-only"]
        )

    def test_decisions(self):
        d = {
            x.name: x
            for x in evaluate_components(
                {
                    "a": "MIT",
                    "b": "MIT OR AGPL-3.0-only",
                    "c": "AGPL-3.0-only",
                    "d": "GPL-3.0-only",
                    "e": "Foo",
                    "f": "MIT AND",
                },
                self.p,
            )
        }
        self.assertEqual(d["a"].status, "allowed")
        self.assertEqual(d["b"].status, "allowed")
        self.assertEqual(d["c"].status, "denied")
        self.assertEqual(d["d"].status, "review")
        self.assertEqual(d["e"].status, "denied")
        self.assertEqual(d["f"].status, "invalid")

    def test_gate(self):
        self.assertTrue(gate_passes(evaluate_components({"a": "MIT", "d": "GPL-3.0-only"}, self.p)))
        self.assertFalse(gate_passes(evaluate_components({"c": "AGPL-3.0-only"}, self.p)))
        self.assertFalse(gate_passes(evaluate_components({"f": "((MIT"}, self.p)))


if __name__ == "__main__":
    unittest.main()
