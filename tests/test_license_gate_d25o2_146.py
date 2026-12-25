import unittest

from repo_ready.license_gate_d25o2_146 import (
    FAIL, PASS, REVIEW, BinOp, License, LicenseExpressionError, Policy,
    evaluate_components, evaluate_node, parse_expression,
)

POLICY = Policy.build(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause"],
    deny=["AGPL-3.0-only"],
    copyleft=["GPL-3.0-only", "LGPL-2.1-only"],
    allowed_exceptions=["Classpath-exception-2.0"],
)


def ev(expr):
    return evaluate_node(parse_expression(expr), POLICY)


class TestParse(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            BinOp("OR", License("MIT"),
                  BinOp("AND", License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested(self):
        self.assertEqual(
            ev("(MIT OR GPL-3.0-only) AND (Apache-2.0 OR (AGPL-3.0-only AND MIT))"), PASS)
        self.assertEqual(ev("MIT AND (GPL-3.0-only OR AGPL-3.0-only)"), REVIEW)

    def test_with(self):
        self.assertEqual(
            parse_expression("GPL-3.0-only WITH Classpath-exception-2.0"),
            License("GPL-3.0-only", "Classpath-exception-2.0"),
        )
        self.assertEqual(ev("GPL-3.0-only WITH Classpath-exception-2.0"), PASS)
        self.assertEqual(ev("GPL-3.0-only WITH Other-exception"), REVIEW)

    def test_syntax_errors(self):
        for bad in ["", "MIT AND", "(MIT", "MIT)", "MIT XOR Apache-2.0", "AND MIT",
                    "MIT WITH", "MIT WITH AND", "MIT Apache-2.0", "()", "MIT & BSD"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def test_decisions(self):
        report = evaluate_components({
            "a": "MIT", "b": "AGPL-3.0-only", "c": "GPL-3.0-only",
            "d": "Unknown-1.0", "e": "MIT OR AGPL-3.0-only", "f": "MIT AND (",
        }, POLICY)
        got = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            got, {"a": PASS, "b": FAIL, "c": REVIEW, "d": FAIL, "e": PASS, "f": FAIL})
        self.assertFalse(report.passed)
        self.assertEqual(len(report.by_decision(FAIL)), 3)

    def test_all_pass(self):
        report = evaluate_components([("x", "MIT"), ("y", "Apache-2.0")], POLICY)
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
