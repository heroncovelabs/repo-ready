import unittest

from repo_ready.license_gate_d24e1_104 import (
    BoolOp,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_component,
    evaluate_expression,
    evaluate_policy,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only"},
    copyleft_review={"GPL-3.0-only", "LGPL-2.1-only"},
)


def decision(expr):
    return evaluate_component("pkg", expr, POLICY)["decision"]


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            tree,
            BoolOp(
                "OR",
                (
                    License("MIT"),
                    BoolOp("AND", (License("Apache-2.0"), License("GPL-3.0-only"))),
                ),
            ),
        )

    def test_nested_parentheses(self) -> None:
        self.assertTrue(
            evaluate_expression("(MIT OR GPL-3.0-only) AND (Apache-2.0 OR X)", ["mit", "apache-2.0"])
        )
        self.assertFalse(evaluate_expression("((MIT AND GPL-3.0-only))", ["MIT"]))

    def test_precedence_evaluation(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", ["MIT"]))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", ["MIT"]))

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(tree, License("GPL-2.0-only", "Classpath-exception-2.0"))
        self.assertFalse(evaluate_expression(tree, ["GPL-2.0-only"]))
        self.assertTrue(evaluate_expression(tree, ["GPL-2.0-only WITH Classpath-exception-2.0"]))

    def test_syntax_errors(self) -> None:
        bad_inputs = [
            "", "   ", "MIT AND", "OR MIT", "(MIT", "MIT)", "MIT XOR Apache-2.0",
            "MIT Apache-2.0", "MIT WITH", "MIT WITH AND", "()", "MIT & Apache-2.0",
            "mit and apache-2.0", "MIT AND OR Apache-2.0", "WITH MIT",
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad), self.assertRaises(LicenseExpressionError):
                parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def test_component_decisions(self) -> None:
        self.assertEqual(decision("MIT"), "pass")
        self.assertEqual(decision("GPL-3.0-only OR MIT"), "pass")
        self.assertEqual(decision("GPL-3.0-only OR LGPL-2.1-only"), "review")
        self.assertEqual(decision("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(decision("MIT AND AGPL-3.0-only"), "fail")
        self.assertEqual(decision("AGPL-3.0-only OR GPL-3.0-only"), "review")
        self.assertEqual(decision("Proprietary"), "fail")
        self.assertEqual(decision("GPL-2.0-only WITH Classpath-exception-2.0"), "pass")
        self.assertEqual(decision("GPL-2.0-only"), "fail")

    def test_malformed_fails_closed(self) -> None:
        res = evaluate_component("pkg", "MIT XOR GPL", POLICY)
        self.assertEqual(res["decision"], "fail")
        self.assertIn("invalid", res["reason"])
        self.assertEqual(decision(None), "fail")

    def test_inventory(self) -> None:
        ok = evaluate_policy({"a": "MIT", "b": "Apache-2.0 OR GPL-3.0-only"}, POLICY)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["summary"], {"pass": 2, "review": 0, "fail": 0})
        bad = evaluate_policy(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-2.1-only"},
                {"name": "c", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["summary"], {"pass": 1, "review": 1, "fail": 1})
        self.assertEqual([x["component"] for x in bad["decisions"]], ["a", "b", "c"])

    def test_case_insensitive(self) -> None:
        self.assertEqual(decision("mit"), "pass")


if __name__ == "__main__":
    unittest.main()
