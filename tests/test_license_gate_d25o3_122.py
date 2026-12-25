import unittest

from repo_ready.license_gate_d25o3_122 import (
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)


class TestExpressions(unittest.TestCase):
    def test_precedence_and_over_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0"),
            ("or", ("id", "MIT"), ("and", ("id", "Apache-2.0"), ("id", "GPL-3.0"))),
        )
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0", lambda k: k == "MIT"))
        self.assertFalse(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0", lambda k: k == "Apache-2.0"))

    def test_nested_parentheses(self) -> None:
        expr = "(MIT OR GPL-3.0) AND (BSD-3-Clause OR (LGPL-2.1 AND ISC))"
        self.assertFalse(evaluate_expression(expr, lambda k: k == "MIT"))
        self.assertTrue(evaluate_expression(expr, lambda k: k in {"MIT", "BSD-3-Clause"}))
        self.assertTrue(evaluate_expression(expr, lambda k: k in {"MIT", "LGPL-2.1", "ISC"}))

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Classpath-exception-2.0"),
            ("with", "GPL-2.0+", "Classpath-exception-2.0"),
        )
        self.assertTrue(
            evaluate_expression(
                "GPL-2.0 WITH Classpath-exception-2.0",
                lambda k: k == "GPL-2.0 WITH Classpath-exception-2.0",
            )
        )

    def test_syntax_errors(self) -> None:
        for bad in ["", "MIT AND", "(MIT", "MIT)", "AND MIT", "MIT XOR GPL", "MIT and ISC",
                    "MIT WITH", "MIT $ ISC", "MIT ISC", "()"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)


class TestPolicy(unittest.TestCase):
    policy = LicensePolicy.create(
        allow=["MIT", "Apache-2.0", "GPL-2.0 WITH Classpath-exception-2.0"],
        deny=["AGPL-3.0"],
        copyleft=["GPL-3.0", "LGPL-2.1"],
    )

    def decide(self, expr):
        return evaluate_components([{"name": "c", "license": expr}], self.policy).decisions[0].decision

    def test_decisions(self) -> None:
        self.assertEqual(self.decide("MIT"), "allow")
        self.assertEqual(self.decide("GPL-3.0 OR MIT"), "allow")
        self.assertEqual(self.decide("GPL-3.0"), "review")
        self.assertEqual(self.decide("AGPL-3.0 OR Apache-2.0"), "allow")
        self.assertEqual(self.decide("AGPL-3.0"), "deny")
        self.assertEqual(self.decide("Unknown-1.0"), "deny")
        self.assertEqual(self.decide("MIT AND AGPL-3.0"), "deny")

    def test_gate_pass_fail(self) -> None:
        good = evaluate_components({"a": "MIT", "b": "Apache-2.0"}, self.policy)
        self.assertTrue(good.passed)
        bad = evaluate_components(
            {"a": "MIT", "b": "GPL-3.0", "c": "AGPL-3.0", "d": "MIT AND"}, self.policy
        )
        self.assertFalse(bad.passed)
        self.assertEqual([d.name for d in bad.by_decision("review")], ["b"])
        self.assertEqual([d.name for d in bad.by_decision("deny")], ["c", "d"])
        self.assertIn("invalid expression", bad.decisions[3].reason)

    def test_missing_license_denied(self) -> None:
        result = evaluate_components([{"name": "x"}], self.policy)
        self.assertEqual(result.decisions[0].decision, "deny")


if __name__ == "__main__":
    unittest.main()
