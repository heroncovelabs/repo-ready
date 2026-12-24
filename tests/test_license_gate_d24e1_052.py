import unittest

from repo_ready.license_gate_d24e1_052 import (
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    license_ids,
    parse_expression,
)


class TestExpression(unittest.TestCase):
    def test_precedence(self) -> None:
        self.assertEqual(
            parse_expression("A OR B AND C"),
            ("or", ("license", "A"), ("and", ("license", "B"), ("license", "C"))),
        )
        self.assertTrue(evaluate_expression("A OR B AND C", lambda l: l == "A"))
        self.assertFalse(evaluate_expression("(A OR B) AND C", lambda l: l == "A"))

    def test_nested(self) -> None:
        self.assertTrue(evaluate_expression("((A AND B) OR (C))", lambda l: l == "C"))

    def test_with(self) -> None:
        self.assertEqual(
            license_ids("GPL-2.0-only WITH Classpath-exception-2.0"),
            ["GPL-2.0-only WITH Classpath-exception-2.0"],
        )

    def test_errors(self) -> None:
        for bad in ["", "A AND", "(A", "A B", "A WITH", ") A", "A OR OR B", "A $"]:
            with self.assertRaises(LicenseExpressionError, msg=bad):
                parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allow={"MIT", "Apache-2.0", "GPL-3.0-only"}, deny={"SSPL-1.0"}
        )

    def test_decisions(self) -> None:
        r = evaluate_components(
            [
                {"name": "a", "license": "MIT OR GPL-3.0-only"},
                {"name": "b", "license": "GPL-3.0-only"},
                {"name": "c", "license": "SSPL-1.0 AND MIT"},
                {"name": "d", "license": "BSD-3-Clause"},
                {"name": "e", "license": "MIT AND"},
            ],
            self.policy,
        )
        self.assertEqual(
            [d.decision for d in r.decisions],
            ["allow", "review", "deny", "deny", "deny"],
        )
        self.assertFalse(r.passed)

    def test_pass(self) -> None:
        r = evaluate_components([("a", "MIT AND Apache-2.0")], self.policy)
        self.assertTrue(r.passed)


if __name__ == "__main__":
    unittest.main()
