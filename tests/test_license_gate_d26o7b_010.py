import unittest

from repo_ready.license_gate_d26o7b_010 import (
    LicenseExpressionError,
    Policy,
    evaluate_components,
    parse_expression,
)


class TestParse(unittest.TestCase):
    def test_precedence(self) -> None:
        self.assertEqual(
            parse_expression("A OR B AND C"),
            ("OR", ("ID", "A"), ("AND", ("ID", "B"), ("ID", "C"))),
        )

    def test_nested(self) -> None:
        self.assertEqual(
            parse_expression("(A OR B) AND C"),
            ("AND", ("OR", ("ID", "A"), ("ID", "B")), ("ID", "C")),
        )

    def test_with(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
                         ("WITH", "GPL-2.0-only", "Classpath-exception-2.0"))

    def test_syntax_errors(self) -> None:
        for bad in ["", "A AND", "(A OR B", "A OR B)", "A B", "AND A", "A XOR B",
                    "A WITH", "A WITH AND", "()", "A & B", "(A) WITH X", "A and B"]:
            with self.assertRaises(LicenseExpressionError, msg=bad):
                parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = Policy.create(
            allowlist=["MIT", "Apache-2.0"],
            denylist=["BadLic"],
            copyleft=["GPL-3.0-only"],
        )

    def decide(self, expr: str) -> str:
        return evaluate_components([{"name": "x", "license": expr}], self.policy)[0].decision

    def test_pass(self) -> None:
        self.assertEqual(self.decide("MIT AND Apache-2.0"), "pass")
        self.assertEqual(self.decide("GPL-3.0-only OR MIT"), "pass")

    def test_fail(self) -> None:
        self.assertEqual(self.decide("MIT AND BadLic"), "fail")
        self.assertEqual(self.decide("Unknown-1.0"), "fail")
        self.assertEqual(self.decide("MIT OR (BadLic AND MIT)"), "pass")

    def test_review(self) -> None:
        self.assertEqual(self.decide("GPL-3.0-only AND MIT"), "review")

    def test_with_exception_denied(self) -> None:
        p = Policy.create(allowlist=["GPL-2.0-only"], denylist=["Bad-exception"])
        r = evaluate_components([{"name": "a", "license": "GPL-2.0-only WITH Bad-exception"}], p)
        self.assertEqual(r[0].decision, "fail")
        r = evaluate_components([{"name": "a", "license": "GPL-2.0-only WITH Other"}], p)
        self.assertEqual(r[0].decision, "pass")

    def test_invalid_expression_fails(self) -> None:
        r = evaluate_components([{"name": "a", "license": "MIT XOR X"}], self.policy)
        self.assertEqual(r[0].decision, "fail")
        self.assertEqual(r[0].status, "invalid")


if __name__ == "__main__":
    unittest.main()
