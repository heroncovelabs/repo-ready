import unittest

from repo_ready.license_gate_d25o1_014 import (
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)


def only(*ids):
    return lambda lic, exc: lic in ids


class TestExpressions(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        self.assertEqual(
            parse_expression("A OR B AND C"),
            ("or", ("lic", "A", None), ("and", ("lic", "B", None), ("lic", "C", None))),
        )
        self.assertTrue(evaluate_expression("A OR B AND C", only("A")))
        self.assertFalse(evaluate_expression("A OR B AND C", only("B")))

    def test_nested_parentheses(self):
        self.assertFalse(evaluate_expression("(A OR B) AND (C OR (D AND E))", only("A", "D")))
        self.assertTrue(evaluate_expression("(A OR B) AND (C OR (D AND E))", only("B", "D", "E")))

    def test_with_exception(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            ("lic", "GPL-2.0-only", "Classpath-exception-2.0"),
        )
        self.assertTrue(evaluate_expression("X WITH E", lambda l, e: e == "E"))

    def test_syntax_errors(self):
        for bad in ["", "A AND", "AND A", "(A", "A)", "A B", "A WITH", "(A) WITH E",
                    "A XOR B", "A and B", "A & B", "A OR OR B", "()", "A WITH (B)"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.policy = LicensePolicy.create(
            allowlist=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
            denylist=["AGPL-3.0-only"],
            copyleft=["GPL-3.0-only", "GPL-2.0-only"],
        )

    def decide(self, expr):
        comp = [{"name": "p", "version": "1", "license": expr}]
        return evaluate_components(comp, self.policy).decisions[0]

    def test_pass(self):
        self.assertEqual(self.decide("MIT AND Apache-2.0").decision, "pass")
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only").decision, "pass")

    def test_fail(self):
        self.assertEqual(self.decide("MIT AND AGPL-3.0-only").decision, "fail")
        self.assertEqual(self.decide("BSD-3-Clause").decision, "fail")

    def test_review(self):
        self.assertEqual(self.decide("GPL-3.0-only OR AGPL-3.0-only").decision, "review")
        self.assertEqual(self.decide("GPL-2.0-only").decision, "review")

    def test_with_exception_allowlisted(self):
        self.assertEqual(
            self.decide("GPL-2.0-only WITH Classpath-exception-2.0").decision, "pass"
        )

    def test_invalid_and_missing_fail_closed(self):
        self.assertEqual(self.decide("MIT XOR X").decision, "fail")
        res = evaluate_components([{"name": "q"}], self.policy)
        self.assertEqual(res.decisions[0].decision, "fail")
        self.assertFalse(res.passed)
        self.assertTrue(res.failed)

    def test_direct_construction_normalizes_case(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"GPL-3.0-only"}))
        comps = [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "GPL-3.0-only"},
        ]
        got = [d.decision for d in evaluate_components(comps, policy).decisions]
        self.assertEqual(got, ["pass", "fail"])

    def test_bad_component(self):
        with self.assertRaises(LicenseExpressionError):
            evaluate_components([{"version": "1"}], self.policy)


if __name__ == "__main__":
    unittest.main()
