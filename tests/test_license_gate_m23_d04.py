import unittest

from repo_ready.license_gate_m23_d04 import (
    BoolOp,
    License,
    LicenseExpressionError,
    Policy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)


class TestParser(unittest.TestCase):
    def test_precedence_and_over_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertIsInstance(node, BoolOp)
        self.assertEqual(node.op, "OR")
        self.assertEqual(node.operands[1].op, "AND")

    def test_nested_parentheses(self) -> None:
        ok = {"MIT", "BSD-3-Clause"}
        pred = lambda lic: lic.id in ok
        self.assertTrue(evaluate_expression("(MIT OR GPL-3.0-only) AND (BSD-3-Clause OR X)", pred))
        self.assertFalse(evaluate_expression("((MIT AND GPL-3.0-only) OR X)", pred))

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_syntax_errors(self) -> None:
        for bad in ["", "   ", "MIT AND", "AND MIT", "(MIT", "MIT)", "MIT XOR GPL", "MIT Apache-2.0",
                    "MIT WITH", "MIT WITH AND", "(MIT) WITH X", "MIT and Apache-2.0", "MIT $", "()"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)


class TestGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = Policy.from_lists(
            allowlist=["MIT", "Apache-2.0"], denylist=["AGPL-3.0-only"], copyleft=["GPL-3.0-only"]
        )

    def decide(self, expr):
        res = evaluate_components([{"name": "p", "version": "1", "license": expr}], self.policy)
        return res.decisions[0].decision

    def test_pass(self) -> None:
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only"), "pass")
        self.assertEqual(self.decide("MIT AND Apache-2.0"), "pass")

    def test_fail(self) -> None:
        self.assertEqual(self.decide("MIT AND AGPL-3.0-only"), "fail")
        self.assertEqual(self.decide("Unknown-1.0"), "fail")

    def test_review(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(self.decide("GPL-3.0-only OR AGPL-3.0-only"), "review")

    def test_with_matches_base(self) -> None:
        self.assertEqual(self.decide("MIT WITH Some-exception"), "pass")

    def test_exact_with_allow_beats_base_deny(self) -> None:
        policy = Policy.from_lists(
            allowlist=["GPL-2.0-only WITH Classpath-exception-2.0"], denylist=["GPL-2.0-only"]
        )
        res = evaluate_components(
            [
                {"name": "a", "version": "1", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "b", "version": "1", "license": "GPL-2.0-only"},
            ],
            policy,
        )
        self.assertEqual([d.decision for d in res.decisions], ["pass", "fail"])

    def test_policy_input_validation(self) -> None:
        with self.assertRaises(ValueError):
            Policy.from_lists(allowlist="MIT")
        with self.assertRaises(ValueError):
            Policy.from_lists(denylist=["MIT", ""])
        with self.assertRaises(ValueError):
            Policy.from_lists(copyleft=[1])

    def test_invalid_expression_fails(self) -> None:
        res = evaluate_components([{"name": "p", "version": "1", "license": "MIT XOR X"}], self.policy)
        self.assertFalse(res.passed)
        self.assertEqual(res.failed[0].decision, "fail")

    def test_missing_license_fails(self) -> None:
        res = evaluate_components([{"name": "p", "version": "1"}], self.policy)
        self.assertEqual(res.decisions[0].decision, "fail")


if __name__ == "__main__":
    unittest.main()
