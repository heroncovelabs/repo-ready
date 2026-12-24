import unittest

from repo_ready.license_gate_d24a6_104 import (
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

ALLOWED = {"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"}


class ExpressionTests(unittest.TestCase):
    def ev(self, text):
        return evaluate_expression(text, lambda s: s in ALLOWED)

    def test_precedence_and_over_or(self):
        self.assertEqual(
            parse_expression("A OR B AND C"),
            ("or", [("id", "A", None), ("and", [("id", "B", None), ("id", "C", None)])]),
        )
        self.assertTrue(self.ev("MIT OR GPL-3.0-only AND AGPL-3.0-only"))
        self.assertFalse(self.ev("GPL-3.0-only AND MIT OR AGPL-3.0-only"))

    def test_nested_parentheses(self):
        self.assertFalse(self.ev("(MIT OR GPL-3.0-only) AND (BSD-3-Clause OR AGPL-3.0-only)"))
        self.assertTrue(self.ev("((MIT OR GPL-3.0-only) AND (Apache-2.0))"))

    def test_with_exception(self):
        self.assertTrue(self.ev("GPL-2.0-only WITH Classpath-exception-2.0"))
        self.assertFalse(self.ev("GPL-2.0-only"))
        self.assertEqual(parse_expression("GPL-2.0-only WITH X")[2], "X")

    def test_syntax_errors(self):
        for bad in [
            "", "   ", "MIT AND", "OR MIT", "(MIT", "MIT)", "MIT MIT", "MIT WITH",
            "MIT XOR Apache-2.0", "MIT AND AND Apache-2.0", "()", "MIT $ BSD", "MIT WITH AND",
        ]:
            with self.subTest(bad=bad), self.assertRaises(LicenseExpressionError):
                parse_expression(bad)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = LicensePolicy(
            allowlist=["MIT", "Apache-2.0"],
            denylist=["AGPL-3.0-only"],
            copyleft_review=["GPL-3.0-only", "LGPL-2.1-only"],
            allowed_exceptions=["Classpath-exception-2.0"],
        )

    def decide(self, lic):
        return evaluate_components([{"name": "pkg", "license": lic}], self.policy).decisions[0]

    def test_pass(self):
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only").decision, "pass")
        self.assertEqual(self.decide("(MIT AND Apache-2.0)").decision, "pass")

    def test_fail_denied_and_unknown(self):
        d = self.decide("MIT AND AGPL-3.0-only")
        self.assertEqual(d.decision, "fail")
        self.assertIn("AGPL-3.0-only", d.reason)
        self.assertEqual(self.decide("Proprietary").decision, "fail")

    def test_review(self):
        self.assertEqual(self.decide("GPL-3.0-only").decision, "review")
        self.assertEqual(self.decide("GPL-3.0-only OR AGPL-3.0-only").decision, "review")
        self.assertEqual(self.decide("MIT AND LGPL-2.1-only").decision, "review")

    def test_with_exception_policy(self):
        self.assertEqual(self.decide("GPL-3.0-only WITH Classpath-exception-2.0").decision, "pass")
        self.assertEqual(self.decide("GPL-3.0-only WITH Other-exception").decision, "review")

    def test_fail_closed(self):
        self.assertEqual(self.decide("MIT AND").decision, "fail")
        self.assertEqual(self.decide(None).decision, "fail")
        self.assertEqual(self.decide("").decision, "fail")

    def test_result_aggregate(self):
        res = evaluate_components(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "GPL-3.0-only"},
                {"name": "c", "license": "AGPL-3.0-only"},
            ],
            self.policy,
        )
        self.assertFalse(res.ok)
        self.assertEqual([d.name for d in res.failed], ["c"])
        self.assertEqual([d.name for d in res.review], ["b"])


if __name__ == "__main__":
    unittest.main()
