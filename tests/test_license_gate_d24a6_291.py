import unittest

from repo_ready.license_gate_d24a6_291 import (
    And,
    License,
    LicenseSyntaxError,
    Or,
    Policy,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)


class TestParse(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            Or(License("MIT"), And(License("Apache-2.0"), License("GPL-3.0-only"))),
        )

    def test_nested(self):
        self.assertEqual(
            parse_expression("(MIT OR BSD-3-Clause) AND ISC"),
            And(Or(License("MIT"), License("BSD-3-Clause")), License("ISC")),
        )

    def test_with(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_syntax_errors(self):
        for bad in ["", "MIT AND", "(MIT", "MIT)", "MIT XOR ISC", "AND MIT",
                    "MIT WITH", "MIT MIT", "()", "MIT $"]:
            with self.assertRaises(LicenseSyntaxError, msg=bad):
                parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.p = Policy.build(
            allow=["MIT", "Apache-2.0", "GPL-3.0-only"], deny=["AGPL-3.0-only"]
        )

    def test_pass(self):
        self.assertEqual(evaluate_component("a", "MIT AND Apache-2.0", self.p).status, "pass")

    def test_or_picks_best(self):
        self.assertEqual(evaluate_component("a", "GPL-3.0-only OR MIT", self.p).status, "pass")

    def test_and_picks_worst(self):
        self.assertEqual(evaluate_component("a", "GPL-3.0-only AND MIT", self.p).status, "review")

    def test_deny_and_unknown(self):
        self.assertEqual(evaluate_component("a", "AGPL-3.0-only", self.p).status, "fail")
        self.assertEqual(evaluate_component("a", "Zlib", self.p).status, "fail")

    def test_invalid_fails_closed(self):
        self.assertEqual(evaluate_component("a", "MIT XOR ISC", self.p).status, "fail")

    def test_inventory(self):
        r = evaluate_inventory({"x": "MIT", "y": "Zlib", "z": "GPL-3.0-only"}, self.p)
        self.assertFalse(r.passed)
        self.assertEqual([d.name for d in r.failed], ["y"])
        self.assertEqual([d.name for d in r.review], ["z"])

    def test_exception(self):
        p = Policy.build(allow=["GPL-2.0-only"], allow_exceptions=["Classpath-exception-2.0"])
        ok = evaluate_component("a", "GPL-2.0-only WITH Classpath-exception-2.0", p)
        bad = evaluate_component("a", "GPL-2.0-only WITH Other-exception", p)
        self.assertEqual(ok.status, "pass")
        self.assertEqual(bad.status, "fail")


if __name__ == "__main__":
    unittest.main()
