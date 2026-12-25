import unittest

from repo_ready.license_gate_d25o4_058 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.create(
    allow=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["Proprietary"],
    copyleft_review=["GPL-3.0-only", "GPL-2.0-only"],
)


class TestParse(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(
            parse_expression("A OR B AND C"), Or(License("A"), And(License("B"), License("C")))
        )

    def test_nested(self):
        self.assertEqual(
            parse_expression("(A OR B) AND C"), And(Or(License("A"), License("B")), License("C"))
        )

    def test_with(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_syntax_errors(self):
        for bad in ["", "MIT AND", "AND MIT", "(MIT", "MIT)", "MIT XOR BSD", "MIT WITH",
                    "MIT OR OR BSD", "MIT $", "MIT BSD", "()", "MIT WITH AND"]:
            with self.subTest(bad=bad), self.assertRaises(LicenseExpressionError):
                parse_expression(bad)


class TestEvaluate(unittest.TestCase):
    def test_or_and(self):
        self.assertEqual(evaluate_expression("MIT OR Proprietary", POLICY), "allow")
        self.assertEqual(evaluate_expression("MIT AND Proprietary", POLICY), "deny")
        self.assertEqual(evaluate_expression("MIT OR Proprietary AND Foo", POLICY), "allow")
        self.assertEqual(evaluate_expression("(MIT OR Foo) AND Apache-2.0", POLICY), "allow")
        self.assertEqual(evaluate_expression("(Proprietary OR Foo) AND MIT", POLICY), "unknown")

    def test_with_exception(self):
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), "allow"
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY), "review")


class TestInventory(unittest.TestCase):
    def test_pass_and_fail(self):
        ok = evaluate_inventory([{"name": "a", "version": "1", "license": "MIT"}], POLICY)
        self.assertTrue(ok.passed)
        rep = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "Proprietary"},
                {"name": "c", "license": "GPL-3.0-only"},
                {"name": "d", "license": "MIT AND"},
                {"name": "e"},
            ],
            POLICY,
        )
        self.assertFalse(rep.passed)
        self.assertEqual(
            [d.decision for d in rep.decisions], ["pass", "fail", "review", "fail", "fail"]
        )
        self.assertEqual([d.name for d in rep.failed], ["b", "d", "e"])
        self.assertEqual([d.name for d in rep.review], ["c"])


if __name__ == "__main__":
    unittest.main()
