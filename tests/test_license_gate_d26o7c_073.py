import unittest

from repo_ready.license_gate_d26o7c_073 import (
    FAIL,
    PASS,
    REVIEW,
    LicenseExpressionError,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)


class TestExpression(unittest.TestCase):
    def test_precedence(self) -> None:
        # AND binds tighter than OR: MIT OR (GPL AND BSD)
        self.assertEqual(
            parse_expression("MIT OR GPL-3.0 AND BSD-3-Clause"),
            ("OR", ("LIC", "MIT"), ("AND", ("LIC", "GPL-3.0"), ("LIC", "BSD-3-Clause"))),
        )
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0 AND BSD-3-Clause", ["MIT"]))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0) AND BSD-3-Clause", ["MIT"]))

    def test_nested(self) -> None:
        self.assertTrue(evaluate_expression("((A OR B) AND (C OR D))", ["B", "C"]))
        self.assertFalse(evaluate_expression("((A OR B) AND (C OR D))", ["B"]))

    def test_with(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            ("WITH", "GPL-2.0-only", "Classpath-exception-2.0"),
        )
        self.assertTrue(evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0",
            ["GPL-2.0-only WITH Classpath-exception-2.0"]))
        self.assertFalse(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", ["GPL-2.0-only"]))

    def test_syntax_errors(self) -> None:
        for bad in ["", "MIT AND", "(MIT", "MIT)", "AND MIT", "MIT OR OR Apache-2.0",
                    "MIT XOR GPL", "MIT and Apache-2.0", "MIT WITH", "(MIT) WITH X",
                    "MIT Apache-2.0", "MIT & X", "()"]:
            with self.assertRaises(LicenseExpressionError, msg=bad):
                parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def test_decisions(self) -> None:
        comps = [
            {"name": "a", "version": "1", "license": "MIT"},
            {"name": "b", "version": "1", "license": "GPL-3.0-only"},
            {"name": "c", "version": "1", "license": "MIT OR AGPL-3.0-only"},
            {"name": "d", "version": "1", "license": "MIT AND AGPL-3.0-only"},
            {"name": "e", "version": "1", "license": "Weird-1.0"},
            {"name": "f", "version": "1", "license": "MIT AND"},
            {"name": "g", "version": "1"},
        ]
        rep = evaluate_components(
            comps, allowlist=["MIT"], denylist=["AGPL-3.0-only"], copyleft=["GPL-3.0-only"]
        )
        got = {d.name: d.status for d in rep.decisions}
        self.assertEqual(got, {"a": PASS, "b": REVIEW, "c": PASS, "d": FAIL,
                               "e": FAIL, "f": FAIL, "g": FAIL})
        self.assertFalse(rep.passed)
        self.assertTrue(rep.needs_review)

    def test_malformed_inventory(self) -> None:
        for bad in [
            {"version": "1", "license": "MIT"},
            {"name": "a", "license": "MIT"},
            {"name": 5, "version": "1", "license": "MIT"},
            {"name": "a", "version": "1", "license": "MIT", "extra": 1},
            "not-a-mapping",
        ]:
            with self.assertRaises(LicenseExpressionError):
                evaluate_components([bad], allowlist=["MIT"])

    def test_all_pass(self) -> None:
        rep = evaluate_components([{"name": "a", "version": "1", "license": "MIT"}], allowlist=["mit"])
        self.assertTrue(rep.passed)
        self.assertFalse(rep.needs_review)


if __name__ == "__main__":
    unittest.main()
