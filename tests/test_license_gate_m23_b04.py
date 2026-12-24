import unittest

from repo_ready.license_gate_m23_b04 import (
    ALLOW,
    DENY,
    REVIEW,
    BinOp,
    License,
    LicenseExpressionError,
    Policy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)


class TestParse(unittest.TestCase):
    def test_precedence_and_over_or(self) -> None:
        t = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(t.op, "OR")
        self.assertIsInstance(t.right, BinOp)
        self.assertEqual(t.right.op, "AND")

    def test_nested_parens(self) -> None:
        t = parse_expression("(MIT OR (ISC AND Zlib)) AND BSD-2-Clause")
        self.assertEqual(t.op, "AND")
        self.assertEqual(t.left.op, "OR")

    def test_with(self) -> None:
        t = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(t, License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_syntax_errors(self) -> None:
        for bad in ["", "  ", "(MIT", "MIT)", "MIT AND", "AND MIT", "MIT OR OR ISC",
                    "MIT XOR ISC", "MIT WITH", "(MIT) WITH X", "MIT ISC", "MIT & ISC",
                    "MIT and ISC", "MIT WITH AND", "()"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.p = Policy.build(allowlist=["MIT", "Apache-2.0"], denylist=["WTFPL"])

    def ev(self, s: str) -> str:
        return evaluate_expression(parse_expression(s), self.p)[0]

    def test_or_and(self) -> None:
        self.assertEqual(self.ev("MIT OR WTFPL"), ALLOW)
        self.assertEqual(self.ev("MIT AND WTFPL"), DENY)
        self.assertEqual(self.ev("GPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.ev("GPL-3.0-only AND MIT"), REVIEW)
        self.assertEqual(self.ev("(MIT OR WTFPL) AND Apache-2.0"), ALLOW)

    def test_with_exception(self) -> None:
        self.assertEqual(self.ev("GPL-2.0-only WITH Classpath-exception-2.0"), REVIEW)
        p = Policy.build(allowlist=["GPL-2.0-only WITH Classpath-exception-2.0"])
        d, _ = evaluate_expression(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), p
        )
        self.assertEqual(d, ALLOW)

    def test_direct_policy_construction(self) -> None:
        p = Policy(allowlist=frozenset({"MIT"}), denylist=frozenset({"WTFPL"}))
        self.assertEqual(evaluate_expression(parse_expression("MIT"), p)[0], ALLOW)
        d, r = evaluate_expression(parse_expression("WTFPL"), p)
        self.assertEqual((d, r), (DENY, ["WTFPL is denylisted"]))

    def test_unknown_denied(self) -> None:
        self.assertEqual(self.ev("Foo-1.0"), DENY)

    def test_inventory(self) -> None:
        r = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"},
             {"name": "b", "version": "2", "license": "MIT AND WTFPL"}],
            self.p,
        )
        self.assertFalse(r.passed)
        self.assertEqual([c.decision for c in r.decisions], [ALLOW, DENY])
        ok = evaluate_inventory([{"name": "a", "license": "MIT"}], self.p)
        self.assertTrue(ok.passed)

    def test_inventory_malformed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_inventory([{"name": "a", "license": "MIT AND"}], self.p)
        with self.assertRaises(LicenseExpressionError):
            evaluate_inventory([{"name": "a"}], self.p)


if __name__ == "__main__":
    unittest.main()
