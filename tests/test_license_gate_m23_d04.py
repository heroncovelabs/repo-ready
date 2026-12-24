import unittest

from repo_ready.license_gate_m23_d04 import (
    ALLOWED,
    DENIED,
    INVALID,
    REVIEW,
    BinOp,
    License,
    LicenseExpressionError,
    Policy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)


class TestParser(unittest.TestCase):
    def test_precedence(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only")
        self.assertEqual(node.op, "OR")
        self.assertIsInstance(node.right, BinOp)
        self.assertEqual(node.right.op, "AND")

    def test_nested(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(node.op, "AND")
        ok = {"mit", "isc", "zlib"}
        self.assertFalse(evaluate_expression(node, lambda l: l.id.lower() in {"mit"}))
        self.assertTrue(evaluate_expression(node, lambda l: l.id.lower() in ok))

    def test_with(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_errors(self) -> None:
        for bad in ["", "  ", "MIT AND", "(MIT", "MIT)", "MIT XOR ISC", "MIT and ISC",
                    "AND MIT", "MIT WITH", "MIT WITH (X)", "MIT ISC", "()", "MIT $", "MIT OR OR ISC"]:
            with self.subTest(bad=bad), self.assertRaises(LicenseExpressionError):
                parse_expression(bad)


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = Policy.build(
            allowlist=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
            denylist=["AGPL-3.0-only"],
            copyleft=["GPL-3.0-only", "GPL-2.0-only"],
        )

    def status(self, expr):
        return evaluate_inventory({"p": expr}, self.policy).decisions[0].status

    def test_statuses(self) -> None:
        self.assertEqual(self.status("MIT"), ALLOWED)
        self.assertEqual(self.status("MIT AND AGPL-3.0-only"), DENIED)
        self.assertEqual(self.status("AGPL-3.0-only OR MIT"), ALLOWED)
        self.assertEqual(self.status("GPL-3.0-only OR AGPL-3.0-only"), REVIEW)
        self.assertEqual(self.status("WTFPL"), DENIED)
        self.assertEqual(self.status("GPL-2.0-only WITH Other-exception"), REVIEW)

    def test_invalid_fail_closed(self) -> None:
        result = evaluate_inventory([("a", "MIT"), ("b", "MIT XOR ISC"), ("c", None)], self.policy)
        self.assertFalse(result.passed)
        self.assertEqual([d.status for d in result.decisions], [ALLOWED, INVALID, INVALID])

    def test_pass(self) -> None:
        self.assertTrue(evaluate_inventory({"a": "MIT", "b": "Apache-2.0"}, self.policy).passed)

    def test_no_allowlist(self) -> None:
        self.assertEqual(
            evaluate_inventory({"a": "Foo"}, Policy.build()).decisions[0].status, ALLOWED
        )


if __name__ == "__main__":
    unittest.main()
