import unittest

from repo_ready.license_gate_m23_a04 import (
    ALLOW,
    DENY,
    REVIEW,
    BinOp,
    License,
    LicenseExpressionError,
    Policy,
    evaluate_inventory,
    evaluate_node,
    parse_expression,
)

POLICY = Policy.build(
    allowlist=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only"],
    copyleft_review=["GPL-3.0-only", "GPL-2.0-only"],
)


def decide(expr):
    return evaluate_node(parse_expression(expr), POLICY)[0]


class ParseTests(unittest.TestCase):
    def test_precedence_and_binds_tighter(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            BinOp("OR", License("MIT"), BinOp("AND", License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses(self):
        node = parse_expression("(MIT OR Apache-2.0) AND (ISC OR (BSD-2-Clause))")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.right.op, "OR")

    def test_with(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_syntax_errors(self):
        for bad in ["", "   ", "MIT AND", "AND MIT", "(MIT", "MIT)", "MIT Apache-2.0",
                    "MIT & ISC", "MIT || ISC", "MIT XOR ISC", "MIT WITH", "()",
                    "(MIT) WITH Foo", "MIT WITH A WITH B", "MIT OR OR ISC", "MIT WITH AND"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)

    def test_non_string(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class EvalTests(unittest.TestCase):
    def test_or_picks_best_and_picks_worst(self):
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only AND MIT"), DENY)
        self.assertEqual(decide("MIT AND GPL-3.0-only"), REVIEW)
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND GPL-3.0-only"), ALLOW)
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND GPL-3.0-only"), REVIEW)

    def test_with_exception(self):
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("GPL-2.0-only WITH Other-exception"), REVIEW)

    def test_unlisted_denied(self):
        self.assertEqual(decide("Unknown-1.0"), DENY)


class InventoryTests(unittest.TestCase):
    def test_inventory(self):
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "GPL-3.0-only"},
                {"name": "c", "version": "3", "license": "AGPL-3.0-only"},
                {"name": "d", "version": "4", "license": "MIT &&"},
                {"name": "e", "version": "5"},
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW, DENY, DENY, DENY])
        self.assertFalse(report.passed)
        self.assertEqual(len(report.by_decision(DENY)), 3)
        self.assertIn("invalid license expression", report.decisions[3].reason)

    def test_pass(self):
        report = evaluate_inventory([{"name": "a", "version": "1", "license": "MIT OR GPL-3.0-only"}], POLICY)
        self.assertTrue(report.passed)


if __name__ == "__main__":
    unittest.main()
