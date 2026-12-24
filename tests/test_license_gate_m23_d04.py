import unittest

from repo_ready.license_gate_m23_d04 import (
    ALLOW,
    DENY,
    REVIEW,
    BinOp,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "GPL-2.0 WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0", "GPL-3.0"},
    copyleft_review={"LGPL-3.0", "MPL-2.0"},
)


class TestParse(unittest.TestCase):
    def test_precedence_and_binds_tighter(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0")
        self.assertEqual(
            node,
            BinOp("OR", License("MIT"), BinOp("AND", License("Apache-2.0"), License("GPL-3.0"))),
        )

    def test_parentheses(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND GPL-3.0")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.left.op, "OR")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0 WITH Classpath-exception-2.0"),
            License("GPL-2.0", "Classpath-exception-2.0"),
        )

    def test_syntax_errors(self) -> None:
        bad_inputs = [
            "", "   ", "MIT AND", "OR MIT", "(MIT", "MIT)", "MIT XOR GPL-3.0",
            "MIT Apache-2.0", "MIT WITH", "MIT WITH AND", "()",
            "MIT AND OR GPL-3.0", "MIT$", "MIT WITH (X)", None,
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_or_picks_best(self) -> None:
        self.assertEqual(evaluate_expression("GPL-3.0 OR MIT", POLICY), ALLOW)

    def test_and_picks_worst(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0", POLICY), DENY)
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY), REVIEW)

    def test_nested(self) -> None:
        self.assertEqual(evaluate_expression("(GPL-3.0 OR MPL-2.0) AND MIT", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT OR GPL-3.0 AND AGPL-3.0", POLICY), ALLOW)

    def test_with_exception(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0 WITH Classpath-exception-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0 WITH Other-exception", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("GPL-3.0 WITH Foo-exception", POLICY), DENY)

    def test_unlisted_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("Zlib", POLICY), REVIEW)


class TestInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "MIT OR GPL-3.0"}], POLICY
        )
        self.assertTrue(report.passed)

    def test_fail_with_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0"},
                {"name": "c", "license": "LGPL-3.0"},
                {"name": "d", "license": "MIT AND"},
                {"name": "e"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.denied], ["b", "d", "e"])
        self.assertEqual([d.name for d in report.needs_review], ["c"])
        self.assertIn("invalid", report.decisions[3].reason)


if __name__ == "__main__":
    unittest.main()
