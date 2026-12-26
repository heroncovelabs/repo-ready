import unittest

from repo_ready.license_gate_d26o7a_134 import (
    ALLOW,
    DENY,
    REVIEW,
    BinaryExpr,
    LicenseExpressionError,
    LicenseId,
    LicensePolicy,
    WithExpr,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=[
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "GPL-2.0-only WITH Classpath-exception-2.0",
    ],
    deny=["AGPL-3.0-only"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-3.0-only"],
)


class TestParse(unittest.TestCase):
    def test_single(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseId("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(tree.op, "OR")
        self.assertIsInstance(tree.operands[1], BinaryExpr)
        self.assertEqual(tree.operands[1].op, "AND")

    def test_parentheses_override(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only")
        self.assertEqual(tree.op, "AND")
        self.assertEqual(tree.operands[0].op, "OR")

    def test_with(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            tree, WithExpr(LicenseId("GPL-2.0-only"), "Classpath-exception-2.0")
        )

    def test_nested(self) -> None:
        parse_expression("((MIT))")
        parse_expression("(MIT AND (Apache-2.0 OR (BSD-3-Clause AND GPL-2.0+)))")

    def test_syntax_errors(self) -> None:
        for bad in [
            "",
            "   ",
            "MIT AND",
            "AND MIT",
            "MIT OR OR Apache-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT WITH",
            "WITH Foo",
            "(MIT OR Apache-2.0) WITH Foo",
            "MIT WITH AND",
            "MIT & Apache-2.0",
            "MIT WITH Foo WITH Bar",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def ev(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)

    def test_leaves(self) -> None:
        self.assertEqual(self.ev("MIT"), ALLOW)
        self.assertEqual(self.ev("mit"), ALLOW)
        self.assertEqual(self.ev("GPL-3.0-only"), REVIEW)
        self.assertEqual(self.ev("AGPL-3.0-only"), DENY)
        self.assertEqual(self.ev("Unknown-1.0"), DENY)

    def test_or_picks_best(self) -> None:
        self.assertEqual(self.ev("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.ev("AGPL-3.0-only OR GPL-3.0-only"), REVIEW)

    def test_and_picks_worst(self) -> None:
        self.assertEqual(self.ev("MIT AND GPL-3.0-only"), REVIEW)
        self.assertEqual(self.ev("MIT AND AGPL-3.0-only"), DENY)

    def test_precedence(self) -> None:
        self.assertEqual(self.ev("MIT OR AGPL-3.0-only AND AGPL-3.0-only"), ALLOW)
        self.assertEqual(self.ev("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), DENY)

    def test_with_exception(self) -> None:
        self.assertEqual(self.ev("GPL-2.0-only"), REVIEW)
        self.assertEqual(self.ev("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.ev("GPL-2.0-only WITH Other-exception"), REVIEW)
        self.assertEqual(self.ev("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_string_input_and_error(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY), ALLOW)
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT XOR X", POLICY)


class TestGate(unittest.TestCase):
    def test_pass(self) -> None:
        res = evaluate_components(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "license": "MIT OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(res.passed)
        self.assertEqual([d.decision for d in res.decisions], [ALLOW, ALLOW])

    def test_fail_and_review(self) -> None:
        res = evaluate_components(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-3.0-only"},
                {"name": "c", "license": "AGPL-3.0-only"},
                {"name": "d", "license": "MIT AND"},
                {"name": "e"},
            ],
            POLICY,
        )
        self.assertFalse(res.passed)
        self.assertEqual([d.name for d in res.needs_review], ["b"])
        self.assertEqual([d.name for d in res.denied], ["c", "d", "e"])
        self.assertIn("invalid license expression", res.decisions[3].reason)
        self.assertIn("missing", res.decisions[4].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
