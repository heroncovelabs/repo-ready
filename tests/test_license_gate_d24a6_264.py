import unittest

from repo_ready.license_gate_d24a6_264 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseNode,
    LicensePolicy,
    LicenseSyntaxError,
    OrNode,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "GPL-2.0-only WITH Classpath-exception-2.0",
        "LGPL-3.0-only",
    },
    denylist={"AGPL-3.0-only"},
    review={"LGPL-3.0-only", "GPL-2.0-only"},
)


class ParseTests(unittest.TestCase):
    def test_precedence_and_over_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode(
                (
                    LicenseNode("MIT"),
                    AndNode((LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("(MIT OR (Apache-2.0)) AND BSD-3-Clause")
        self.assertIsInstance(node, AndNode)
        self.assertIsInstance(node.operands[0], OrNode)

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node.operands[0], LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_syntax_errors(self) -> None:
        bad_inputs = [
            "", "   ", "MIT AND", "OR MIT", "(MIT", "MIT)", "MIT XOR Apache-2.0",
            "MIT Apache-2.0", "MIT WITH", "MIT WITH AND", "MIT & BSD", "()",
            "(MIT) WITH x", "MIT AND AND ISC", "mit and isc",
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseSyntaxError):
                    parse_expression(bad)


class EvaluateTests(unittest.TestCase):
    def test_or_takes_best(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY)[0], ALLOW)

    def test_and_takes_worst(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY)[0], DENY)
        self.assertEqual(evaluate_expression("MIT AND LGPL-3.0-only", POLICY)[0], REVIEW)

    def test_nested_precedence(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only AND GPL-3.0-only", POLICY)[0], ALLOW
        )
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND LGPL-3.0-only", POLICY)[0], REVIEW
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0], ALLOW
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY)[0], DENY
        )

    def test_waiving_exception(self) -> None:
        policy = LicensePolicy(
            review={"GPL-2.0-only"}, waiving_exceptions={"Classpath-exception-2.0"}
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy)[0], REVIEW)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)[0], ALLOW
        )

    def test_case_insensitive_and_unlisted(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("Zlib", POLICY)[0], DENY)
        self.assertEqual(evaluate_expression("Zlib", LicensePolicy())[0], ALLOW)


class InventoryTests(unittest.TestCase):
    def test_pass(self) -> None:
        result = evaluate_inventory({"a": "MIT", "b": "Apache-2.0 OR GPL-3.0-only"}, POLICY)
        self.assertTrue(result.passed)

    def test_fail_with_per_component_decisions(self) -> None:
        result = evaluate_inventory(
            {"a": "MIT", "b": "AGPL-3.0-only", "c": "LGPL-3.0-only", "d": "MIT AND", "e": None},
            POLICY,
        )
        self.assertFalse(result.passed)
        got = {d.name: d.decision for d in result.decisions}
        self.assertEqual(got, {"a": ALLOW, "b": DENY, "c": REVIEW, "d": DENY, "e": DENY})
        self.assertEqual([d.name for d in result.needs_review], ["c"])
        self.assertIn("invalid", result.decisions[3].reason)


if __name__ == "__main__":
    unittest.main()
