import unittest

from repo_ready.license_gate_d24e1_264 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"SSPL-1.0", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-3.0-only)")
        self.assertEqual(
            tree,
            Or((And((License("MIT"), Or((License("ISC"), License("Zlib"))))), License("GPL-3.0-only"))),
        )
        self.assertEqual(str(tree), "MIT AND (ISC OR Zlib) OR GPL-3.0-only")

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(tree, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))))

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(parse_expression("LicenseRef-acme-1"), License("LicenseRef-acme-1"))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT",
            "MIT)",
            "()",
            "MIT AND AND ISC",
            "MIT WITH",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH (ISC)",
            "MIT/ISC",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR ISC", "MIT and ISC", "MIT & ISC", "MIT ISC", "MIT or ISC"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR ISC")


class TestSatisfies(unittest.TestCase):
    def test_nested_and_or(self) -> None:
        expression = "MIT AND (ISC OR GPL-3.0-only)"
        self.assertTrue(satisfies(expression, {"mit", "ISC"}))
        self.assertFalse(satisfies(expression, {"ISC", "GPL-3.0-only"}))
        self.assertTrue(satisfies("MIT OR ISC AND Zlib", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR ISC) AND Zlib", {"MIT"}))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expression, {"Classpath-exception-2.0"}))


class TestPolicyGate(unittest.TestCase):
    def decide(self, expression: str) -> str:
        return evaluate_component(Component("pkg", expression), POLICY).decision

    def test_term_decisions(self) -> None:
        self.assertEqual(self.decide("MIT"), "allow")
        self.assertEqual(self.decide("apache-2.0"), "allow")
        self.assertEqual(self.decide("GPL-3.0-only"), "review")
        self.assertEqual(self.decide("SSPL-1.0"), "deny")
        self.assertEqual(self.decide("WTFPL"), "deny")

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self.decide("SSPL-1.0 OR MIT"), "allow")
        self.assertEqual(self.decide("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(self.decide("MIT AND (SSPL-1.0 OR GPL-3.0-only)"), "review")
        self.assertEqual(self.decide("MIT OR GPL-3.0-only AND SSPL-1.0"), "allow")
        self.assertEqual(self.decide("(MIT OR GPL-3.0-only) AND SSPL-1.0"), "deny")

    def test_with_exception_policy(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self.decide("GPL-2.0-only WITH Autoconf-exception-2.0"), "review")
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_reasons(self) -> None:
        result = evaluate_component(Component("pkg", "MIT AND GPL-3.0-only"), POLICY)
        self.assertEqual(result.reasons, ("MIT is allowlisted", "GPL-3.0-only is subject to copyleft review"))
        unknown = evaluate_component(Component("pkg", "WTFPL"), POLICY)
        self.assertEqual(unknown.reasons, ("WTFPL is not on the allowlist",))

    def test_malformed_expression_is_denied(self) -> None:
        result = evaluate_component(Component("pkg", "MIT XOR ISC"), POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertIn("invalid license expression", result.reasons[0])
        self.assertEqual(self.decide(""), "deny")

    def test_inventory_pass(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-3.0-only")], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])

    def test_inventory_review(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual([item.component.name for item in report.needs_review], ["b"])

    def test_inventory_fail(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "GPL-3.0-only"), Component("c", "SSPL-1.0"), Component("d", "MIT (")],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual([item.component.name for item in report.denied], ["c", "d"])
        self.assertEqual([item.component.name for item in report.needs_review], ["b"])


if __name__ == "__main__":
    unittest.main()
