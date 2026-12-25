import unittest

from repo_ready.license_gate_d25o3_198 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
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
        node = parse_expression("((MIT AND (Apache-2.0 OR ISC)) OR GPL-3.0-or-later)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("Apache-2.0"), License("ISC"))))),
                    License("GPL-3.0-or-later"),
                )
            ),
        )
        self.assertEqual(str(node), "MIT AND (Apache-2.0 OR ISC) OR GPL-3.0-or-later")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Or((License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT"))),
        )

    def test_plus_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        allowed = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND Apache-2.0", allowed))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND Apache-2.0", allowed))

    def test_case_insensitive_identifiers(self) -> None:
        self.assertTrue(evaluate_expression("mit AND apache-2.0", {"MIT", "Apache-2.0"}))

    def test_with_exception_matching(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, {expression}))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression("GPL-2.0-only", {expression}))

    def test_accepts_parsed_node(self) -> None:
        self.assertTrue(evaluate_expression(parse_expression("MIT OR ISC"), {"ISC"}))


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(expression)
        self.assertIn(fragment, str(ctx.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_symbolic_operator(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_missing_operand(self) -> None:
        self.assert_rejected("MIT AND", "expected license identifier at end")
        self.assert_rejected("OR MIT", "expected license identifier")
        self.assert_rejected("MIT AND OR ISC", "expected license identifier")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR ISC", "expected ')'")
        self.assert_rejected("MIT OR ISC)", "unexpected ')'")
        self.assert_rejected("()", "expected license identifier")

    def test_invalid_with(self) -> None:
        self.assert_rejected("(MIT OR ISC) WITH Foo-exception", "WITH must follow")
        self.assert_rejected("GPL-2.0-only WITH", "expected exception identifier")
        self.assert_rejected("GPL-2.0-only WITH Foo-exception WITH Bar", "unexpected 'WITH'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR GPL-2.0-only")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_inventory(
            [Component("ok", "MIT"), Component("bad", "MIT AND AGPL-3.0-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        (bad,) = report.by_decision("deny")
        self.assertEqual(bad.name, "bad")
        self.assertEqual(bad.reasons, ("AGPL-3.0-only is on the denylist",))

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([Component("lib", "MIT AND MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.decisions[0].reasons, ("MPL-2.0 requires copyleft review",))

    def test_or_picks_best_option(self) -> None:
        report = evaluate_inventory([Component("dual", "SSPL-1.0 OR MPL-2.0")], POLICY)
        self.assertEqual(report.decisions[0].decision, "review")

    def test_with_exception_full_term_overrides_bare_license(self) -> None:
        report = evaluate_inventory(
            [
                Component("jdk-lib", "GPL-2.0-only WITH Classpath-exception-2.0"),
                Component("other", "GPL-2.0-only WITH Autoconf-exception-2.0"),
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], ["allow", "review"])

    def test_unlisted_license_denied(self) -> None:
        report = evaluate_inventory([Component("mystery", "LicenseRef-Proprietary")], POLICY)
        self.assertEqual(report.decisions[0].decision, "deny")
        self.assertIn("not on any policy list", report.decisions[0].reasons[0])

    def test_malformed_expression_denied(self) -> None:
        report = evaluate_inventory([Component("broken", "MIT XOR ISC")], POLICY)
        decision = report.decisions[0]
        self.assertEqual(decision.decision, "deny")
        self.assertIn("invalid license expression", decision.reasons[0])
        self.assertFalse(report.passed)

    def test_overlapping_lists_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))


if __name__ == "__main__":
    unittest.main()
