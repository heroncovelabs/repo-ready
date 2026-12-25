import unittest

from repo_ready.license_gate_d25o4_098 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrExpression(
                LicenseTerm("MIT"),
                AndExpression(LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause")),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndExpression(
                OrExpression(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                LicenseTerm("BSD-3-Clause"),
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-3.0-or-later)")
        self.assertEqual(
            str(tree), "((MIT AND (ISC OR Zlib)) OR GPL-3.0-or-later)"
        )

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            OrExpression(
                LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")
            ),
        )

    def test_license_ref_and_plus(self) -> None:
        tree = parse_expression("LicenseRef-Custom AND GPL-2.0+")
        self.assertEqual(tree, AndExpression(LicenseTerm("LicenseRef-Custom"), LicenseTerm("GPL-2.0+")))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(text)
        self.assertIn(fragment, str(ctx.exception))

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "unexpected end")

    def test_leading_operator(self) -> None:
        self.assertRejected("OR MIT", "expected license identifier")

    def test_unclosed_parenthesis(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "expected ')'")

    def test_unbalanced_closing_parenthesis(self) -> None:
        self.assertRejected("MIT)", "unbalanced ')'")

    def test_missing_exception(self) -> None:
        self.assertRejected("GPL-2.0-only WITH", "exception identifier")

    def test_invalid_character(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "invalid character '&'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND Apache-2.0", accepted))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND Apache-2.0", accepted))

    def test_with_exception_matches_full_term_or_bare_license(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, {"gpl-2.0-only with classpath-exception-2.0"}))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression(expression, {"MIT"}))

    def test_malformed_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestEvaluateInventory(unittest.TestCase):
    def _decisions(self, components) -> dict[str, str]:
        report = evaluate_inventory(components, POLICY)
        return {item.component.name: item.decision for item in report.decisions}

    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                Component("a", "MIT"),
                {"name": "b", "license": "Apache-2.0 AND (BSD-3-Clause OR GPL-2.0-only)", "version": "1.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual(report.decisions[1].component.version, "1.0")
        self.assertEqual(report.decisions[1].licenses, ("Apache-2.0", "BSD-3-Clause"))

    def test_denylist_fails(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "MIT AND AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        denied = report.by_decision("deny")
        self.assertEqual([item.component.name for item in denied], ["b"])
        self.assertIn("AGPL-3.0-only", denied[0].reason)

    def test_or_picks_best_option(self) -> None:
        self.assertEqual(self._decisions([Component("a", "AGPL-3.0-only OR MIT")]), {"a": "allow"})

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([Component("a", "GPL-3.0-or-later"), Component("b", "MIT")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reason, "copyleft license requires review: GPL-3.0-or-later")

    def test_exception_overrides_copyleft_review(self) -> None:
        decisions = self._decisions(
            [
                Component("with", "GPL-2.0-only WITH Classpath-exception-2.0"),
                Component("without", "GPL-2.0-only"),
            ]
        )
        self.assertEqual(decisions, {"with": "allow", "without": "review"})

    def test_denylist_takes_precedence_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        report = evaluate_inventory([Component("a", "MIT")], policy)
        self.assertEqual(report.status, "deny")

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(self._decisions([Component("a", "LicenseRef-Mystery")]), {"a": "deny"})

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory([Component("a", "MIT XOR Apache-2.0")], POLICY)
        self.assertEqual(report.status, "deny")
        self.assertIn("malformed license expression", report.decisions[0].reason)

    def test_missing_license_fails_closed(self) -> None:
        report = evaluate_inventory([{"name": "a"}, Component("b", "  ")], POLICY)
        self.assertEqual([item.decision for item in report.decisions], ["deny", "deny"])
        self.assertEqual(report.decisions[0].reason, "no license declared")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
