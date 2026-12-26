import unittest

from repo_ready.license_gate_d26o8b_034 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    Component,
    LicensePolicy,
    LicenseRef,
    OrExpr,
    SpdxExpressionError,
    SpdxSyntaxError,
    SpdxUnknownOperatorError,
    WithExpr,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)


PERMISSIVE = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"SSPL-1.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseRef("MIT"))

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseRef("GPL-2.0", or_later=True))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR GPL-2.0-only AND Apache-2.0")
        self.assertEqual(
            node,
            OrExpr(
                (
                    LicenseRef("MIT"),
                    AndExpr((LicenseRef("GPL-2.0-only"), LicenseRef("Apache-2.0"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR GPL-2.0-only) AND Apache-2.0")
        self.assertEqual(
            node,
            AndExpr(
                (
                    OrExpr((LicenseRef("MIT"), LicenseRef("GPL-2.0-only"))),
                    LicenseRef("Apache-2.0"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("MIT AND ((BSD-3-Clause OR ISC) AND (Apache-2.0 OR MPL-2.0))")
        self.assertIsInstance(node, AndExpr)
        self.assertEqual(node.terms[0], LicenseRef("MIT"))
        inner = node.terms[1]
        self.assertIsInstance(inner, AndExpr)
        self.assertEqual(inner.terms[0], OrExpr((LicenseRef("BSD-3-Clause"), LicenseRef("ISC"))))

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithExpr(LicenseRef("GPL-2.0-only"), "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        node = parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node,
            AndExpr(
                (
                    LicenseRef("MIT"),
                    WithExpr(LicenseRef("GPL-2.0-only"), "Classpath-exception-2.0"),
                )
            ),
        )

    def test_chained_and_is_flat(self) -> None:
        node = parse_expression("A AND B AND C")
        self.assertEqual(len(node.terms), 3)


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, text: str) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_dangling_operator(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")

    def test_missing_closing_paren(self) -> None:
        self.assertSyntaxError("(MIT OR ISC")

    def test_unbalanced_closing_paren(self) -> None:
        self.assertSyntaxError("MIT)")

    def test_empty_parens(self) -> None:
        self.assertSyntaxError("()")

    def test_with_without_exception(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND MIT")

    def test_with_on_compound_expression(self) -> None:
        self.assertSyntaxError("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_invalid_characters(self) -> None:
        self.assertSyntaxError("MIT&ISC")

    def test_non_string(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_syntax_error_is_expression_error(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            parse_expression("MIT AND")


class TestUnknownOperators(unittest.TestCase):
    def test_unknown_infix_operator(self) -> None:
        with self.assertRaises(SpdxUnknownOperatorError):
            parse_expression("MIT XOR ISC")

    def test_lowercase_operator_rejected(self) -> None:
        with self.assertRaises(SpdxUnknownOperatorError):
            parse_expression("MIT and ISC")

    def test_unknown_operator_is_expression_error(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            parse_expression("MIT NOT ISC")


class TestEvaluation(unittest.TestCase):
    def test_allowed_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT", PERMISSIVE), ALLOW)

    def test_unlisted_license_denied(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL", PERMISSIVE), DENY)

    def test_denylisted_license_denied(self) -> None:
        self.assertEqual(evaluate_expression("SSPL-1.0", PERMISSIVE), DENY)

    def test_and_requires_all_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", PERMISSIVE), ALLOW)
        self.assertEqual(evaluate_expression("MIT AND WTFPL", PERMISSIVE), DENY)

    def test_or_requires_one_term(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL OR MIT", PERMISSIVE), ALLOW)
        self.assertEqual(evaluate_expression("WTFPL OR SSPL-1.0", PERMISSIVE), DENY)

    def test_nested_precedence_evaluation(self) -> None:
        # MIT OR (GPL AND Apache): MIT alone satisfies the policy.
        self.assertEqual(
            evaluate_expression("MIT OR GPL-2.0-only AND WTFPL", PERMISSIVE), ALLOW
        )
        # (MIT OR WTFPL) AND WTFPL: WTFPL is required and denied.
        self.assertEqual(
            evaluate_expression("(MIT OR WTFPL) AND WTFPL", PERMISSIVE), DENY
        )

    def test_with_exception_allowlisted(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", PERMISSIVE),
            ALLOW,
        )

    def test_with_exception_not_allowlisted_is_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Bison-exception-2.2", PERMISSIVE),
            DENY,
        )

    def test_denied_exception_denies_license(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"GPL-2.0-only"}),
            denylist=frozenset({"Bison-exception-2.2"}),
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Bison-exception-2.2", policy), DENY
        )

    def test_comparison_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", PERMISSIVE), ALLOW)

    def test_copyleft_requires_review(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT", "GPL-3.0-only"}))
        self.assertEqual(evaluate_expression("GPL-3.0-only", policy), REVIEW)
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0-only", policy), REVIEW)
        # An OR with a clean permissive alternative does not need review.
        self.assertEqual(evaluate_expression("MIT OR GPL-3.0-only", policy), ALLOW)

    def test_copyleft_review_can_be_overridden_by_full_exception_allowlist(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", PERMISSIVE),
            ALLOW,
        )

    def test_deny_beats_review_in_and(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"GPL-3.0-only"}))
        self.assertEqual(evaluate_expression("GPL-3.0-only AND WTFPL", policy), DENY)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            evaluate_expression("MIT OR", PERMISSIVE)


class TestComponentPolicy(unittest.TestCase):
    def test_allowed_component(self) -> None:
        decision = evaluate_component(Component("requests", "2.31.0", "Apache-2.0"), PERMISSIVE)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.name, "requests")
        self.assertEqual(decision.version, "2.31.0")

    def test_denied_component(self) -> None:
        decision = evaluate_component(Component("bad", "1.0", "SSPL-1.0"), PERMISSIVE)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("violates policy", decision.reason)

    def test_review_component(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"GPL-3.0-only"}))
        decision = evaluate_component(Component("gplpkg", "2.0", "GPL-3.0-only"), policy)
        self.assertEqual(decision.decision, REVIEW)

    def test_missing_license_denied(self) -> None:
        for value in (None, "", "   "):
            decision = evaluate_component(Component("x", "1", value), PERMISSIVE)
            self.assertEqual(decision.decision, DENY)
            self.assertEqual(decision.reason, "no license declared")

    def test_malformed_license_fails_closed(self) -> None:
        decision = evaluate_component(Component("x", "1", "MIT XOR ISC"), PERMISSIVE)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("invalid license expression", decision.reason)
        self.assertIn("XOR", decision.reason)

    def test_inventory_passes_only_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                Component("a", "1", "MIT"),
                Component("b", "2", "Apache-2.0 OR BSD-3-Clause"),
            ],
            PERMISSIVE,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.by_decision(DENY), ())

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1", "MIT"),
                Component("bad", "2", "SSPL-1.0"),
                Component("unknown", "3", None),
            ],
            PERMISSIVE,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.by_decision(DENY)], ["bad", "unknown"])
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, DENY, DENY])

    def test_inventory_review_fails_gate(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"GPL-3.0-only"}))
        report = evaluate_inventory([Component("g", "1", "GPL-3.0-only")], policy)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.by_decision(REVIEW)), 1)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], PERMISSIVE).passed)


if __name__ == "__main__":
    unittest.main()
