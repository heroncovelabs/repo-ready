import unittest

from repo_ready.license_gate_d25o4_185 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "GPL-3.0-only"},
    copyleft={"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only"},
)


def component(name: str, license: object) -> dict:
    return {"name": name, "version": "1.0.0", "license": license}


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Compound("OR", License("MIT"), Compound("AND", License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            node,
            Compound(
                "AND",
                Compound("OR", License("MIT"), License("Apache-2.0")),
                Compound("OR", License("BSD-3-Clause"), Compound("AND", License("ISC"), License("Zlib"))),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        node = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Compound("OR", License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT")),
        )
        self.assertEqual(str(node.left), "GPL-2.0-or-later WITH Classpath-exception-2.0")

    def test_plus_and_license_refs_are_identifiers(self) -> None:
        node = parse_expression("GPL-2.0+ AND LicenseRef-acme AND DocumentRef-x:LicenseRef-y")
        self.assertEqual(node.right, License("DocumentRef-x:LicenseRef-y"))


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(expression)
        self.assertIn(message, str(ctx.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT && Apache-2.0", "invalid character '&'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end")

    def test_leading_operator(self) -> None:
        self.assert_rejected("OR MIT", "expected license id, found 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced ')'")
        self.assert_rejected("()", "expected license id")

    def test_with_requires_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "unexpected end")
        self.assert_rejected("GPL-2.0-only WITH (MIT)", "expected exception id")

    def test_with_after_group_is_rejected(self) -> None:
        self.assert_rejected("(GPL-2.0-only) WITH Classpath-exception-2.0", "unknown operator 'WITH'")

    def test_non_string(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_or_needs_one_operand(self) -> None:
        self.assertTrue(evaluate("GPL-3.0-only OR MIT", {"MIT"}))

    def test_and_needs_all_operands(self) -> None:
        self.assertFalse(evaluate("MIT AND GPL-3.0-only", {"MIT"}))

    def test_precedence_changes_outcome(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate("MIT OR GPL-3.0-only AND Apache-2.0", accepted))
        self.assertFalse(evaluate("(MIT OR GPL-3.0-only) AND Apache-2.0", accepted))

    def test_case_insensitive_identifiers(self) -> None:
        self.assertTrue(evaluate("apache-2.0", {"Apache-2.0"}))

    def test_with_exception_matches_full_term_or_base(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate("GPL-2.0-only", {"GPL-2.0-only WITH Classpath-exception-2.0"}))

    def test_malformed_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT OR", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def test_allowlisted_component_passes(self) -> None:
        decision = evaluate_component(component("left-pad", "MIT"), POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reasons, ("MIT: allowlisted",))

    def test_denylisted_component_fails(self) -> None:
        decision = evaluate_component(component("db", "AGPL-3.0-only"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("AGPL-3.0-only: denylisted",))

    def test_copyleft_needs_review(self) -> None:
        decision = evaluate_component(component("ui", "MPL-2.0"), POLICY)
        self.assertEqual(decision.decision, REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        decision = evaluate_component(component("odd", "WTFPL"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("WTFPL: not on the allowlist",))

    def test_or_picks_least_restrictive(self) -> None:
        decision = evaluate_component(component("dual", "GPL-3.0-only OR MIT"), POLICY)
        self.assertEqual(decision.decision, ALLOW)

    def test_and_picks_most_restrictive(self) -> None:
        decision = evaluate_component(component("mix", "MIT AND LGPL-2.1-only"), POLICY)
        self.assertEqual(decision.decision, REVIEW)

    def test_nested_precedence_in_gate(self) -> None:
        self.assertEqual(
            evaluate_component(component("a", "MIT OR GPL-3.0-only AND MPL-2.0"), POLICY).decision,
            ALLOW,
        )
        self.assertEqual(
            evaluate_component(component("b", "(MIT OR GPL-3.0-only) AND MPL-2.0"), POLICY).decision,
            REVIEW,
        )

    def test_with_exception_entry_overrides_copyleft_base(self) -> None:
        with_exception = evaluate_component(
            component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0"), POLICY
        )
        self.assertEqual(with_exception.decision, ALLOW)
        other_exception = evaluate_component(
            component("gcc", "GPL-2.0-only WITH GCC-exception-2.0"), POLICY
        )
        self.assertEqual(other_exception.decision, REVIEW)

    def test_deny_beats_allow_at_same_specificity(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        self.assertEqual(evaluate_component(component("x", "MIT"), policy).decision, DENY)

    def test_malformed_expression_fails_closed(self) -> None:
        decision = evaluate_component(component("bad", "MIT XOR Apache-2.0"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed expression", decision.reasons[0])

    def test_missing_license_fails_closed(self) -> None:
        for license in (None, "", 42):
            decision = evaluate_component(component("none", license), POLICY)
            self.assertEqual(decision.decision, DENY)
            self.assertEqual(decision.reasons, ("missing license expression",))

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [component("a", "MIT"), component("b", "Apache-2.0 OR GPL-3.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)

    def test_inventory_review_and_fail(self) -> None:
        review = evaluate_inventory([component("a", "MIT"), component("b", "MPL-2.0")], POLICY)
        self.assertFalse(review.passed)
        self.assertEqual(review.status, REVIEW)

        failed = evaluate_inventory(
            [component("a", "MIT"), component("b", "MPL-2.0"), component("c", "GPL-3.0-only")],
            POLICY,
        )
        self.assertEqual(failed.status, DENY)
        self.assertEqual(
            [(c.name, c.decision) for c in failed.components],
            [("a", ALLOW), ("b", REVIEW), ("c", DENY)],
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
