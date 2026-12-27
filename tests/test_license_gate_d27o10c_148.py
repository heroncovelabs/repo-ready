import unittest

from repo_ready.license_gate_d27o10c_148 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    LicensePolicy,
    Or,
    SPDXExpressionError,
    Term,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    inventory_passes,
    parse_expression,
)


def _only(*ids):
    wanted = {i.casefold() for i in ids}
    return lambda t: t.base_id in wanted


class TestParsing(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(Term("MIT"), And(Term("Apache-2.0"), Term("BSD-3-Clause"))),
        )
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND BSD-3-Clause", _only("MIT")))
        self.assertFalse(evaluate_expression("MIT OR Apache-2.0 AND BSD-3-Clause", _only("Apache-2.0")))
        self.assertTrue(
            evaluate_expression("MIT OR Apache-2.0 AND BSD-3-Clause", _only("Apache-2.0", "BSD-3-Clause"))
        )

    def test_nested_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(node, And(Or(Term("MIT"), Term("Apache-2.0")), Term("BSD-3-Clause")))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", _only("MIT")))
        self.assertTrue(
            evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", _only("MIT", "BSD-3-Clause"))
        )

    def test_deeply_nested_parentheses(self):
        self.assertTrue(evaluate_expression("((((MIT))) OR ((GPL-3.0-only)))", _only("MIT")))

    def test_with_exception_is_attached_to_term(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, Term("GPL-2.0-only", "Classpath-exception-2.0"))
        self.assertEqual(str(node), "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_with_binds_before_and(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(node, And(Term("GPL-2.0-only", "Classpath-exception-2.0"), Term("MIT")))

    def test_evaluate_passes_exception_to_predicate(self):
        seen = []
        evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", lambda t: seen.append(t) or True)
        self.assertEqual(seen, [Term("GPL-2.0-only", "Classpath-exception-2.0")])

    def test_term_base_id_is_case_insensitive(self):
        self.assertEqual(Term("MIT").base_id, Term("mit").base_id)

    def test_non_string_is_rejected(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression(None)


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text):
        with self.assertRaises(SPDXExpressionError):
            parse_expression(text)

    def test_empty_and_blank(self):
        self.assertRejected("")
        self.assertRejected("   ")

    def test_dangling_operators(self):
        self.assertRejected("MIT AND")
        self.assertRejected("MIT OR")
        self.assertRejected("AND MIT")
        self.assertRejected("OR MIT")

    def test_unbalanced_parentheses(self):
        self.assertRejected("(MIT")
        self.assertRejected("MIT)")
        self.assertRejected("((MIT)")

    def test_empty_parentheses(self):
        self.assertRejected("()")
        self.assertRejected("MIT AND ()")

    def test_with_errors(self):
        self.assertRejected("MIT WITH")
        self.assertRejected("MIT WITH AND")
        self.assertRejected("MIT WITH Foo WITH Bar")
        self.assertRejected("(MIT) WITH Foo")

    def test_unknown_operators_fail_closed(self):
        self.assertRejected("MIT & Apache-2.0")
        self.assertRejected("MIT || Apache-2.0")
        self.assertRejected("MIT ! Apache-2.0")
        self.assertRejected("MIT NOT Apache-2.0")
        self.assertRejected("MIT XOR Apache-2.0")

    def test_operators_are_case_sensitive(self):
        self.assertRejected("mit and apache-2.0")

    def test_missing_operator_between_identifiers(self):
        self.assertRejected("MIT Apache-2.0")

    def test_excessive_nesting_is_rejected(self):
        self.assertRejected("(" * 100 + "MIT" + ")" * 100)

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(SPDXExpressionError, ValueError))


class TestPolicy(unittest.TestCase):
    def test_allowlist_pass(self):
        d = evaluate_component(Component("a", "MIT"), LicensePolicy(allowlist={"MIT"}))
        self.assertEqual(d.decision, ALLOW)

    def test_allowlist_fail_names_offending_license(self):
        d = evaluate_component(Component("a", "Unlicense"), LicensePolicy(allowlist={"MIT"}))
        self.assertEqual(d.decision, DENY)
        self.assertIn("Unlicense", d.reason)

    def test_empty_allowlist_permits_nothing(self):
        d = evaluate_component(Component("a", "MIT"), LicensePolicy(allowlist=set()))
        self.assertEqual(d.decision, DENY)

    def test_allowlist_or_needs_only_one_allowed_branch(self):
        d = evaluate_component(Component("a", "Unlicense OR MIT"), LicensePolicy(allowlist={"MIT"}))
        self.assertEqual(d.decision, ALLOW)

    def test_allowlist_and_needs_every_branch(self):
        d = evaluate_component(Component("a", "MIT AND Unlicense"), LicensePolicy(allowlist={"MIT"}))
        self.assertEqual(d.decision, DENY)

    def test_denylist_fail(self):
        d = evaluate_component(Component("a", "MIT"), LicensePolicy(denylist={"MIT"}))
        self.assertEqual(d.decision, DENY)
        self.assertIn("MIT", d.reason)

    def test_denylist_or_can_choose_other_branch(self):
        d = evaluate_component(Component("a", "MIT OR Apache-2.0"), LicensePolicy(denylist={"MIT"}))
        self.assertEqual(d.decision, ALLOW)

    def test_policy_matching_is_case_insensitive(self):
        d = evaluate_component(Component("a", "mit"), LicensePolicy(denylist={"MIT"}))
        self.assertEqual(d.decision, DENY)

    def test_copyleft_requires_review(self):
        d = evaluate_component(Component("a", "GPL-3.0-only"), LicensePolicy())
        self.assertEqual(d.decision, REVIEW)

    def test_copyleft_or_permissive_is_allowed(self):
        d = evaluate_component(Component("a", "GPL-3.0-only OR MIT"), LicensePolicy())
        self.assertEqual(d.decision, ALLOW)

    def test_copyleft_with_exception_requires_review(self):
        d = evaluate_component(
            Component("a", "GPL-2.0-only WITH Classpath-exception-2.0"), LicensePolicy()
        )
        self.assertEqual(d.decision, REVIEW)

    def test_copyleft_denied_by_denylist(self):
        d = evaluate_component(Component("a", "GPL-3.0-only"), LicensePolicy(denylist={"GPL-3.0-only"}))
        self.assertEqual(d.decision, DENY)

    def test_invalid_expression_is_denied(self):
        d = evaluate_component(Component("a", "MIT &"), LicensePolicy())
        self.assertEqual(d.decision, DENY)
        self.assertIn("invalid license expression", d.reason)

    def test_none_expression_is_denied(self):
        d = evaluate_component(Component("a", None), LicensePolicy())
        self.assertEqual(d.decision, DENY)

    def test_inventory_keeps_order_and_passes_only_when_all_allowed(self):
        policy = LicensePolicy(allowlist={"MIT", "GPL-3.0-only"})
        inventory = [Component("a", "MIT"), Component("b", "GPL-3.0-only")]
        decisions = evaluate_inventory(inventory, policy)
        self.assertEqual([d.name for d in decisions], ["a", "b"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, REVIEW])
        self.assertFalse(inventory_passes(decisions))

    def test_inventory_passes_when_clean(self):
        decisions = evaluate_inventory([Component("a", "MIT")], LicensePolicy(allowlist={"MIT"}))
        self.assertTrue(inventory_passes(decisions))

    def test_empty_inventory_passes(self):
        self.assertTrue(inventory_passes(evaluate_inventory([], LicensePolicy())))

    def test_inventory_with_malformed_component_fails(self):
        decisions = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "MIT WITH")], LicensePolicy(allowlist={"MIT"})
        )
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY])
        self.assertFalse(inventory_passes(decisions))

    def test_bare_string_policy_list_is_rejected(self):
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")
        with self.assertRaises(TypeError):
            LicensePolicy(denylist="GPL-3.0-only")


if __name__ == "__main__":
    unittest.main()
