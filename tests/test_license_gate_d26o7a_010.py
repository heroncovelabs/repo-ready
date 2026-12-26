import unittest

from repo_ready.license_gate_d26o7a_010 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicensePolicy,
    LicenseTerm,
    OrNode,
    SPDXExpressionError,
    WithTerm,
    evaluate_component,
    evaluate_inventory,
    evaluate_spdx_expression,
    license_gate_passes,
    parse_spdx_expression,
)


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode(
                LicenseTerm("MIT"),
                AndNode(LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause")),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndNode(
                OrNode(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                LicenseTerm("BSD-3-Clause"),
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_spdx_expression("((MIT)) OR (Apache-2.0 AND (BSD-3-Clause OR ISC))")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.left, LicenseTerm("MIT"))
        self.assertIsInstance(node.right, AndNode)
        self.assertEqual(node.right.right, OrNode(LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC")))

    def test_with_binds_tighter_than_and(self) -> None:
        node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            AndNode(WithTerm(LicenseTerm("GPL-2.0-only"), "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_spdx_expression("GPL-2.0+"), LicenseTerm("GPL-2.0", True))

    def test_with_on_parenthesised_group_is_rejected(self) -> None:
        with self.assertRaises(SPDXExpressionError):
            parse_spdx_expression("(MIT OR ISC) WITH Foo")


class TestEvaluation(unittest.TestCase):
    def test_or_satisfied_by_one_branch(self) -> None:
        self.assertTrue(evaluate_spdx_expression("MIT OR GPL-3.0", ["mit"]))

    def test_and_needs_all_branches(self) -> None:
        self.assertFalse(evaluate_spdx_expression("MIT AND GPL-3.0", ["MIT"]))
        self.assertTrue(evaluate_spdx_expression("MIT AND GPL-3.0", ["MIT", "GPL-3.0"]))

    def test_nested_precedence_evaluates_correctly(self) -> None:
        # MIT OR (Apache AND BSD): MIT alone is enough.
        self.assertTrue(evaluate_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause", ["MIT"]))
        # (MIT OR Apache) AND BSD: BSD is required.
        self.assertFalse(evaluate_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", ["MIT"]))

    def test_with_term_requires_exact_exception_entry(self) -> None:
        expr = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertFalse(evaluate_spdx_expression(expr, ["GPL-2.0-only"]))
        self.assertTrue(
            evaluate_spdx_expression(expr, ["gpl-2.0-only with classpath-exception-2.0"])
        )

    def test_or_later_requires_plus_entry(self) -> None:
        self.assertFalse(evaluate_spdx_expression("GPL-2.0+", ["GPL-2.0"]))
        self.assertTrue(evaluate_spdx_expression("GPL-2.0+", ["GPL-2.0+"]))

    def test_accepts_parsed_node(self) -> None:
        node = parse_spdx_expression("MIT")
        self.assertTrue(evaluate_spdx_expression(node, {"MIT"}))


class TestSyntaxErrors(unittest.TestCase):
    def assertMalformed(self, text: str) -> None:
        with self.assertRaises(SPDXExpressionError, msg=text):
            parse_spdx_expression(text)

    def test_empty_and_blank(self) -> None:
        self.assertMalformed("")
        self.assertMalformed("   ")

    def test_dangling_operators(self) -> None:
        self.assertMalformed("MIT AND")
        self.assertMalformed("OR MIT")
        self.assertMalformed("MIT OR")

    def test_unbalanced_parentheses(self) -> None:
        self.assertMalformed("(MIT")
        self.assertMalformed("MIT)")
        self.assertMalformed("()")
        self.assertMalformed("((MIT)")

    def test_with_without_exception(self) -> None:
        self.assertMalformed("MIT WITH")
        self.assertMalformed("MIT WITH AND ISC")
        self.assertMalformed("MIT WITH Foo WITH Bar")

    def test_unknown_word_operator_is_rejected(self) -> None:
        self.assertMalformed("MIT XOR ISC")
        self.assertMalformed("MIT NOT ISC")

    def test_lowercase_operator_is_rejected(self) -> None:
        self.assertMalformed("MIT and ISC")
        self.assertMalformed("MIT with Foo")

    def test_missing_operator_between_ids(self) -> None:
        self.assertMalformed("MIT ISC")

    def test_illegal_characters(self) -> None:
        self.assertMalformed("MIT & ISC")
        self.assertMalformed("DocumentRef-x:LicenseRef-y")
        self.assertMalformed("MIT, ISC")

    def test_plus_not_attached_to_id(self) -> None:
        self.assertMalformed("MIT +")

    def test_invalid_identifier(self) -> None:
        self.assertMalformed("-")
        self.assertMalformed(".MIT")

    def test_non_string_input(self) -> None:
        self.assertMalformed(None)  # type: ignore[arg-type]
        self.assertMalformed(["MIT"])  # type: ignore[arg-type]

    def test_excessive_nesting_is_rejected(self) -> None:
        self.assertMalformed("(" * 40 + "MIT" + ")" * 40)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SPDXExpressionError, ValueError))

    def test_evaluate_propagates_syntax_error(self) -> None:
        with self.assertRaises(SPDXExpressionError):
            evaluate_spdx_expression("MIT AND", ["MIT"])


class TestPolicyDecisions(unittest.TestCase):
    def test_allowlist_pass(self) -> None:
        decision = evaluate_component("a", "MIT OR GPL-3.0", LicensePolicy(allowlist={"MIT"}))
        self.assertEqual(decision.status, ALLOW)
        self.assertTrue(decision.passed)
        self.assertEqual(decision.reasons, ())

    def test_allowlist_fail(self) -> None:
        decision = evaluate_component("a", "MIT AND GPL-3.0", LicensePolicy(allowlist={"MIT"}))
        self.assertEqual(decision.status, DENY)
        self.assertFalse(decision.passed)
        self.assertTrue(any("allowlist" in r for r in decision.reasons))

    def test_empty_allowlist_denies_everything(self) -> None:
        decision = evaluate_component("a", "MIT", LicensePolicy(allowlist=frozenset()))
        self.assertEqual(decision.status, DENY)

    def test_denylist_blocks_unavoidable_term(self) -> None:
        decision = evaluate_component("a", "MIT AND AGPL-3.0", LicensePolicy(denylist={"AGPL-3.0"}))
        self.assertEqual(decision.status, DENY)
        self.assertIn("denylisted license: agpl-3.0", decision.reasons)

    def test_denylist_allows_alternative(self) -> None:
        decision = evaluate_component("a", "MIT OR AGPL-3.0", LicensePolicy(denylist={"AGPL-3.0"}))
        self.assertEqual(decision.status, ALLOW)

    def test_denylist_matches_with_term(self) -> None:
        policy = LicensePolicy(denylist={"GPL-2.0-only WITH Foo"})
        self.assertEqual(evaluate_component("a", "GPL-2.0-only WITH Foo", policy).status, DENY)
        # Different exception: not denylisted, only the copyleft review applies.
        self.assertEqual(evaluate_component("b", "GPL-2.0-only WITH Bar", policy).status, REVIEW)
        relaxed = LicensePolicy(denylist={"GPL-2.0-only WITH Foo"}, flag_copyleft=False)
        self.assertEqual(evaluate_component("b", "GPL-2.0-only WITH Bar", relaxed).status, ALLOW)

    def test_denylist_matches_case_insensitively(self) -> None:
        decision = evaluate_component("a", "mit", LicensePolicy(denylist={"MIT"}))
        self.assertEqual(decision.status, DENY)

    def test_copyleft_requires_review(self) -> None:
        decision = evaluate_component("a", "GPL-3.0-only", LicensePolicy())
        self.assertEqual(decision.status, REVIEW)
        self.assertFalse(decision.passed)
        self.assertTrue(any("copyleft" in r for r in decision.reasons))

    def test_copyleft_alternative_avoids_review(self) -> None:
        self.assertEqual(evaluate_component("a", "MIT OR GPL-3.0", LicensePolicy()).status, ALLOW)

    def test_copyleft_and_is_review(self) -> None:
        self.assertEqual(evaluate_component("a", "MIT AND LGPL-2.1", LicensePolicy()).status, REVIEW)

    def test_copyleft_check_can_be_disabled(self) -> None:
        policy = LicensePolicy(flag_copyleft=False)
        self.assertEqual(evaluate_component("a", "GPL-3.0", policy).status, ALLOW)

    def test_non_copyleft_passes_without_policy(self) -> None:
        self.assertEqual(evaluate_component("a", "Apache-2.0").status, ALLOW)

    def test_deny_takes_precedence_over_review(self) -> None:
        decision = evaluate_component("a", "GPL-3.0", LicensePolicy(allowlist={"MIT"}))
        self.assertEqual(decision.status, DENY)
        self.assertEqual(len(decision.reasons), 2)

    def test_malformed_expression_fails_closed(self) -> None:
        decision = evaluate_component("a", "MIT XOR ISC", LicensePolicy())
        self.assertEqual(decision.status, DENY)
        self.assertTrue(decision.reasons[0].startswith("malformed SPDX expression"))

    def test_inventory_mapping_and_pairs(self) -> None:
        policy = LicensePolicy(allowlist={"MIT", "ISC"})
        by_map = evaluate_inventory({"a": "MIT", "b": "GPL-3.0"}, policy)
        by_pairs = evaluate_inventory([("a", "MIT"), ("b", "GPL-3.0")], policy)
        self.assertEqual(by_map, by_pairs)
        self.assertEqual([d.name for d in by_map], ["a", "b"])
        self.assertIsInstance(by_map[0], ComponentDecision)
        self.assertEqual([d.status for d in by_map], [ALLOW, DENY])

    def test_inventory_empty(self) -> None:
        self.assertEqual(evaluate_inventory({}), [])

    def test_gate_passes_only_when_all_allow(self) -> None:
        self.assertTrue(license_gate_passes([]))
        ok = evaluate_inventory({"a": "MIT"})
        self.assertTrue(license_gate_passes(ok))
        mixed = evaluate_inventory({"a": "MIT", "b": "GPL-3.0"})
        self.assertFalse(license_gate_passes(mixed))

    def test_policy_rejects_bad_entries(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LicensePolicy(denylist={""})
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist={3})  # type: ignore[arg-type]

    def test_policy_normalises_entries(self) -> None:
        policy = LicensePolicy(allowlist={" MIT "}, denylist=["AGPL-3.0"])
        self.assertEqual(policy.allowlist, frozenset({"mit"}))
        self.assertEqual(policy.denylist, frozenset({"agpl-3.0"}))


if __name__ == "__main__":
    unittest.main()
