import unittest
from dataclasses import FrozenInstanceError

from repo_ready.license_gate_d25o3_134 import (
    ALLOWED,
    DENIED,
    REVIEW,
    UNLISTED,
    AndNode,
    ComponentDecision,
    LicenseExpressionError,
    LicenseNode,
    LicensePolicy,
    OrNode,
    WithNode,
    evaluate_component,
    evaluate_inventory,
    inventory_passes,
    license_ids,
    parse_expression,
)


def _lic(license_id):
    return LicenseNode(license_id)


class TestParsePrecedence(unittest.TestCase):
    def test_simple_id(self) -> None:
        self.assertEqual(parse_expression("MIT"), _lic("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C == A OR (B AND C)
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrNode((_lic("MIT"), AndNode((_lic("Apache-2.0"), _lic("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        # (A OR B) AND C
        tree = parse_expression("(MIT OR ISC) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndNode((OrNode((_lic("MIT"), _lic("ISC"))), _lic("BSD-3-Clause"))),
        )

    def test_deeply_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT))")
        self.assertEqual(tree, _lic("MIT"))

    def test_same_operator_chains_are_flattened(self) -> None:
        self.assertEqual(
            parse_expression("A AND B AND C"),
            AndNode((_lic("A"), _lic("B"), _lic("C"))),
        )
        self.assertEqual(
            parse_expression("A OR B OR C"),
            OrNode((_lic("A"), _lic("B"), _lic("C"))),
        )

    def test_or_of_and_group_inside_parentheses(self) -> None:
        tree = parse_expression("MIT AND (ISC OR (Apache-2.0 AND BSD-2-Clause))")
        self.assertEqual(
            tree,
            AndNode(
                (
                    _lic("MIT"),
                    OrNode((_lic("ISC"), AndNode((_lic("Apache-2.0"), _lic("BSD-2-Clause"))))),
                )
            ),
        )

    def test_or_later_suffix_is_part_of_the_id(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), _lic("GPL-2.0+"))

    def test_whitespace_around_parentheses_is_optional(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR ISC)AND BSD-3-Clause"),
            AndNode((OrNode((_lic("MIT"), _lic("ISC"))), _lic("BSD-3-Clause"))),
        )
        self.assertEqual(parse_expression("  ( MIT )  "), _lic("MIT"))


class TestWithExceptions(unittest.TestCase):
    def test_with_builds_with_node(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithNode(_lic("GPL-2.0-only"), "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parse_expression("MIT AND GPL-2.0-only WITH Bison-exception-2.2")
        self.assertEqual(
            tree,
            AndNode((_lic("MIT"), WithNode(_lic("GPL-2.0-only"), "Bison-exception-2.2"))),
        )

    def test_with_inside_or(self) -> None:
        tree = parse_expression("Apache-2.0 WITH LLVM-exception OR MIT")
        self.assertEqual(
            tree,
            OrNode((WithNode(_lic("Apache-2.0"), "LLVM-exception"), _lic("MIT"))),
        )

    def test_with_on_parenthesised_group_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR ISC) WITH LLVM-exception")

    def test_with_without_exception_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH")

    def test_with_followed_by_operator_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH AND MIT")

    def test_chained_with_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH A-exc WITH B-exc")


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_are_rejected(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)

    def test_unknown_operator_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT XOR ISC")

    def test_mis_cased_operator_is_rejected(self) -> None:
        for text in ("MIT and ISC", "MIT or ISC", "MIT with X-exc"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unbalanced_parentheses_are_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "(MIT))"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_dangling_operators_are_rejected(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT AND OR ISC"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_empty_parentheses_are_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("()")

    def test_missing_operator_between_ids_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT ISC")

    def test_invalid_license_id_is_rejected(self) -> None:
        for text in ("MIT;", "@foo", "-MIT", "MIT+X"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestLicenseIds(unittest.TestCase):
    def test_collects_ids_ignoring_exceptions(self) -> None:
        tree = parse_expression("(MIT OR GPL-2.0-only WITH Classpath-exception-2.0) AND MIT")
        self.assertEqual(license_ids(tree), frozenset({"MIT", "GPL-2.0-only"}))


class TestFrozenNodes(unittest.TestCase):
    def test_nodes_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            _lic("MIT").license_id = "ISC"  # type: ignore[misc]


class TestPolicyValidation(unittest.TestCase):
    def test_overlapping_lists_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})

    def test_list_entries_must_be_non_empty_strings(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist={""})
        with self.assertRaises(ValueError):
            LicensePolicy(denylist={3})

    def test_list_must_be_iterable_not_string(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")

    def test_lists_are_stored_as_frozensets(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"], denylist=("GPL-3.0-only",))
        self.assertEqual(policy.allowlist, frozenset({"MIT"}))
        self.assertEqual(policy.denylist, frozenset({"GPL-3.0-only"}))


POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
)


class TestComponentPolicy(unittest.TestCase):
    def test_allowlisted_license_passes(self) -> None:
        decision = evaluate_component("left-pad", "MIT", POLICY)
        self.assertEqual(
            decision,
            ComponentDecision(name="left-pad", expression="MIT", status=ALLOWED, licenses=("MIT",)),
        )
        self.assertTrue(decision.passed)

    def test_denylisted_license_is_denied(self) -> None:
        decision = evaluate_component("db", "SSPL-1.0", POLICY)
        self.assertEqual(decision.status, DENIED)
        self.assertFalse(decision.passed)

    def test_unlisted_permissive_license_fails_gate(self) -> None:
        decision = evaluate_component("x", "Zlib", POLICY)
        self.assertEqual(decision.status, UNLISTED)
        self.assertFalse(decision.passed)

    def test_copyleft_not_allowlisted_needs_review(self) -> None:
        decision = evaluate_component("y", "LGPL-2.1-only", POLICY)
        self.assertEqual(decision.status, REVIEW)
        self.assertFalse(decision.passed)

    def test_allowlisted_copyleft_is_allowed(self) -> None:
        self.assertEqual(evaluate_component("z", "GPL-2.0-only", POLICY).status, ALLOWED)

    def test_or_with_allowed_branch_passes_despite_denied_branch(self) -> None:
        decision = evaluate_component("a", "MIT OR AGPL-3.0-only", POLICY)
        self.assertEqual(decision.status, ALLOWED)
        self.assertEqual(decision.licenses, ("AGPL-3.0-only", "MIT"))

    def test_and_with_denied_operand_is_denied(self) -> None:
        decision = evaluate_component("b", "MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(decision.status, DENIED)

    def test_or_of_denied_branches_is_denied(self) -> None:
        self.assertEqual(evaluate_component("c", "SSPL-1.0 OR AGPL-3.0-only", POLICY).status, DENIED)

    def test_and_with_review_operand_needs_review(self) -> None:
        self.assertEqual(evaluate_component("d", "MIT AND LGPL-3.0-only", POLICY).status, REVIEW)

    def test_or_prefers_allowed_over_review_and_unlisted(self) -> None:
        self.assertEqual(evaluate_component("e", "LGPL-3.0-only OR Zlib", POLICY).status, REVIEW)
        self.assertEqual(evaluate_component("f", "LGPL-3.0-only OR MIT", POLICY).status, ALLOWED)

    def test_and_takes_worst_status(self) -> None:
        self.assertEqual(evaluate_component("g", "MIT AND Zlib", POLICY).status, UNLISTED)
        self.assertEqual(evaluate_component("h", "Zlib AND LGPL-3.0-only", POLICY).status, UNLISTED)

    def test_nested_precedence_against_policy(self) -> None:
        # MIT OR (AGPL AND MIT): the OR branch MIT is allowed, so the whole passes.
        self.assertEqual(
            evaluate_component("i", "MIT OR (AGPL-3.0-only AND MIT)", POLICY).status, ALLOWED
        )
        # Without the OR, the AND is denied.
        self.assertEqual(
            evaluate_component("j", "(MIT OR Zlib) AND AGPL-3.0-only", POLICY).status, DENIED
        )

    def test_with_exception_on_allowed_license_is_allowed(self) -> None:
        decision = evaluate_component("k", "GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(decision.status, ALLOWED)
        self.assertEqual(decision.licenses, ("GPL-2.0-only",))

    def test_denylisted_exception_denies_the_license(self) -> None:
        policy = LicensePolicy(allowlist={"GPL-2.0-only"}, denylist={"Bad-exception"})
        self.assertEqual(
            evaluate_component("l", "GPL-2.0-only WITH Bad-exception", policy).status, DENIED
        )

    def test_or_later_id_is_checked_against_base_id(self) -> None:
        policy = LicensePolicy(allowlist={"GPL-2.0"})
        self.assertEqual(evaluate_component("m", "GPL-2.0+", policy).status, ALLOWED)

    def test_copyleft_review_after_or_later_suffix(self) -> None:
        self.assertEqual(evaluate_component("n", "LGPL-2.1+", LicensePolicy()).status, REVIEW)

    def test_empty_policy_marks_permissive_unlisted(self) -> None:
        self.assertEqual(evaluate_component("o", "MIT", LicensePolicy()).status, UNLISTED)

    def test_malformed_expression_fails_closed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_component("p", "MIT AND", POLICY)

    def test_blank_name_is_rejected(self) -> None:
        for name in ("", "  ", None, 5):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    evaluate_component(name, "MIT", POLICY)

    def test_name_is_stripped(self) -> None:
        self.assertEqual(evaluate_component("  pkg  ", "MIT", POLICY).name, "pkg")

    def test_decision_to_dict(self) -> None:
        decision = evaluate_component("q", "MIT OR ISC", POLICY)
        self.assertEqual(
            decision.to_dict(),
            {"name": "q", "expression": "MIT OR ISC", "status": ALLOWED, "licenses": ["ISC", "MIT"]},
        )


class TestInventory(unittest.TestCase):
    def test_all_allowed_inventory_passes(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0"}], POLICY
        )
        self.assertEqual([d.status for d in decisions], [ALLOWED, ALLOWED])
        self.assertTrue(inventory_passes(decisions))

    def test_one_failing_component_fails_gate_with_per_component_decisions(self) -> None:
        decisions = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "SSPL-1.0"},
                {"name": "c", "license": "LGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual([(d.name, d.status) for d in decisions],
                         [("a", ALLOWED), ("b", DENIED), ("c", REVIEW)])
        self.assertFalse(inventory_passes(decisions))

    def test_empty_inventory_passes(self) -> None:
        decisions = evaluate_inventory([], POLICY)
        self.assertEqual(decisions, [])
        self.assertTrue(inventory_passes(decisions))

    def test_tuple_inventory_is_accepted(self) -> None:
        self.assertEqual(len(evaluate_inventory(({"name": "a", "license": "MIT"},), POLICY)), 1)

    def test_inventory_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a", "license": "MIT"}, POLICY)

    def test_component_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory(["MIT"], POLICY)

    def test_component_without_license_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": "a"}], POLICY)

    def test_malformed_license_in_inventory_fails_closed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_inventory([{"name": "a", "license": "MIT OR"}], POLICY)


if __name__ == "__main__":
    unittest.main()
