import unittest
from dataclasses import FrozenInstanceError

from repo_ready.license_gate_d27n2_023 import (
    AndExpr,
    Component,
    LicenseRef,
    OrExpr,
    SpdxSyntaxError,
    WithExpr,
    evaluate_policy,
    evaluate_spdx,
    parse_spdx,
    referenced_license_ids,
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_spdx("MIT"), LicenseRef("MIT"))

    def test_or_or_plus_suffix(self) -> None:
        self.assertEqual(parse_spdx("GPL-2.0+"), LicenseRef("GPL-2.0", or_later=True))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrExpr(
                (
                    LicenseRef("MIT"),
                    AndExpr((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndExpr(
                (
                    OrExpr((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                    LicenseRef("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_spdx("MIT AND ((Apache-2.0 OR BSD-3-Clause) AND ISC)")
        self.assertEqual(
            tree,
            AndExpr(
                (
                    LicenseRef("MIT"),
                    AndExpr(
                        (
                            OrExpr((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
                            LicenseRef("ISC"),
                        )
                    ),
                )
            ),
        )

    def test_chained_and_is_flat(self) -> None:
        tree = parse_spdx("MIT AND ISC AND Zlib")
        self.assertEqual(
            tree,
            AndExpr((LicenseRef("MIT"), LicenseRef("ISC"), LicenseRef("Zlib"))),
        )

    def test_with_exception_binds_to_its_license(self) -> None:
        tree = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            OrExpr(
                (
                    WithExpr(LicenseRef("GPL-2.0-only"), "Classpath-exception-2.0"),
                    LicenseRef("MIT"),
                )
            ),
        )

    def test_nodes_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            LicenseRef("MIT").license_id = "ISC"  # type: ignore[misc]


class TestReferencedIds(unittest.TestCase):
    def test_collects_ids_without_exceptions(self) -> None:
        tree = parse_spdx("(MIT OR GPL-2.0-only WITH Classpath-exception-2.0) AND MIT")
        self.assertEqual(
            referenced_license_ids(tree), frozenset({"MIT", "GPL-2.0-only"})
        )


class TestEvaluate(unittest.TestCase):
    def test_single_id(self) -> None:
        self.assertTrue(evaluate_spdx("MIT", ["MIT"]))
        self.assertFalse(evaluate_spdx("MIT", ["ISC"]))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertTrue(evaluate_spdx("mit", ["MIT"]))

    def test_and_requires_all(self) -> None:
        self.assertTrue(evaluate_spdx("MIT AND ISC", ["MIT", "ISC"]))
        self.assertFalse(evaluate_spdx("MIT AND ISC", ["MIT"]))

    def test_or_requires_one(self) -> None:
        self.assertTrue(evaluate_spdx("MIT OR GPL-3.0-only", ["MIT"]))
        self.assertFalse(evaluate_spdx("MIT OR GPL-3.0-only", ["ISC"]))

    def test_precedence_in_evaluation(self) -> None:
        # MIT OR (Apache AND ISC): allowed {MIT} -> True
        self.assertTrue(evaluate_spdx("MIT OR Apache-2.0 AND ISC", ["MIT"]))
        # allowed {Apache-2.0} only -> (Apache AND ISC) false -> False
        self.assertFalse(evaluate_spdx("MIT OR Apache-2.0 AND ISC", ["Apache-2.0"]))
        # parentheses change result: (MIT OR Apache) AND ISC with {MIT} -> False
        self.assertFalse(evaluate_spdx("(MIT OR Apache-2.0) AND ISC", ["MIT"]))

    def test_with_exception_needs_exception_allowed(self) -> None:
        expr = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(
            evaluate_spdx(expr, ["GPL-2.0-only"], ["Classpath-exception-2.0"])
        )
        self.assertFalse(evaluate_spdx(expr, ["GPL-2.0-only"]))
        self.assertFalse(
            evaluate_spdx(expr, ["GPL-2.0-only"], ["LLVM-exception"])
        )

    def test_or_later_satisfied_by_base_id(self) -> None:
        self.assertTrue(evaluate_spdx("GPL-2.0+", ["GPL-2.0"]))

    def test_accepts_prebuilt_tree(self) -> None:
        self.assertTrue(evaluate_spdx(LicenseRef("MIT"), ["MIT"]))

    def test_bare_string_allowlist_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_spdx("MIT", "MIT")

    def test_non_string_allowlist_entries_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_spdx("MIT", [1])


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax_error(self, text: object) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx(text)  # type: ignore[arg-type]

    def test_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))

    def test_empty_and_blank(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                self.assert_syntax_error(text)

    def test_non_string(self) -> None:
        self.assert_syntax_error(None)
        self.assert_syntax_error(["MIT"])

    def test_dangling_operators(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR ISC"):
            with self.subTest(text=text):
                self.assert_syntax_error(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(text=text):
                self.assert_syntax_error(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR ISC", "MIT NOT ISC", "MIT and ISC", "MIT || ISC"):
            with self.subTest(text=text):
                self.assert_syntax_error(text)

    def test_with_needs_an_exception_id(self) -> None:
        for text in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT"):
            with self.subTest(text=text):
                self.assert_syntax_error(text)

    def test_with_on_compound_expression_is_rejected(self) -> None:
        self.assert_syntax_error("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_or_later_combined_with_with_is_rejected(self) -> None:
        self.assert_syntax_error("GPL-2.0+ WITH Classpath-exception-2.0")

    def test_illegal_characters(self) -> None:
        for text in ("MIT;", "MIT/ISC", "[MIT]"):
            with self.subTest(text=text):
                self.assert_syntax_error(text)

    def test_evaluate_propagates_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_spdx("MIT AND", ["MIT"])


class TestPolicy(unittest.TestCase):
    ALLOW = ["MIT", "Apache-2.0", "BSD-3-Clause"]

    def decide(self, expression: str, **kwargs: object):
        components = [Component("pkg", expression)]
        result = evaluate_policy(components, allowlist=self.ALLOW, **kwargs)  # type: ignore[arg-type]
        return result.decisions[0]

    def test_allowlisted_component_passes(self) -> None:
        result = evaluate_policy(
            [Component("requests", "Apache-2.0")], allowlist=self.ALLOW
        )
        self.assertTrue(result.passed)
        (decision,) = result.decisions
        self.assertEqual(decision.decision, "allow")
        self.assertEqual(decision.reason, "allowlist")
        self.assertEqual(decision.matched, ("Apache-2.0",))

    def test_unlisted_permissive_license_is_denied(self) -> None:
        d = self.decide("ISC")
        self.assertEqual(d.decision, "deny")
        self.assertEqual(d.reason, "not_allowlisted")

    def test_denylist_wins_over_allowlist(self) -> None:
        d = self.decide("MIT", denylist=["mit"])
        self.assertEqual(d.decision, "deny")
        self.assertEqual(d.reason, "denylist")

    def test_copyleft_needs_review(self) -> None:
        d = self.decide("GPL-3.0-only")
        self.assertEqual(d.decision, "review")
        self.assertEqual(d.reason, "copyleft")

    def test_copyleft_review_can_be_disabled(self) -> None:
        d = self.decide("GPL-3.0-only", copyleft_review=False)
        self.assertEqual(d.decision, "deny")

    def test_review_list_entry_needs_review(self) -> None:
        d = self.decide("ISC", review_list=["ISC"])
        self.assertEqual(d.decision, "review")
        self.assertEqual(d.reason, "review_list")

    def test_or_picks_best_alternative(self) -> None:
        d = self.decide("GPL-3.0-only OR MIT")
        self.assertEqual(d.decision, "allow")
        self.assertEqual(d.matched, ("GPL-3.0-only", "MIT"))

    def test_and_takes_worst_operand(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-3.0-only").decision, "review")
        self.assertEqual(self.decide("MIT AND ISC").decision, "deny")
        self.assertEqual(self.decide("MIT AND Apache-2.0").decision, "allow")

    def test_or_of_denied_alternatives_is_denied(self) -> None:
        self.assertEqual(self.decide("ISC OR WTFPL").decision, "deny")

    def test_with_exception_classified_by_license(self) -> None:
        d = self.decide("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(d.decision, "review")

    def test_decisions_sorted_by_name(self) -> None:
        result = evaluate_policy(
            [Component("zeta", "MIT"), Component("alpha", "ISC")],
            allowlist=self.ALLOW,
        )
        self.assertEqual([d.name for d in result.decisions], ["alpha", "zeta"])
        self.assertEqual(
            [d.decision for d in result.decisions], ["deny", "allow"]
        )
        self.assertFalse(result.passed)
        self.assertEqual([d.name for d in result.denied], ["alpha"])

    def test_review_items_fail_the_gate(self) -> None:
        result = evaluate_policy(
            [Component("gpl-lib", "GPL-3.0-only")], allowlist=self.ALLOW
        )
        self.assertFalse(result.passed)
        self.assertEqual([d.name for d in result.needs_review], ["gpl-lib"])
        self.assertEqual(result.denied, ())

    def test_empty_inventory_passes(self) -> None:
        result = evaluate_policy([], allowlist=self.ALLOW)
        self.assertTrue(result.passed)
        self.assertEqual(result.decisions, ())

    def test_mapping_components_are_accepted(self) -> None:
        result = evaluate_policy(
            [{"name": "left-pad", "license": "MIT"}], allowlist=self.ALLOW
        )
        self.assertEqual(result.decisions[0].name, "left-pad")
        self.assertTrue(result.passed)

    def test_malformed_component_expression_fails_closed(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_policy([Component("bad", "MIT AND")], allowlist=self.ALLOW)

    def test_invalid_component_input_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_policy([{"name": " ", "license": "MIT"}], allowlist=self.ALLOW)
        with self.assertRaises(ValueError):
            evaluate_policy([{"name": "x"}], allowlist=self.ALLOW)
        with self.assertRaises(TypeError):
            evaluate_policy(["MIT"], allowlist=self.ALLOW)

    def test_denylist_wins_over_review_list(self) -> None:
        d = self.decide("ISC", denylist=["ISC"], review_list=["ISC"])
        self.assertEqual(d.decision, "deny")
        self.assertEqual(d.reason, "denylist")

    def test_allowlist_wins_over_copyleft_review(self) -> None:
        result = evaluate_policy(
            [Component("gpl-tool", "GPL-3.0-only")],
            allowlist=["GPL-3.0-only"],
        )
        d = result.decisions[0]
        self.assertEqual(d.decision, "allow")
        self.assertEqual(d.reason, "allowlist")

    def test_empty_allowlist_denies_everything(self) -> None:
        result = evaluate_policy([Component("pkg", "MIT")], allowlist=[])
        d = result.decisions[0]
        self.assertEqual(d.decision, "deny")
        self.assertEqual(d.reason, "not_allowlisted")
        self.assertFalse(result.passed)

    def test_or_of_denied_and_review_alternatives_needs_review(self) -> None:
        self.assertEqual(self.decide("ISC OR GPL-3.0-only").decision, "review")

    def test_or_with_one_allowed_alternative_passes(self) -> None:
        self.assertEqual(self.decide("ISC OR MIT").decision, "allow")

    def test_with_exception_on_denied_license_is_denied(self) -> None:
        d = self.decide("ISC WITH Classpath-exception-2.0")
        self.assertEqual(d.decision, "deny")

    def test_evaluate_spdx_with_empty_allowed_is_false(self) -> None:
        self.assertFalse(evaluate_spdx("MIT", []))

    def test_trailing_plus_after_exception_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0+")

    def test_bare_string_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy([], allowlist="MIT")
        with self.assertRaises(TypeError):
            evaluate_policy([], allowlist=self.ALLOW, copyleft_review="yes")


if __name__ == "__main__":
    unittest.main()
