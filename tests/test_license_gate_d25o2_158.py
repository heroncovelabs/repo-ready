import unittest

from repo_ready.license_gate_d25o2_158 import (
    ALLOW,
    DENY,
    INVALID,
    REVIEW,
    And,
    ComponentDecision,
    Leaf,
    LicensePolicy,
    Or,
    SpdxSyntaxError,
    With,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
    policy_from_lists,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"SSPL-1.0"}),
    copyleft_ids=frozenset({"GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), Leaf("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # "A OR B AND C" must parse as "A OR (B AND C)".
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Or((Leaf("MIT"), And((Leaf("Apache-2.0"), Leaf("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            And((Or((Leaf("MIT"), Leaf("Apache-2.0"))), Leaf("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("MIT OR ((Apache-2.0 AND BSD-3-Clause) OR ISC)")
        self.assertEqual(
            tree,
            Or((Leaf("MIT"), Or((And((Leaf("Apache-2.0"), Leaf("BSD-3-Clause"))), Leaf("ISC"))))),
        )

    def test_with_exception_binds_to_its_license(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Or((With("GPL-2.0-only", "Classpath-exception-2.0"), Leaf("MIT"))),
        )

    def test_with_inside_and(self) -> None:
        tree = parse_expression("GPL-3.0-only WITH GCC-exception-3.1 AND MIT")
        self.assertEqual(
            tree,
            And((With("GPL-3.0-only", "GCC-exception-3.1"), Leaf("MIT"))),
        )

    def test_or_later_suffix_is_part_of_the_id(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), Leaf("GPL-2.0+"))

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_expression("  MIT\t AND   ISC  "), And((Leaf("MIT"), Leaf("ISC"))))

    def test_operators_are_case_sensitive(self) -> None:
        for text in ("MIT and ISC", "MIT or ISC", "MIT with GCC-exception-3.1"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_expressions(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=repr(text)):
                with self.assertRaisesRegex(SpdxSyntaxError, "empty"):
                    parse_expression(text)

    def test_non_string_expression(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(SpdxSyntaxError, "must be a string"):
                    parse_expression(value)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "(MIT OR ISC))"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_empty_parentheses(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("()")

    def test_dangling_operators(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR ISC", "AND"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR ISC", "MIT NOT ISC", "MIT && ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_without_exception_is_rejected(self) -> None:
        for text in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT", "GPL-2.0-only WITH (MIT)"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_missing_operand_between_licenses(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT ISC")

    def test_invalid_characters_are_rejected(self) -> None:
        for text in ("MIT;ISC", "MIT,ISC", "MIT/ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)


class TestPolicyDecisions(unittest.TestCase):
    def _decide(self, expression: str) -> ComponentDecision:
        return evaluate_component("pkg", expression, POLICY)

    def test_allowlisted_license_passes(self) -> None:
        decision = self._decide("MIT")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reasons, ())

    def test_denylisted_license_fails(self) -> None:
        decision = self._decide("SSPL-1.0")
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("SSPL-1.0 is denylisted",))

    def test_copyleft_requires_review(self) -> None:
        decision = self._decide("GPL-3.0-only")
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reasons, ("GPL-3.0-only is copyleft and needs review",))

    def test_unlisted_license_fails_closed_to_review(self) -> None:
        decision = self._decide("Unknown-1.0")
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reasons, ("Unknown-1.0 is not on the allowlist",))

    def test_and_requires_every_branch(self) -> None:
        self.assertEqual(self._decide("MIT AND BSD-3-Clause").decision, ALLOW)
        self.assertEqual(self._decide("MIT AND SSPL-1.0").decision, DENY)
        self.assertEqual(self._decide("MIT AND GPL-3.0-only").decision, REVIEW)

    def test_or_needs_one_usable_branch(self) -> None:
        self.assertEqual(self._decide("SSPL-1.0 OR MIT").decision, ALLOW)
        self.assertEqual(self._decide("SSPL-1.0 OR GPL-3.0-only").decision, REVIEW)
        self.assertEqual(self._decide("SSPL-1.0 OR SSPL-1.0").decision, DENY)

    def test_precedence_of_nested_expression(self) -> None:
        # MIT OR (SSPL-1.0 AND GPL-3.0-only): the OR branch MIT is usable, so ALLOW.
        self.assertEqual(self._decide("MIT OR SSPL-1.0 AND GPL-3.0-only").decision, ALLOW)
        # (MIT OR SSPL-1.0) AND SSPL-1.0: the AND needs SSPL-1.0, so DENY.
        self.assertEqual(self._decide("(MIT OR SSPL-1.0) AND SSPL-1.0").decision, DENY)

    def test_with_exception_is_judged_on_its_license(self) -> None:
        self.assertEqual(self._decide("GPL-3.0-only WITH GCC-exception-3.1").decision, REVIEW)
        self.assertEqual(self._decide("SSPL-1.0 WITH Font-exception-2.0").decision, DENY)

    def test_allowed_expression_drops_branch_reasons(self) -> None:
        decision = self._decide("MIT OR SSPL-1.0")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reasons, ())

    def test_allowlist_wins_over_copyleft(self) -> None:
        policy = policy_from_lists(allowlist=["GPL-3.0-only"], copyleft_ids=["GPL-3.0-only"])
        self.assertEqual(evaluate_component("pkg", "GPL-3.0-only", policy).decision, ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = policy_from_lists(allowlist=["MIT"], denylist=["MIT"])
        self.assertEqual(evaluate_component("pkg", "MIT", policy).decision, DENY)

    def test_decision_fields_and_to_dict(self) -> None:
        decision = self._decide("SSPL-1.0")
        self.assertEqual(decision.name, "pkg")
        self.assertEqual(decision.expression, "SSPL-1.0")
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "pkg",
                "expression": "SSPL-1.0",
                "decision": DENY,
                "reasons": ["SSPL-1.0 is denylisted"],
            },
        )


class TestComponentErrors(unittest.TestCase):
    def test_syntax_error_is_invalid_not_raised(self) -> None:
        decision = evaluate_component("pkg", "MIT XOR ISC", POLICY)
        self.assertEqual(decision.decision, INVALID)
        self.assertEqual(decision.expression, "MIT XOR ISC")
        self.assertEqual(len(decision.reasons), 1)

    def test_empty_expression_is_invalid(self) -> None:
        decision = evaluate_component("pkg", "  ", POLICY)
        self.assertEqual(decision.decision, INVALID)

    def test_blank_name_is_invalid(self) -> None:
        decision = evaluate_component("  ", "MIT", POLICY)
        self.assertEqual(decision.decision, INVALID)
        self.assertEqual(decision.reasons, ("component name must be a non-empty string",))

    def test_name_is_stripped(self) -> None:
        self.assertEqual(evaluate_component(" pkg ", "MIT", POLICY).name, "pkg")

    def test_bad_policy_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_component("pkg", "MIT", {"allowlist": ["MIT"]})


class TestPolicyFromLists(unittest.TestCase):
    def test_builds_frozen_sets_from_iterables(self) -> None:
        policy = policy_from_lists(["MIT", "MIT"], ("SSPL-1.0",), iter(["GPL-3.0-only"]))
        self.assertEqual(policy.allowlist, frozenset({"MIT"}))
        self.assertEqual(policy.denylist, frozenset({"SSPL-1.0"}))
        self.assertEqual(policy.copyleft_ids, frozenset({"GPL-3.0-only"}))

    def test_defaults_are_empty(self) -> None:
        policy = policy_from_lists()
        self.assertEqual(policy, LicensePolicy())
        self.assertEqual(evaluate_component("pkg", "MIT", policy).decision, REVIEW)


class TestInventory(unittest.TestCase):
    def test_inventory_keeps_order_and_decides_each(self) -> None:
        components = [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "SSPL-1.0"},
            {"name": "c", "license": "GPL-3.0-only"},
            {"name": "d", "license": "MIT AND"},
        ]
        decisions = evaluate_inventory(components, POLICY)
        self.assertEqual([d.name for d in decisions], ["a", "b", "c", "d"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY, REVIEW, INVALID])

    def test_empty_inventory_is_empty(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY), [])

    def test_non_mapping_component_is_invalid(self) -> None:
        decisions = evaluate_inventory(["MIT"], POLICY)
        self.assertEqual(decisions[0].decision, INVALID)
        self.assertEqual(decisions[0].name, "components[0]")

    def test_missing_keys_are_invalid(self) -> None:
        decisions = evaluate_inventory([{"name": "a"}, {"license": "MIT"}], POLICY)
        self.assertEqual([d.decision for d in decisions], [INVALID, INVALID])

    def test_non_sequence_inventory_raises(self) -> None:
        for value in ({"name": "a"}, "MIT", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    evaluate_inventory(value, POLICY)

    def test_inventory_result_is_a_list_of_decisions(self) -> None:
        decisions = evaluate_inventory(({"name": "a", "license": "MIT"},), POLICY)
        self.assertIsInstance(decisions, list)
        self.assertIsInstance(decisions[0], ComponentDecision)


if __name__ == "__main__":
    unittest.main()
