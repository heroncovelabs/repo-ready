import unittest

from repo_ready.license_gate_d25o4_146 import (
    DENY,
    INVALID,
    PASS,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SpdxExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)


def _only(node, *allowed):
    return lambda lic: lic.license_id in allowed


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_and_is_left_associative(self) -> None:
        node = parse_expression("A AND B AND C")
        self.assertEqual(node, And(And(License("A"), License("B")), License("C")))

    def test_or_is_left_associative(self) -> None:
        node = parse_expression("A OR B OR C")
        self.assertEqual(node, Or(Or(License("A"), License("B")), License("C")))

    def test_deeply_nested_parentheses(self) -> None:
        node = parse_expression("((MIT))")
        self.assertEqual(node, License("MIT"))

    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT  "), License("MIT"))

    def test_or_later_plus_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0", or_later=True))


class TestParseWith(unittest.TestCase):
    def test_with_attaches_exception_to_license(self) -> None:
        node = parse_expression("GPL-2.0 WITH Classpath-exception-2.0")
        self.assertEqual(node, License("GPL-2.0", False, "Classpath-exception-2.0"))

    def test_with_inside_and_binds_before_and(self) -> None:
        node = parse_expression("GPL-2.0 WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            And(License("GPL-2.0", False, "Classpath-exception-2.0"), License("MIT")),
        )

    def test_with_on_parenthesised_group_is_rejected(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            parse_expression("(MIT OR BSD-3-Clause) WITH Foo")

    def test_with_needs_exception_id(self) -> None:
        for text in ("MIT WITH", "MIT WITH AND BSD-3-Clause", "MIT WITH GPL-2.0+"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxExpressionError):
                    parse_expression(text)

    def test_term_text(self) -> None:
        self.assertEqual(License("GPL-2.0", True, "X-exc").term, "GPL-2.0+ WITH X-exc")
        self.assertEqual(License("MIT").term, "MIT")


class TestEvaluateExpression(unittest.TestCase):
    def test_and_requires_both(self) -> None:
        node = parse_expression("MIT AND BSD-3-Clause")
        self.assertTrue(evaluate_expression(node, _only(node, "MIT", "BSD-3-Clause")))
        self.assertFalse(evaluate_expression(node, _only(node, "MIT")))

    def test_or_requires_one(self) -> None:
        node = parse_expression("MIT OR GPL-2.0")
        self.assertTrue(evaluate_expression(node, _only(node, "GPL-2.0")))
        self.assertFalse(evaluate_expression(node, _only(node, "Apache-2.0")))

    def test_precedence_in_evaluation(self) -> None:
        node = parse_expression("A OR B AND C")
        # A OR (B AND C): A alone is enough.
        self.assertTrue(evaluate_expression(node, _only(node, "A")))
        # (A AND B) OR C with only B true is false.
        self.assertFalse(evaluate_expression(node, _only(node, "B")))

    def test_parentheses_change_evaluation(self) -> None:
        node = parse_expression("(A OR B) AND C")
        self.assertFalse(evaluate_expression(node, _only(node, "A")))
        self.assertTrue(evaluate_expression(node, _only(node, "A", "C")))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_are_rejected(self) -> None:
        for text in ("", "   ", "\t"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxExpressionError):
                    parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxExpressionError):
                    parse_expression(value)

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxExpressionError):
                    parse_expression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxExpressionError):
                    parse_expression(text)

    def test_two_licenses_without_operator(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            parse_expression("MIT BSD-3-Clause")

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR BSD", "MIT and BSD", "MIT Or BSD", "MIT & BSD"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxExpressionError):
                    parse_expression(text)

    def test_illegal_character_is_rejected(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            parse_expression("MIT;BSD")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxExpressionError, ValueError))


class TestPolicyPassFail(unittest.TestCase):
    def test_allowlisted_component_passes(self) -> None:
        policy = LicensePolicy(allowlist={"MIT", "Apache-2.0"})
        decisions = evaluate_inventory([{"name": "a", "license": "MIT"}], policy)
        self.assertEqual(decisions[0].decision, PASS)
        self.assertEqual(decisions[0].reason, "MIT is permitted")

    def test_license_outside_allowlist_is_denied(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"})
        decision = evaluate_inventory([{"name": "a", "license": "BSD-3-Clause"}], policy)[0]
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "BSD-3-Clause is not on the allowlist")

    def test_denylisted_license_is_denied(self) -> None:
        policy = LicensePolicy(denylist={"SSPL-1.0"})
        decision = evaluate_inventory([{"name": "db", "license": "SSPL-1.0"}], policy)[0]
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "SSPL-1.0 is on the denylist")

    def test_copyleft_requires_review(self) -> None:
        decision = evaluate_inventory([{"name": "x", "license": "GPL-3.0-only"}], LicensePolicy())[0]
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reason, "GPL-3.0-only requires copyleft review")

    def test_matching_is_case_insensitive(self) -> None:
        policy = LicensePolicy(allowlist={"mit"}, denylist={"SSPL-1.0"})
        self.assertEqual(evaluate_inventory([{"name": "a", "license": "MIT"}], policy)[0].decision, PASS)
        self.assertEqual(evaluate_inventory([{"name": "a", "license": "sspl-1.0"}], policy)[0].decision, DENY)

    def test_empty_allowlist_allows_everything_not_denied(self) -> None:
        decision = evaluate_inventory([{"name": "a", "license": "Zlib"}], LicensePolicy())[0]
        self.assertEqual(decision.decision, PASS)

    def test_or_with_permitted_branch_passes(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"})
        decision = evaluate_inventory([{"name": "a", "license": "MIT OR BSD-3-Clause"}], policy)[0]
        self.assertEqual(decision.decision, PASS)

    def test_and_with_denied_branch_is_denied(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"})
        decision = evaluate_inventory([{"name": "a", "license": "MIT AND BSD-3-Clause"}], policy)[0]
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "BSD-3-Clause is not on the allowlist")

    def test_and_with_review_branch_needs_review(self) -> None:
        decision = evaluate_inventory([{"name": "a", "license": "MIT AND GPL-2.0-only"}], LicensePolicy())[0]
        self.assertEqual(decision.decision, REVIEW)

    def test_or_prefers_pass_over_review(self) -> None:
        decision = evaluate_inventory([{"name": "a", "license": "GPL-2.0-only OR MIT"}], LicensePolicy())[0]
        self.assertEqual(decision.decision, PASS)

    def test_or_of_two_denied_branches_is_denied(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"})
        decision = evaluate_inventory([{"name": "a", "license": "BSD-2-Clause OR ISC"}], policy)[0]
        self.assertEqual(decision.decision, DENY)

    def test_with_exception_matches_base_license(self) -> None:
        policy = LicensePolicy(allowlist={"Apache-2.0"})
        decision = evaluate_inventory(
            [{"name": "a", "license": "Apache-2.0 WITH LLVM-exception"}], policy
        )[0]
        self.assertEqual(decision.decision, PASS)

    def test_allowlisted_copyleft_still_needs_review(self) -> None:
        policy = LicensePolicy(allowlist={"GPL-2.0-only"})
        decision = evaluate_inventory([{"name": "a", "license": "GPL-2.0-only"}], policy)[0]
        self.assertEqual(decision.decision, REVIEW)

    def test_with_exception_on_denylist_by_full_term(self) -> None:
        policy = LicensePolicy(denylist={"GPL-2.0-only WITH Bad-exc"})
        decision = evaluate_inventory([{"name": "a", "license": "GPL-2.0-only WITH Bad-exc"}], policy)[0]
        self.assertEqual(decision.decision, DENY)

    def test_or_later_matches_plus_entry(self) -> None:
        policy = LicensePolicy(allowlist={"MIT+"})
        decision = evaluate_inventory([{"name": "a", "license": "MIT+"}], policy)[0]
        self.assertEqual(decision.decision, PASS)


class TestInventory(unittest.TestCase):
    def test_empty_inventory_yields_no_decisions(self) -> None:
        self.assertEqual(evaluate_inventory([], LicensePolicy()), [])

    def test_decisions_keep_input_order_and_fields(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"})
        components = [
            {"name": "one", "license": "MIT"},
            {"name": "two", "license": "GPL-2.0-only"},
        ]
        decisions = evaluate_inventory(components, policy)
        self.assertEqual([d.name for d in decisions], ["one", "two"])
        self.assertEqual(decisions[0].to_dict(), {
            "name": "one", "expression": "MIT", "decision": PASS, "reason": "MIT is permitted",
        })
        self.assertEqual(decisions[1].decision, DENY)

    def test_malformed_expression_is_invalid_and_fail_closed(self) -> None:
        decision = evaluate_inventory([{"name": "a", "license": "MIT XOR BSD"}], LicensePolicy())[0]
        self.assertEqual(decision.decision, INVALID)
        self.assertEqual(decision.expression, "MIT XOR BSD")
        self.assertIn("XOR", decision.reason)

    def test_missing_license_is_invalid(self) -> None:
        decision = evaluate_inventory([{"name": "a"}], LicensePolicy())[0]
        self.assertEqual(decision.decision, INVALID)
        self.assertEqual(decision.name, "a")

    def test_blank_name_is_invalid(self) -> None:
        decision = evaluate_inventory([{"name": " ", "license": "MIT"}], LicensePolicy())[0]
        self.assertEqual(decision.decision, INVALID)
        self.assertEqual(decision.name, "components[0]")

    def test_non_mapping_component_is_invalid(self) -> None:
        decisions = evaluate_inventory(["lodash"], LicensePolicy())
        self.assertEqual(decisions[0].decision, INVALID)
        self.assertEqual(decisions[0].reason, "component must be a mapping")

    def test_invalid_does_not_stop_other_components(self) -> None:
        components = [{"name": "bad", "license": "("}, {"name": "ok", "license": "MIT"}]
        decisions = evaluate_inventory(components, LicensePolicy())
        self.assertEqual([d.decision for d in decisions], [INVALID, PASS])

    def test_inventory_must_be_a_list(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a", "license": "MIT"}, LicensePolicy())

    def test_policy_must_be_license_policy(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory([], {"allowlist": ["MIT"]})

    def test_blank_policy_entry_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist={"MIT", " "})

    def test_policy_set_must_not_be_a_string(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")


if __name__ == "__main__":
    unittest.main()
