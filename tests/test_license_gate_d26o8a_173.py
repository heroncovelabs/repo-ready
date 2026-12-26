import unittest

from repo_ready.license_gate_d26o8a_173 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    InventoryError,
    LicensePolicy,
    LicenseRef,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
    policy_from_mapping,
)


class TestParsePrecedence(unittest.TestCase):
    def test_simple_id(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-2.0")
        self.assertEqual(
            node,
            Compound(
                "OR",
                (LicenseRef("MIT"), Compound("AND", (LicenseRef("Apache-2.0"), LicenseRef("GPL-2.0")))),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND GPL-2.0")
        self.assertEqual(
            node,
            Compound(
                "AND",
                (Compound("OR", (LicenseRef("MIT"), LicenseRef("Apache-2.0"))), LicenseRef("GPL-2.0")),
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((A AND B) OR (C AND (D OR E)))")
        self.assertEqual(
            node,
            Compound(
                "OR",
                (
                    Compound("AND", (LicenseRef("A"), LicenseRef("B"))),
                    Compound(
                        "AND",
                        (LicenseRef("C"), Compound("OR", (LicenseRef("D"), LicenseRef("E")))),
                    ),
                ),
            ),
        )

    def test_chained_and_is_flat(self) -> None:
        node = parse_expression("A AND B AND C")
        self.assertEqual(node, Compound("AND", (LicenseRef("A"), LicenseRef("B"), LicenseRef("C"))))

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseRef("GPL-2.0", or_later=True))

    def test_with_exception_binds_tightest(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Compound(
                "OR",
                (
                    LicenseRef("GPL-2.0-only", exception="Classpath-exception-2.0"),
                    LicenseRef("MIT"),
                ),
            ),
        )

    def test_with_inside_and(self) -> None:
        node = parse_expression("MIT AND GPL-2.0+ WITH GCC-exception-3.1")
        self.assertEqual(
            node,
            Compound(
                "AND",
                (
                    LicenseRef("MIT"),
                    LicenseRef("GPL-2.0", or_later=True, exception="GCC-exception-3.1"),
                ),
            ),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_rejected(self) -> None:
        for text in ("", "   ", "\t"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_unknown_operator_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT NOT GPL-2.0"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR A)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_dangling_operator_rejected(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR GPL"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_needs_exception_id(self) -> None:
        for text in ("GPL-2.0 WITH", "GPL-2.0 WITH AND", "GPL-2.0 WITH MIT+"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_plus_after_with_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("GPL-2.0 WITH GCC-exception-3.1+")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT; Apache-2.0")

    def test_trailing_tokens_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT Apache-2.0")


class TestEvaluateExpression(unittest.TestCase):
    def test_simple_id(self) -> None:
        self.assertTrue(evaluate_expression(parse_expression("MIT"), {"MIT"}))
        self.assertFalse(evaluate_expression(parse_expression("MIT"), {"Apache-2.0"}))

    def test_and_needs_every_operand(self) -> None:
        node = parse_expression("MIT AND Apache-2.0")
        self.assertTrue(evaluate_expression(node, {"MIT", "Apache-2.0"}))
        self.assertFalse(evaluate_expression(node, {"MIT"}))

    def test_or_needs_one_operand(self) -> None:
        node = parse_expression("MIT OR Apache-2.0")
        self.assertTrue(evaluate_expression(node, {"Apache-2.0"}))
        self.assertFalse(evaluate_expression(node, {"BSD-3-Clause"}))

    def test_nested_precedence_changes_result(self) -> None:
        allowed = {"MIT", "GPL-2.0"}
        # MIT OR (Apache AND GPL): MIT alone satisfies it.
        self.assertTrue(evaluate_expression(parse_expression("MIT OR Apache-2.0 AND GPL-2.0"), allowed))
        # (MIT OR Apache) AND GPL: needs GPL plus one of MIT/Apache.
        self.assertTrue(evaluate_expression(parse_expression("(MIT OR Apache-2.0) AND GPL-2.0"), allowed))
        self.assertFalse(evaluate_expression(parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"), allowed))

    def test_with_exception_does_not_change_satisfaction(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluate_expression(node, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression(node, {"Classpath-exception-2.0"}))

    def test_or_later_requires_base_id(self) -> None:
        node = parse_expression("GPL-2.0+")
        self.assertTrue(evaluate_expression(node, {"GPL-2.0"}))
        self.assertFalse(evaluate_expression(node, {"GPL-3.0"}))


class TestPolicyFromMapping(unittest.TestCase):
    def test_builds_sets(self) -> None:
        policy = policy_from_mapping({"allow": ["MIT", " MIT "], "deny": ["AGPL-3.0-only"], "review": ["GPL-2.0"]})
        self.assertEqual(policy.allow, frozenset({"MIT"}))
        self.assertEqual(policy.deny, frozenset({"AGPL-3.0-only"}))
        self.assertEqual(policy.review, frozenset({"GPL-2.0"}))

    def test_missing_keys_are_empty(self) -> None:
        self.assertEqual(policy_from_mapping({}), LicensePolicy())

    def test_invalid_policies_rejected(self) -> None:
        bad = [
            "MIT",
            {"allow": "MIT"},
            {"allow": [""]},
            {"allow": [3]},
            {"allow": ["MIT"], "deny": ["MIT"]},
            {"allow": [], "unknown": []},
        ]
        for data in bad:
            with self.subTest(data=data):
                with self.assertRaises(InventoryError):
                    policy_from_mapping(data)


class TestEvaluateInventory(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
            deny=frozenset({"AGPL-3.0-only"}),
            review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
        )

    def test_allowed_component(self) -> None:
        [decision] = evaluate_inventory([{"name": "requests", "license": "Apache-2.0"}], self.policy)
        self.assertEqual(decision.name, "requests")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("Apache-2.0",))
        self.assertEqual(decision.reason, "allowed by policy")

    def test_denied_license(self) -> None:
        [decision] = evaluate_inventory([{"name": "x", "license": "AGPL-3.0-only"}], self.policy)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "denied license: AGPL-3.0-only")

    def test_unlisted_license_fails_allowlist(self) -> None:
        [decision] = evaluate_inventory([{"name": "x", "license": "Unlicense"}], self.policy)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "expression not satisfied by the allowlist")

    def test_copyleft_needs_review(self) -> None:
        [decision] = evaluate_inventory([{"name": "gplpkg", "license": "GPL-2.0-only"}], self.policy)
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reason, "copyleft review required: GPL-2.0-only")

    def test_or_choice_with_allowed_option_is_allowed(self) -> None:
        [decision] = evaluate_inventory([{"name": "dual", "license": "MIT OR GPL-2.0-only"}], self.policy)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("GPL-2.0-only", "MIT"))

    def test_and_with_review_license_needs_review(self) -> None:
        [decision] = evaluate_inventory([{"name": "mix", "license": "MIT AND GPL-2.0-only"}], self.policy)
        self.assertEqual(decision.decision, REVIEW)

    def test_and_with_unlisted_license_is_denied(self) -> None:
        [decision] = evaluate_inventory([{"name": "mix", "license": "MIT AND Unlicense"}], self.policy)
        self.assertEqual(decision.decision, DENY)

    def test_denied_id_wins_over_satisfiable_or(self) -> None:
        [decision] = evaluate_inventory(
            [{"name": "x", "license": "MIT OR AGPL-3.0-only"}], self.policy
        )
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "denied license: AGPL-3.0-only")

    def test_malformed_expression_is_denied_with_reason(self) -> None:
        [decision] = evaluate_inventory([{"name": "x", "license": "MIT XOR Apache-2.0"}], self.policy)
        self.assertEqual(decision.decision, DENY)
        self.assertTrue(decision.reason.startswith("malformed license expression:"))
        self.assertEqual(decision.licenses, ())

    def test_results_keep_input_order(self) -> None:
        components = [
            {"name": "b", "license": "GPL-2.0-only"},
            {"name": "a", "license": "MIT"},
            {"name": "c", "license": "Unlicense"},
        ]
        decisions = evaluate_inventory(components, self.policy)
        self.assertEqual([item.name for item in decisions], ["b", "a", "c"])
        self.assertEqual([item.decision for item in decisions], [REVIEW, ALLOW, DENY])

    def test_empty_inventory_yields_nothing(self) -> None:
        self.assertEqual(evaluate_inventory([], self.policy), [])
        self.assertEqual(evaluate_inventory((), self.policy), [])

    def test_to_dict(self) -> None:
        [decision] = evaluate_inventory([{"name": "requests", "license": "MIT"}], self.policy)
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "requests",
                "license": "MIT",
                "decision": ALLOW,
                "reason": "allowed by policy",
                "licenses": ["MIT"],
            },
        )

    def test_malformed_inventory_rejected(self) -> None:
        bad = [
            "MIT",
            [{"name": "x"}],
            [{"license": "MIT"}],
            [{"name": " ", "license": "MIT"}],
            [{"name": "x", "license": ""}],
            [42],
        ]
        for components in bad:
            with self.subTest(components=components):
                with self.assertRaises(InventoryError):
                    evaluate_inventory(components, self.policy)

    def test_policy_type_checked(self) -> None:
        with self.assertRaises(InventoryError):
            evaluate_inventory([], {"allow": ["MIT"]})


if __name__ == "__main__":
    unittest.main()
