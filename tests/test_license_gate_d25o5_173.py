import unittest

from repo_ready.license_gate_d25o5_173 import (
    ALLOWED,
    DENIED,
    REVIEW,
    Compound,
    ComponentDecision,
    LicenseId,
    LicensePolicy,
    SpdxSyntaxError,
    evaluate_component,
    evaluate_inventory,
    gate_passes,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denied=frozenset({"SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "MPL-2.0"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_id(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseId("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Compound(
                "OR",
                (
                    LicenseId("MIT"),
                    Compound("AND", (LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause"))),
                ),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Compound(
                "AND",
                (
                    Compound("OR", (LicenseId("MIT"), LicenseId("Apache-2.0"))),
                    LicenseId("BSD-3-Clause"),
                ),
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("MIT AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            tree,
            Compound(
                "AND",
                (
                    LicenseId("MIT"),
                    Compound(
                        "OR",
                        (
                            LicenseId("BSD-3-Clause"),
                            Compound("AND", (LicenseId("ISC"), LicenseId("Zlib"))),
                        ),
                    ),
                ),
            ),
        )

    def test_chained_and_is_flat(self) -> None:
        tree = parse_expression("A AND B AND C")
        self.assertEqual(tree, Compound("AND", (LicenseId("A"), LicenseId("B"), LicenseId("C"))))


class TestParseWith(unittest.TestCase):
    def test_with_attaches_exception_to_id(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            LicenseId("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            tree,
            Compound("AND", (LicenseId("MIT"), LicenseId("GPL-2.0-only", "Classpath-exception-2.0"))),
        )

    def test_with_on_parenthesised_group_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR BSD-3-Clause) WITH Classpath-exception-2.0")

    def test_with_without_exception_is_rejected(self) -> None:
        for text in ("MIT WITH", "MIT WITH AND BSD-3-Clause", "MIT WITH )"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_double_with_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT WITH A-exc WITH B-exc")


class TestParseErrors(unittest.TestCase):
    def test_empty_and_blank_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_unbalanced_parentheses_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD-3-Clause)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_dangling_operator_rejected(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR OR BSD-3-Clause", "AND"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unknown_operator_rejected(self) -> None:
        for text in ("MIT XOR BSD-3-Clause", "MIT and BSD-3-Clause", "MIT NOT ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_invalid_identifier_rejected(self) -> None:
        for text in ("MIT!", "-MIT", "MIT,BSD"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestPolicyConstruction(unittest.TestCase):
    def test_overlapping_lists_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"MIT"}))

    def test_invalid_id_in_policy_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            LicensePolicy(allowed=frozenset({"not valid"}))

    def test_string_instead_of_collection_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowed="MIT")


class TestEvaluation(unittest.TestCase):
    def _decision(self, expression: str) -> str:
        return evaluate_component({"name": "pkg", "license": expression}, POLICY).decision

    def test_allowed_single(self) -> None:
        self.assertEqual(self._decision("MIT"), ALLOWED)

    def test_denied_single(self) -> None:
        self.assertEqual(self._decision("SSPL-1.0"), DENIED)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(self._decision("GPL-2.0-only"), REVIEW)

    def test_unknown_license_fails_closed_to_review(self) -> None:
        self.assertEqual(self._decision("Proprietary-1.0"), REVIEW)

    def test_and_with_denied_is_denied(self) -> None:
        self.assertEqual(self._decision("MIT AND SSPL-1.0"), DENIED)

    def test_and_with_review_is_review(self) -> None:
        self.assertEqual(self._decision("MIT AND GPL-2.0-only"), REVIEW)

    def test_or_picks_best_alternative(self) -> None:
        self.assertEqual(self._decision("GPL-2.0-only OR MIT"), ALLOWED)
        self.assertEqual(self._decision("SSPL-1.0 OR GPL-2.0-only"), REVIEW)
        self.assertEqual(self._decision("SSPL-1.0 OR Proprietary-1.0"), REVIEW)

    def test_or_of_only_denied_is_denied(self) -> None:
        self.assertEqual(self._decision("SSPL-1.0 OR SSPL-1.0"), DENIED)

    def test_precedence_in_evaluation(self) -> None:
        # MIT OR (GPL AND SSPL): the OR is satisfied by MIT.
        self.assertEqual(self._decision("MIT OR GPL-2.0-only AND SSPL-1.0"), ALLOWED)
        # (MIT OR SSPL) AND GPL: the AND is held back for review.
        self.assertEqual(self._decision("(MIT OR SSPL-1.0) AND GPL-2.0-only"), REVIEW)

    def test_with_exception_uses_base_license_decision(self) -> None:
        self.assertEqual(self._decision("GPL-2.0-only WITH Classpath-exception-2.0"), REVIEW)
        self.assertEqual(self._decision("MIT WITH LLVM-exception"), ALLOWED)

    def test_component_decision_fields(self) -> None:
        decision = evaluate_component({"name": " left-pad ", "license": " MIT "}, POLICY)
        self.assertEqual(decision, ComponentDecision("left-pad", "MIT", ALLOWED))
        self.assertEqual(
            decision.to_dict(), {"name": "left-pad", "license": "MIT", "decision": ALLOWED}
        )

    def test_component_must_be_mapping_with_name(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_component("MIT", POLICY)
        for component in ({"license": "MIT"}, {"name": " ", "license": "MIT"}):
            with self.subTest(component=component):
                with self.assertRaises(SpdxSyntaxError):
                    evaluate_component(component, POLICY)

    def test_component_with_malformed_license_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_component({"name": "pkg", "license": "MIT OR"}, POLICY)

    def test_policy_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_component({"name": "pkg", "license": "MIT"}, {"allowed": ["MIT"]})


class TestInventory(unittest.TestCase):
    def test_empty_inventory_passes(self) -> None:
        decisions = evaluate_inventory([], POLICY)
        self.assertEqual(decisions, [])
        self.assertTrue(gate_passes(decisions))

    def test_all_allowed_passes(self) -> None:
        inventory = [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0"}]
        decisions = evaluate_inventory(inventory, POLICY)
        self.assertEqual([d.decision for d in decisions], [ALLOWED, ALLOWED])
        self.assertTrue(gate_passes(decisions))

    def test_one_denied_fails_gate_and_keeps_order(self) -> None:
        inventory = [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "SSPL-1.0"},
            {"name": "c", "license": "GPL-2.0-only"},
        ]
        decisions = evaluate_inventory(inventory, POLICY)
        self.assertEqual([d.name for d in decisions], ["a", "b", "c"])
        self.assertEqual([d.decision for d in decisions], [ALLOWED, DENIED, REVIEW])
        self.assertFalse(gate_passes(decisions))

    def test_review_alone_fails_gate(self) -> None:
        decisions = evaluate_inventory([{"name": "c", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(gate_passes(decisions))

    def test_inventory_must_be_list_or_tuple(self) -> None:
        for value in ({"name": "a", "license": "MIT"}, "MIT", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    evaluate_inventory(value, POLICY)

    def test_tuple_inventory_accepted(self) -> None:
        decisions = evaluate_inventory(({"name": "a", "license": "MIT"},), POLICY)
        self.assertEqual(decisions, [ComponentDecision("a", "MIT", ALLOWED)])


if __name__ == "__main__":
    unittest.main()
