import unittest

from repo_ready.license_gate_d26o8b_073 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    ComponentDecision,
    License,
    Or,
    SpdxSyntaxError,
    With,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("MIT AND ((GPL-2.0-only OR LGPL-2.1-only) AND ISC)")
        self.assertEqual(
            tree,
            And(
                (
                    License("MIT"),
                    And((Or((License("GPL-2.0-only"), License("LGPL-2.1-only"))), License("ISC"))),
                )
            ),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            tree,
            And((With(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_suffix_is_part_of_identifier(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT  "), License("MIT"))

    def test_chained_and_is_flat(self) -> None:
        self.assertEqual(
            parse_expression("A AND B AND C"),
            And((License("A"), License("B"), License("C"))),
        )


class TestEvaluate(unittest.TestCase):
    def test_and_needs_every_operand(self) -> None:
        self.assertTrue(evaluate_expression("MIT AND ISC", ["MIT", "ISC"]))
        self.assertFalse(evaluate_expression("MIT AND ISC", ["MIT"]))

    def test_or_needs_any_operand(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only", ["GPL-3.0-only"]))
        self.assertFalse(evaluate_expression("MIT OR GPL-3.0-only", ["BSD-3-Clause"]))

    def test_nested_precedence_is_respected(self) -> None:
        # MIT OR (Apache AND BSD): Apache alone is not enough.
        expr = "MIT OR Apache-2.0 AND BSD-3-Clause"
        self.assertTrue(evaluate_expression(expr, ["MIT"]))
        self.assertFalse(evaluate_expression(expr, ["Apache-2.0"]))
        self.assertTrue(evaluate_expression(expr, ["Apache-2.0", "BSD-3-Clause"]))

    def test_parentheses_change_result(self) -> None:
        # (MIT OR Apache) AND BSD: MIT alone is not enough without BSD.
        expr = "(MIT OR Apache-2.0) AND BSD-3-Clause"
        self.assertFalse(evaluate_expression(expr, ["MIT"]))
        self.assertTrue(evaluate_expression(expr, ["MIT", "BSD-3-Clause"]))

    def test_with_is_satisfied_by_its_license(self) -> None:
        self.assertTrue(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", ["GPL-2.0-only"])
        )
        self.assertFalse(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", ["MIT"])
        )

    def test_tuple_and_set_allowed_collections(self) -> None:
        self.assertTrue(evaluate_expression("MIT", ("MIT",)))
        self.assertTrue(evaluate_expression("MIT", {"MIT"}))
        self.assertTrue(evaluate_expression("MIT", frozenset({"MIT"})))

    def test_empty_allowed_denies_everything(self) -> None:
        self.assertFalse(evaluate_expression("MIT", []))

    def test_allowed_must_be_collection_of_strings(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", "MIT")
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", ["MIT", 3])


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_expressions(self) -> None:
        for expr in ("", "   "):
            with self.subTest(expr=expr):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(expr)

    def test_non_string_expression(self) -> None:
        for expr in (None, 3, ["MIT"]):
            with self.subTest(expr=expr):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(expr)

    def test_unbalanced_parentheses(self) -> None:
        for expr in ("(MIT", "MIT)", "((MIT OR ISC)", "MIT OR ISC)"):
            with self.subTest(expr=expr):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(expr)

    def test_dangling_operator(self) -> None:
        for expr in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR ISC", "()"):
            with self.subTest(expr=expr):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(expr)

    def test_unknown_operator_is_rejected(self) -> None:
        for expr in ("MIT XOR ISC", "MIT NOT ISC", "MIT & ISC"):
            with self.subTest(expr=expr):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(expr)

    def test_with_requires_exception(self) -> None:
        for expr in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT", "WITH Foo"):
            with self.subTest(expr=expr):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(expr)

    def test_with_on_compound_expression_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_stray_character_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT; ISC")

    def test_evaluate_propagates_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND", ["MIT"])


def _component(name, license_expr):
    return {"name": name, "license": license_expr}


class TestInventoryPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = {
            "allowlist": ["MIT", "Apache-2.0", "BSD-3-Clause"],
            "denylist": ["AGPL-3.0-only"],
            "copyleft_review": ["LGPL-2.1-only"],
        }

    def test_allowed_component_passes(self) -> None:
        decisions = evaluate_inventory([_component("left-pad", "MIT")], self.policy)
        self.assertEqual(
            decisions,
            [ComponentDecision("left-pad", "MIT", ALLOW, ())],
        )

    def test_not_allowlisted_component_is_denied(self) -> None:
        decisions = evaluate_inventory([_component("x", "ISC")], self.policy)
        self.assertEqual(decisions[0].status, DENY)
        self.assertEqual(decisions[0].reasons, ("not allowlisted",))

    def test_denylisted_component_is_denied(self) -> None:
        decisions = evaluate_inventory([_component("srv", "AGPL-3.0-only")], self.policy)
        self.assertEqual(decisions[0].status, DENY)
        self.assertEqual(decisions[0].reasons, ("denylisted: AGPL-3.0-only",))

    def test_or_alternative_avoids_denylist(self) -> None:
        decisions = evaluate_inventory([_component("dual", "AGPL-3.0-only OR MIT")], self.policy)
        self.assertEqual(decisions[0].status, ALLOW)

    def test_and_with_denylisted_license_is_denied(self) -> None:
        decisions = evaluate_inventory([_component("mix", "MIT AND AGPL-3.0-only")], self.policy)
        self.assertEqual(decisions[0].status, DENY)
        self.assertEqual(decisions[0].reasons, ("denylisted: AGPL-3.0-only",))

    def test_or_with_unlisted_alternatives_is_denied(self) -> None:
        decisions = evaluate_inventory([_component("alt", "ISC OR WTFPL")], self.policy)
        self.assertEqual(decisions[0].status, DENY)

    def test_copyleft_review_flags_component(self) -> None:
        decisions = evaluate_inventory([_component("lib", "LGPL-2.1-only OR MIT")], self.policy)
        self.assertEqual(decisions[0].status, REVIEW)
        self.assertEqual(decisions[0].reasons, ("copyleft review: LGPL-2.1-only",))

    def test_with_exception_on_allowlisted_license_passes(self) -> None:
        policy = {"allowlist": ["GPL-2.0-only"]}
        decisions = evaluate_inventory(
            [_component("rt", "GPL-2.0-only WITH Classpath-exception-2.0")], policy
        )
        self.assertEqual(decisions[0].status, ALLOW)

    def test_empty_inventory_yields_no_decisions(self) -> None:
        self.assertEqual(evaluate_inventory([], self.policy), [])

    def test_empty_policy_denies_everything(self) -> None:
        decisions = evaluate_inventory([_component("a", "MIT")], {})
        self.assertEqual(decisions[0].status, DENY)

    def test_decisions_keep_input_order_and_status_mix(self) -> None:
        components = [
            _component("ok", "MIT"),
            _component("bad", "AGPL-3.0-only"),
            _component("review", "LGPL-2.1-only"),
        ]
        decisions = evaluate_inventory(components, self.policy)
        self.assertEqual([d.name for d in decisions], ["ok", "bad", "review"])
        self.assertEqual([d.status for d in decisions], [ALLOW, DENY, REVIEW])

    def test_to_dict(self) -> None:
        decision = ComponentDecision("a", "MIT", ALLOW, ())
        self.assertEqual(
            decision.to_dict(),
            {"name": "a", "expression": "MIT", "status": ALLOW, "reasons": ()},
        )

    def test_malformed_expression_fails_closed(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_inventory([_component("a", "MIT AND")], self.policy)

    def test_invalid_component_shape_is_rejected(self) -> None:
        bad_inputs = [
            ({"license": "MIT"}, ValueError),
            ({"name": "", "license": "MIT"}, ValueError),
            ({"name": "a"}, ValueError),
            ({"name": "a", "license": "  "}, ValueError),
            ("not-a-mapping", TypeError),
        ]
        for component, error in bad_inputs:
            with self.subTest(component=component):
                with self.assertRaises(error):
                    evaluate_inventory([component], self.policy)

    def test_components_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a", "license": "MIT"}, self.policy)

    def test_policy_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory([], ["MIT"])

    def test_policy_lists_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory([_component("a", "MIT")], {"allowlist": "MIT"})
        with self.assertRaises(TypeError):
            evaluate_inventory([_component("a", "MIT")], {"allowlist": ["MIT", ""]})


if __name__ == "__main__":
    unittest.main()
