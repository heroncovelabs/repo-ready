import unittest

from repo_ready.license_gate_d25o6b_198 import (
    ALLOW,
    DENY,
    ERROR,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicenseExpressionError,
    LicenseNode,
    LicensePolicy,
    OrNode,
    PolicyError,
    UnknownOperatorError,
    WithNode,
    evaluate_inventory,
    gate_passes,
    license_ids,
    parse_expression,
    policy_status,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "Classpath-exception-2.0"}),
    denylist=frozenset({"SSPL-1.0"}),
    copyleft=frozenset({"GPL-2.0", "GPL-3.0"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseNode("MIT"))

    def test_or_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseNode("GPL-2.0", or_later=True))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode(LicenseNode("MIT"), AndNode(LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndNode(OrNode(LicenseNode("MIT"), LicenseNode("Apache-2.0")), LicenseNode("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("MIT AND (GPL-2.0 OR (BSD-3-Clause AND Apache-2.0))")
        self.assertEqual(
            node,
            AndNode(
                LicenseNode("MIT"),
                OrNode(
                    LicenseNode("GPL-2.0"),
                    AndNode(LicenseNode("BSD-3-Clause"), LicenseNode("Apache-2.0")),
                ),
            ),
        )

    def test_and_is_left_associative(self) -> None:
        node = parse_expression("MIT AND BSD-3-Clause AND Apache-2.0")
        self.assertEqual(
            node,
            AndNode(AndNode(LicenseNode("MIT"), LicenseNode("BSD-3-Clause")), LicenseNode("Apache-2.0")),
        )

    def test_with_binds_to_its_license(self) -> None:
        node = parse_expression("GPL-2.0 WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrNode(
                WithNode(LicenseNode("GPL-2.0"), "Classpath-exception-2.0"),
                LicenseNode("MIT"),
            ),
        )

    def test_with_inside_and(self) -> None:
        node = parse_expression("MIT AND GPL-2.0 WITH Classpath-exception-2.0")
        self.assertEqual(
            node,
            AndNode(LicenseNode("MIT"), WithNode(LicenseNode("GPL-2.0"), "Classpath-exception-2.0")),
        )

    def test_license_ids_in_source_order(self) -> None:
        node = parse_expression("(MIT OR GPL-2.0 WITH Classpath-exception-2.0) AND BSD-3-Clause")
        self.assertEqual(license_ids(node), ["MIT", "GPL-2.0", "BSD-3-Clause"])

    def test_whitespace_is_flexible(self) -> None:
        self.assertEqual(parse_expression("(MIT)OR(Apache-2.0)"), OrNode(LicenseNode("MIT"), LicenseNode("Apache-2.0")))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_non_string_is_type_error(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_expression(value)  # type: ignore[arg-type]

    def test_dangling_operators(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT WITH", "MIT AND OR BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD-3-Clause)", "()", "MIT ()"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_with_without_exception_or_on_group(self) -> None:
        for text in ("MIT WITH AND BSD-3-Clause", "(MIT OR BSD-3-Clause) WITH Classpath-exception-2.0"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_two_expressions_without_operator(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT BSD-3-Clause")

    def test_double_with(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0 WITH Classpath-exception-2.0 WITH Other")

    def test_illegal_characters(self) -> None:
        for text in ("MIT; BSD", "MIT/BSD", "MIT,BSD", "+MIT", "MIT++"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unknown_operators_are_rejected(self) -> None:
        for text in ("MIT and BSD-3-Clause", "MIT or BSD-3-Clause", "MIT WITHOUT Classpath-exception-2.0", "MIT NOT BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(UnknownOperatorError):
                    parse_expression(text)

    def test_unknown_operator_is_a_license_expression_error(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))


class TestPolicyStatus(unittest.TestCase):
    def test_allowed_license(self) -> None:
        self.assertEqual(policy_status("MIT", POLICY), "allowed")

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(policy_status("WTFPL", POLICY), "denied")

    def test_denylisted_license_is_denied(self) -> None:
        self.assertEqual(policy_status("SSPL-1.0", POLICY), "denied")

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(policy_status("GPL-2.0", POLICY), "review")

    def test_and_takes_worst_side(self) -> None:
        self.assertEqual(policy_status("MIT AND GPL-2.0", POLICY), "review")
        self.assertEqual(policy_status("MIT AND SSPL-1.0", POLICY), "denied")
        self.assertEqual(policy_status("GPL-2.0 AND SSPL-1.0", POLICY), "denied")
        self.assertEqual(policy_status("MIT AND Apache-2.0", POLICY), "allowed")

    def test_or_takes_best_side(self) -> None:
        self.assertEqual(policy_status("GPL-2.0 OR MIT", POLICY), "allowed")
        self.assertEqual(policy_status("GPL-2.0 OR SSPL-1.0", POLICY), "review")
        self.assertEqual(policy_status("SSPL-1.0 OR WTFPL", POLICY), "denied")

    def test_precedence_in_status(self) -> None:
        # MIT OR (GPL-2.0 AND SSPL-1.0): the OR's best side is MIT.
        self.assertEqual(policy_status("MIT OR GPL-2.0 AND SSPL-1.0", POLICY), "allowed")
        # (MIT OR GPL-2.0) AND SSPL-1.0: the AND's worst side is SSPL-1.0.
        self.assertEqual(policy_status("(MIT OR GPL-2.0) AND SSPL-1.0", POLICY), "denied")

    def test_with_exception_is_judged_on_its_license(self) -> None:
        self.assertEqual(policy_status("GPL-2.0 WITH Classpath-exception-2.0", POLICY), "review")
        self.assertEqual(policy_status("MIT WITH Classpath-exception-2.0", POLICY), "allowed")

    def test_or_later_is_judged_on_its_base_id(self) -> None:
        self.assertEqual(policy_status("GPL-2.0+", POLICY), "review")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            policy_status("MIT AND", POLICY)

    def test_non_policy_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            policy_status("MIT", {"allowlist": ["MIT"]})  # type: ignore[arg-type]


class TestPolicyValidation(unittest.TestCase):
    def test_sets_are_required(self) -> None:
        with self.assertRaises(PolicyError):
            LicensePolicy(allowlist=["MIT"])  # type: ignore[arg-type]

    def test_entries_must_be_non_empty_strings(self) -> None:
        for bad in ({""}, {"  "}, {3}):
            with self.subTest(bad=bad):
                with self.assertRaises(PolicyError):
                    LicensePolicy(allowlist=frozenset(bad))  # type: ignore[arg-type]


class TestEvaluateInventory(unittest.TestCase):
    def test_per_component_decisions_in_input_order(self) -> None:
        components = [
            {"name": "alpha", "license": "MIT"},
            {"name": "beta", "license": "GPL-2.0"},
            {"name": "gamma", "license": "SSPL-1.0 OR WTFPL"},
            {"name": "delta", "license": "MIT AND (GPL-2.0 OR BSD-3-Clause)"},
        ]
        decisions = evaluate_inventory(components, POLICY)
        self.assertEqual(
            decisions,
            [
                ComponentDecision("alpha", "MIT", ALLOW, ()),
                ComponentDecision("beta", "GPL-2.0", REVIEW, ("GPL-2.0 requires copyleft review",)),
                ComponentDecision("gamma", "SSPL-1.0 OR WTFPL", DENY, ("SSPL-1.0 is denied", "WTFPL is denied")),
                ComponentDecision("delta", "MIT AND (GPL-2.0 OR BSD-3-Clause)", ALLOW, ()),
            ],
        )

    def test_malformed_expression_is_error_and_others_still_evaluate(self) -> None:
        components = [{"name": "bad", "license": "MIT XOR BSD-3-Clause"}, {"name": "good", "license": "MIT"}]
        decisions = evaluate_inventory(components, POLICY)
        self.assertEqual(decisions[0].decision, ERROR)
        self.assertEqual(decisions[0].expression, "MIT XOR BSD-3-Clause")
        self.assertEqual(len(decisions[0].reasons), 1)
        self.assertEqual(decisions[1], ComponentDecision("good", "MIT", ALLOW, ()))

    def test_unknown_operator_component_is_error(self) -> None:
        decisions = evaluate_inventory([{"name": "x", "license": "MIT and BSD-3-Clause"}], POLICY)
        self.assertEqual(decisions[0].decision, ERROR)

    def test_empty_inventory_passes(self) -> None:
        decisions = evaluate_inventory([], POLICY)
        self.assertEqual(decisions, [])
        self.assertTrue(gate_passes(decisions))

    def test_to_dict(self) -> None:
        decision = ComponentDecision("alpha", "MIT", ALLOW, ())
        self.assertEqual(
            decision.to_dict(),
            {"name": "alpha", "expression": "MIT", "decision": "allow", "reasons": []},
        )

    def test_invalid_inventory_raises(self) -> None:
        bad_inventories = (
            "MIT",
            {"name": "x", "license": "MIT"},
            ["MIT"],
            [{"license": "MIT"}],
            [{"name": "  ", "license": "MIT"}],
            [{"name": "x"}],
            [{"name": "x", "license": "  "}],
            [{"name": "x", "license": None}],
        )
        for components in bad_inventories:
            with self.subTest(components=components):
                with self.assertRaises(PolicyError):
                    evaluate_inventory(components, POLICY)

    def test_policy_must_be_license_policy(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory([{"name": "x", "license": "MIT"}], None)  # type: ignore[arg-type]


class TestGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        decisions = evaluate_inventory([{"name": "a", "license": "MIT"}], POLICY)
        self.assertTrue(gate_passes(decisions))

    def test_review_fails_gate(self) -> None:
        decisions = evaluate_inventory([{"name": "a", "license": "MIT"}, {"name": "b", "license": "GPL-2.0"}], POLICY)
        self.assertFalse(gate_passes(decisions))

    def test_deny_fails_gate(self) -> None:
        self.assertFalse(gate_passes(evaluate_inventory([{"name": "a", "license": "SSPL-1.0"}], POLICY)))

    def test_error_fails_gate(self) -> None:
        self.assertFalse(gate_passes(evaluate_inventory([{"name": "a", "license": "MIT OR"}], POLICY)))


if __name__ == "__main__":
    unittest.main()
