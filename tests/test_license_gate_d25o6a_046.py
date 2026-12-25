import unittest

from repo_ready.license_gate_d25o6a_046 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    ComponentDecision,
    LicenseExpressionError,
    LicenseRef,
    OrExpr,
    WithExpr,
    evaluate_expression,
    evaluate_inventory,
    license_identifiers,
    parse_expression,
)


class TestParsing(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrExpr(
                (
                    LicenseRef("MIT"),
                    AndExpr((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndExpr(
                (
                    OrExpr((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                    LicenseRef("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT))")
        self.assertEqual(node, LicenseRef("MIT"))

    def test_with_exception_binds_tightest(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrExpr(
                (
                    WithExpr(LicenseRef("GPL-2.0-only", "Classpath-exception-2.0")),
                    LicenseRef("MIT"),
                )
            ),
        )

    def test_license_identifiers_are_distinct_in_order(self) -> None:
        node = parse_expression("MIT AND (MIT OR GPL-2.0 WITH Foo)")
        self.assertEqual(license_identifiers(node), ("MIT", "GPL-2.0"))

    def test_surrounding_whitespace_is_allowed(self) -> None:
        self.assertEqual(parse_expression("  MIT  "), LicenseRef("MIT"))


class TestEvaluation(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertTrue(evaluate_expression("MIT", ["MIT"]))
        self.assertFalse(evaluate_expression("MIT", ["BSD-3-Clause"]))

    def test_and_needs_all_operands(self) -> None:
        self.assertTrue(evaluate_expression("MIT AND BSD-3-Clause", ["MIT", "BSD-3-Clause"]))
        self.assertFalse(evaluate_expression("MIT AND BSD-3-Clause", ["MIT"]))

    def test_or_needs_one_operand(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR GPL-2.0", ["GPL-2.0"]))
        self.assertFalse(evaluate_expression("MIT OR GPL-2.0", []))

    def test_nested_precedence_is_respected(self) -> None:
        # MIT OR (Apache-2.0 AND BSD): Apache alone is not enough.
        expression = "MIT OR Apache-2.0 AND BSD-3-Clause"
        self.assertTrue(evaluate_expression(expression, ["MIT"]))
        self.assertFalse(evaluate_expression(expression, ["Apache-2.0"]))
        self.assertTrue(evaluate_expression(expression, ["Apache-2.0", "BSD-3-Clause"]))

    def test_parentheses_change_the_verdict(self) -> None:
        # (MIT OR Apache-2.0) AND BSD-3-Clause requires BSD even with MIT.
        expression = "(MIT OR Apache-2.0) AND BSD-3-Clause"
        self.assertFalse(evaluate_expression(expression, ["MIT"]))
        self.assertTrue(evaluate_expression(expression, ["MIT", "BSD-3-Clause"]))

    def test_with_exception_is_satisfied_by_base_license(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, ["GPL-2.0-only"]))
        self.assertFalse(evaluate_expression(expression, ["Classpath-exception-2.0"]))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_are_rejected(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH Foo WITH Bar",
            "(MIT) WITH Foo",
            "MIT $ BSD",
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_lowercase_operator_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT and Apache-2.0")

    def test_unknown_uppercase_operator_is_rejected(self) -> None:
        for expression in ("MIT XOR BSD-3-Clause", "MIT NOT BSD-3-Clause", "NOT MIT"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_non_string_expression_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)

    def test_evaluate_rejects_bad_approved_collection(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT", "MIT")
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT", [1])

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestInventoryPolicy(unittest.TestCase):
    def test_allowlisted_component_is_allowed(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "left-pad", "license": "MIT"}], {"allow": ["MIT"]}
        )
        self.assertEqual(
            decisions,
            [ComponentDecision("left-pad", "MIT", ALLOW, ())],
        )

    def test_license_outside_allowlist_needs_review(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "pkg", "license": "GPL-3.0-only"}], {"allow": ["MIT"]}
        )
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertEqual(decisions[0].reasons, ("license not on allowlist",))

    def test_denied_license_fails(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "pkg", "license": "GPL-3.0-only"}], {"deny": ["GPL-3.0-only"]}
        )
        self.assertEqual(
            decisions,
            [ComponentDecision("pkg", "GPL-3.0-only", DENY, ("denied license: GPL-3.0-only",))],
        )

    def test_or_with_a_clean_alternative_is_not_denied(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "pkg", "license": "MIT OR GPL-3.0-only"}], {"deny": ["GPL-3.0-only"]}
        )
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_and_with_denied_term_is_denied(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "pkg", "license": "MIT AND GPL-3.0-only"}], {"deny": ["GPL-3.0-only"]}
        )
        self.assertEqual(decisions[0].decision, DENY)

    def test_copyleft_needs_review_even_when_allowed(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "pkg", "license": "GPL-2.0-only"}],
            {"allow": ["GPL-2.0-only"], "copyleft": ["GPL-2.0-only"]},
        )
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertEqual(
            decisions[0].reasons,
            ("copyleft license requires review: GPL-2.0-only",),
        )

    def test_copyleft_or_with_permissive_alternative_is_allowed(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "pkg", "license": "MIT OR GPL-2.0-only"}],
            {"allow": ["MIT", "GPL-2.0-only"], "copyleft": ["GPL-2.0-only"]},
        )
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_with_exception_is_judged_by_base_license(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "pkg", "license": "GPL-2.0-only WITH Classpath-exception-2.0"}],
            {"deny": ["GPL-2.0-only"]},
        )
        self.assertEqual(decisions[0].decision, DENY)

    def test_results_keep_input_order_and_are_per_component(self) -> None:
        components = [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "GPL-3.0-only"},
            {"name": "c", "license": "GPL-3.0-only"},
        ]
        decisions = evaluate_inventory(components, {"allow": ["MIT"], "deny": ["GPL-3.0-only"]})
        self.assertEqual([d.name for d in decisions], ["a", "b", "c"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY, DENY])

    def test_no_allowlist_approves_unlisted_licenses(self) -> None:
        decisions = evaluate_inventory([{"name": "a", "license": "BSD-3-Clause"}], {})
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluate_inventory([], {"allow": ["MIT"]}), [])

    def test_decision_to_dict(self) -> None:
        decision = ComponentDecision("pkg", "MIT", ALLOW, ())
        self.assertEqual(
            decision.to_dict(),
            {"name": "pkg", "license": "MIT", "decision": ALLOW, "reasons": []},
        )


class TestInventoryErrors(unittest.TestCase):
    def test_malformed_policy_is_rejected(self) -> None:
        bad_policies = [
            None,
            ["MIT"],
            {"allow": "MIT"},
            {"allow": [""]},
            {"allow": ["MIT"], "deny": ["MIT"]},
            {"allow": ["MIT"], "unknown": []},
        ]
        for policy in bad_policies:
            with self.subTest(policy=policy):
                with self.assertRaises(LicenseExpressionError):
                    evaluate_inventory([{"name": "a", "license": "MIT"}], policy)

    def test_malformed_components_are_rejected(self) -> None:
        bad_components = [
            "not-a-list",
            ["MIT"],
            [{"license": "MIT"}],
            [{"name": " ", "license": "MIT"}],
            [{"name": "a"}],
            [{"name": "a", "license": ""}],
            [{"name": "a", "license": "MIT OR"}],
        ]
        for components in bad_components:
            with self.subTest(components=components):
                with self.assertRaises(LicenseExpressionError):
                    evaluate_inventory(components, {})


if __name__ == "__main__":
    unittest.main()
