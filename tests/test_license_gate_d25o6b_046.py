import unittest

from repo_ready.license_gate_d25o6b_046 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    ComponentDecision,
    License,
    LicenseExpressionError,
    Or,
    With,
    evaluate_expression,
    evaluate_policy,
    parse_expression,
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C == A OR (B AND C)
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        # (A OR B) AND C
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND ISC) OR (GPL-2.0-only AND BSD-2-Clause))")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), License("ISC"))),
                    And((License("GPL-2.0-only"), License("BSD-2-Clause"))),
                )
            ),
        )

    def test_flat_and_chain_has_all_operands(self) -> None:
        node = parse_expression("MIT AND ISC AND Zlib")
        self.assertEqual(node, And((License("MIT"), License("ISC"), License("Zlib"))))

    def test_with_binds_tighter_than_and(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            And((With(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_with_inside_parentheses(self) -> None:
        node = parse_expression("(GPL-2.0-or-later WITH GCC-exception-2.0) OR MIT")
        self.assertEqual(
            node,
            Or((With(License("GPL-2.0-or-later"), "GCC-exception-2.0"), License("MIT"))),
        )

    def test_or_or_plus_suffix_is_part_of_identifier(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_expression("  MIT  "), License("MIT"))

    def test_str_round_trip_is_readable(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(str(node), "(GPL-2.0-only WITH Classpath-exception-2.0 AND MIT)")


class TestSyntaxErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)

    def test_empty_and_blank_rejected(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaisesRegex(LicenseExpressionError, "empty"):
                    parse_expression(value)

    def test_unbalanced_parentheses(self) -> None:
        for value in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)

    def test_dangling_operator(self) -> None:
        for value in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT AND OR ISC"):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)

    def test_unknown_operator_rejected(self) -> None:
        for value in ("MIT XOR ISC", "MIT and ISC", "MIT NOT ISC", "MIT & ISC"):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)

    def test_with_needs_license_and_exception(self) -> None:
        for value in ("MIT WITH", "WITH Classpath-exception-2.0", "(MIT OR ISC) WITH GCC-exception-2.0"):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)

    def test_with_exception_cannot_be_operator(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH AND MIT")

    def test_stray_characters_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT; ISC")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertTrue(evaluate_expression("MIT", ["MIT"]))
        self.assertFalse(evaluate_expression("MIT", ["ISC"]))

    def test_and_needs_every_operand(self) -> None:
        self.assertTrue(evaluate_expression("MIT AND ISC", ["MIT", "ISC"]))
        self.assertFalse(evaluate_expression("MIT AND ISC", ["MIT"]))

    def test_or_needs_one_operand(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR ISC", ["ISC"]))
        self.assertFalse(evaluate_expression("MIT OR ISC", ["Zlib"]))

    def test_nested_precedence_is_respected(self) -> None:
        # MIT OR (ISC AND Zlib): allowed {ISC} alone does not satisfy it
        self.assertTrue(evaluate_expression("MIT OR ISC AND Zlib", ["MIT"]))
        self.assertFalse(evaluate_expression("MIT OR ISC AND Zlib", ["ISC"]))
        self.assertTrue(evaluate_expression("MIT OR ISC AND Zlib", ["ISC", "Zlib"]))

    def test_parentheses_change_result(self) -> None:
        # (MIT OR ISC) AND Zlib needs Zlib and one of MIT/ISC
        self.assertFalse(evaluate_expression("(MIT OR ISC) AND Zlib", ["MIT"]))
        self.assertTrue(evaluate_expression("(MIT OR ISC) AND Zlib", ["MIT", "Zlib"]))

    def test_with_exception_does_not_change_license_check(self) -> None:
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", ["GPL-2.0-only"]))
        self.assertFalse(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", ["Classpath-exception-2.0"]))

    def test_empty_allowed_set_denies_everything(self) -> None:
        self.assertFalse(evaluate_expression("MIT", []))

    def test_malformed_allowed_rejected(self) -> None:
        for allowed in ("MIT", None, ["MIT", ""], [3]):
            with self.subTest(allowed=allowed):
                with self.assertRaises(LicenseExpressionError):
                    evaluate_expression("MIT", allowed)

    def test_malformed_expression_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT AND", ["MIT"])


class TestEvaluatePolicy(unittest.TestCase):
    def test_allowlisted_component_is_allowed(self) -> None:
        decisions = evaluate_policy([{"name": "requests", "license": "Apache-2.0"}], ["Apache-2.0"])
        self.assertEqual(decisions, [ComponentDecision("requests", "Apache-2.0", ALLOW, ())])

    def test_unlisted_license_is_denied(self) -> None:
        decisions = evaluate_policy([{"name": "x", "license": "SSPL-1.0"}], ["MIT"])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("no allowed license option satisfies the expression",))

    def test_denylisted_license_is_denied_with_reason(self) -> None:
        decisions = evaluate_policy(
            [{"name": "x", "license": "MIT"}], ["MIT"], denylist=["MIT"]
        )
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("license 'MIT' is denied",))

    def test_or_with_one_allowed_option_is_allowed(self) -> None:
        decisions = evaluate_policy([{"name": "x", "license": "MIT OR SSPL-1.0"}], ["MIT"])
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_and_with_unallowed_operand_is_denied(self) -> None:
        decisions = evaluate_policy([{"name": "x", "license": "MIT AND SSPL-1.0"}], ["MIT"])
        self.assertEqual(decisions[0].decision, DENY)

    def test_denylist_overrides_allowlist_inside_or(self) -> None:
        decisions = evaluate_policy(
            [{"name": "x", "license": "MIT OR ISC"}], ["MIT", "ISC"], denylist=["MIT", "ISC"]
        )
        self.assertEqual(decisions[0].decision, DENY)

    def test_copyleft_license_needs_review(self) -> None:
        decisions = evaluate_policy([{"name": "x", "license": "GPL-3.0-only"}], ["GPL-3.0-only"])
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertEqual(decisions[0].reasons, ("copyleft license 'GPL-3.0-only' requires review",))

    def test_or_with_non_copyleft_option_is_allowed(self) -> None:
        decisions = evaluate_policy(
            [{"name": "x", "license": "GPL-3.0-only OR MIT"}], ["GPL-3.0-only", "MIT"]
        )
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_and_with_copyleft_operand_needs_review(self) -> None:
        decisions = evaluate_policy(
            [{"name": "x", "license": "GPL-3.0-only AND MIT"}], ["GPL-3.0-only", "MIT"]
        )
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_custom_copyleft_set_is_used(self) -> None:
        decisions = evaluate_policy(
            [{"name": "x", "license": "MIT"}], ["MIT"], copyleft=["MIT"]
        )
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_decisions_keep_input_order(self) -> None:
        components = [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "SSPL-1.0"},
            {"name": "c", "license": "GPL-3.0-only"},
        ]
        decisions = evaluate_policy(components, ["MIT", "GPL-3.0-only"])
        self.assertEqual([d.name for d in decisions], ["a", "b", "c"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY, REVIEW])

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_policy([], ["MIT"]), [])

    def test_with_exception_is_judged_by_license(self) -> None:
        decisions = evaluate_policy(
            [{"name": "x", "license": "GPL-2.0-only WITH Classpath-exception-2.0"}],
            ["GPL-2.0-only"],
        )
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_decision_to_dict(self) -> None:
        decision = evaluate_policy([{"name": "x", "license": "MIT"}], ["MIT"])[0]
        self.assertEqual(
            decision.to_dict(),
            {"name": "x", "license": "MIT", "decision": ALLOW, "reasons": []},
        )

    def test_malformed_inventory_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_policy({"name": "x"}, ["MIT"])

    def test_malformed_component_rejected(self) -> None:
        bad_components = [
            ["x"],
            [{"license": "MIT"}],
            [{"name": "", "license": "MIT"}],
            [{"name": "x"}],
            [{"name": "x", "license": 3}],
            [{"name": "x", "license": "MIT AND"}],
        ]
        for components in bad_components:
            with self.subTest(components=components):
                with self.assertRaises(LicenseExpressionError):
                    evaluate_policy(components, ["MIT"])

    def test_malformed_policy_sets_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_policy([], "MIT")
        with self.assertRaises(LicenseExpressionError):
            evaluate_policy([], ["MIT"], denylist=[""])


if __name__ == "__main__":
    unittest.main()
