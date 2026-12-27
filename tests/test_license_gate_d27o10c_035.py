import unittest

from repo_ready.license_gate_d27o10c_035 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    LicenseSyntaxError,
    Or,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only", "Proprietary"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0"],
)


def verdict(expr: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expr, policy).verdict


class TestParser(unittest.TestCase):
    def test_nested_and_binds_tighter_than_or(self) -> None:
        tree = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_spdx_expression("(MIT OR Apache-2.0) AND (ISC OR BSD-2-Clause)")
        self.assertEqual(
            tree,
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("ISC"), License("BSD-2-Clause")),
            ),
        )

    def test_with_exception_attaches_to_single_license(self) -> None:
        tree = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Or(License("GPL-2.0-only", False, "Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_suffix_is_kept(self) -> None:
        self.assertEqual(parse_spdx_expression("GPL-2.0+"), License("GPL-2.0", True, None))

    def test_deep_nesting_is_rejected_not_recursed_forever(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("(" * 200 + "MIT" + ")" * 200)


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_raises(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("   ")

    def test_dangling_operator_raises(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("MIT AND")

    def test_unbalanced_parentheses_raise(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("(MIT OR Apache-2.0")
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("MIT) OR Apache-2.0")

    def test_with_without_exception_raises(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("GPL-2.0-only WITH")

    def test_with_on_parenthesised_group_raises(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_empty_parentheses_raise(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("()")

    def test_illegal_character_raises(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression("MIT & ISC")

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_spdx_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_spdx_expression("MIT XOR Apache-2.0")
        with self.assertRaises(UnknownOperatorError):
            parse_spdx_expression("(MIT AND ISC) NOR BSD-2-Clause")

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(LicenseSyntaxError, LicenseExpressionError))
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))


class TestEvaluation(unittest.TestCase):
    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(verdict("WTFPL"), DENY)

    def test_review_list_gives_review(self) -> None:
        self.assertEqual(verdict("MPL-2.0"), REVIEW)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT"], copyleft_review=["MIT"])
        self.assertEqual(verdict("MIT", policy), DENY)

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(verdict("MIT OR AGPL-3.0-only"), ALLOW)
        self.assertEqual(verdict("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(verdict("MPL-2.0 AND MIT"), REVIEW)

    def test_one_forbidden_one_unknown_or_is_denied(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only OR WTFPL"), DENY)

    def test_nested_precedence_is_evaluated(self) -> None:
        # AND binds tighter: MIT OR (AGPL AND MIT) == MIT -> allow
        self.assertEqual(verdict("MIT OR AGPL-3.0-only AND MIT"), ALLOW)
        # (MIT OR AGPL) AND WTFPL -> deny
        self.assertEqual(verdict("(MIT OR AGPL-3.0-only) AND WTFPL"), DENY)

    def test_with_exception_listed_as_whole_is_allowed(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_with_exception_not_listed_falls_back_to_license_alone(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only WITH GCC-exception-3.1"), DENY)
        self.assertEqual(verdict("MPL-2.0 WITH GCC-exception-3.1"), REVIEW)

    def test_whole_lookup_beats_license_alone(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"), ALLOW)

    def test_identifiers_are_case_insensitive(self) -> None:
        self.assertEqual(verdict("mit"), ALLOW)
        self.assertEqual(verdict("gpl-2.0-ONLY with classpath-EXCEPTION-2.0"), ALLOW)
        self.assertEqual(verdict("agpl-3.0-only or wtfpl"), DENY)

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(verdict("mit or agpl-3.0-only"), ALLOW)

    def test_decision_lists_each_leaf(self) -> None:
        decision = evaluate_expression("MIT AND (MPL-2.0 OR WTFPL)", POLICY)
        self.assertEqual(decision.verdict, REVIEW)
        self.assertEqual([leaf.verdict for leaf in decision.leaves], [ALLOW, REVIEW, DENY])


class TestInventoryPolicy(unittest.TestCase):
    def test_policy_pass_when_all_components_allowed(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual([d.verdict for d in result.decisions], [ALLOW, ALLOW])

    def test_policy_fail_on_denied_component(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(result.passed)
        (bad,) = result.by_verdict(DENY)
        self.assertEqual(bad.name, "b")
        self.assertIn("AGPL-3.0-only", bad.reason)

    def test_policy_fail_on_review_component(self) -> None:
        result = evaluate_inventory([{"name": "c", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].verdict, REVIEW)

    def test_missing_license_denied_and_others_still_judged(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "no-license"},
                {"name": "ok", "license": "MIT"},
                {"name": "blank", "license": "   "},
            ],
            POLICY,
        )
        self.assertFalse(result.passed)
        self.assertEqual([d.verdict for d in result.decisions], [DENY, ALLOW, DENY])
        self.assertIn("missing", result.decisions[0].reason)

    def test_malformed_license_denied_with_reason(self) -> None:
        result = evaluate_inventory(
            [{"name": "bad", "license": "MIT AND"}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(result.decisions[0].verdict, DENY)
        self.assertIn("malformed", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].verdict, ALLOW)

    def test_unknown_operator_component_denied_not_raised(self) -> None:
        result = evaluate_inventory([{"name": "x", "license": "MIT XOR ISC"}], POLICY)
        self.assertEqual(result.decisions[0].verdict, DENY)
        self.assertIn("unknown operator", result.decisions[0].reason)

    def test_non_mapping_component_denied(self) -> None:
        result = evaluate_inventory(["MIT"], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].verdict, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
