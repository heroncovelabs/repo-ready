import unittest

from repo_ready.license_gate_d27o9b_058 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    Component,
    LicenseId,
    LicensePolicy,
    OrExpr,
    SPDXExpressionError,
    SPDXSyntaxError,
    SPDXUnknownOperatorError,
    WithExpr,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowed=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrExpr((LicenseId("MIT"), AndExpr((LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndExpr((OrExpr((LicenseId("MIT"), LicenseId("Apache-2.0"))), LicenseId("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self):
        node = parse_expression("((MIT AND (ISC OR BSD-2-Clause)))")
        self.assertEqual(
            node,
            AndExpr((LicenseId("MIT"), OrExpr((LicenseId("ISC"), LicenseId("BSD-2-Clause"))))),
        )

    def test_with_binds_to_single_id(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrExpr((WithExpr("GPL-2.0-only", "Classpath-exception-2.0"), LicenseId("MIT"))),
        )

    def test_with_on_parenthesised_group_is_syntax_error(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_keywords_case_insensitive_ids_preserved(self):
        self.assertEqual(parse_expression("mit or Apache-2.0"), OrExpr((LicenseId("mit"), LicenseId("Apache-2.0"))))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("   ")

    def test_dangling_operator(self):
        for expr in ("MIT AND", "MIT OR", "OR MIT"):
            with self.subTest(expr=expr), self.assertRaises(SPDXSyntaxError):
                parse_expression(expr)

    def test_unbalanced_parentheses(self):
        for expr in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(expr=expr), self.assertRaises(SPDXSyntaxError):
                parse_expression(expr)

    def test_missing_operator_between_ids(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT ISC")

    def test_with_without_exception(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("GPL-2.0-only WITH")
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("GPL-2.0-only WITH AND MIT")

    def test_non_string_expression(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operators_raise_dedicated_error(self):
        for expr in ("MIT XOR ISC", "MIT & ISC", "MIT && ISC", "MIT | ISC", "MIT/ISC", "NOT MIT", "MIT !ISC"):
            with self.subTest(expr=expr), self.assertRaises(SPDXUnknownOperatorError):
                parse_expression(expr)

    def test_unknown_operator_is_fail_closed_expression_error(self):
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("MIT XOR ISC", POLICY)

    def test_unexpected_character(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT, ISC")


class TestEvaluation(unittest.TestCase):
    def test_single_id_decisions(self):
        self.assertEqual(evaluate_expression("MIT", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY), DENY)

    def test_unlisted_id_is_denied(self):
        self.assertEqual(evaluate_expression("WTFPL", POLICY), DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-only", POLICY), DENY)

    def test_denied_wins_over_allowed(self):
        policy = LicensePolicy.from_lists(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy), DENY)

    def test_review_wins_over_allowed(self):
        policy = LicensePolicy.from_lists(allowed=["MIT"], copyleft_review=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy), REVIEW)

    def test_or_takes_best_and_takes_worst(self):
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY), DENY)
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY), REVIEW)

    def test_one_forbidden_one_unknown_or_is_denied(self):
        # Regression: must not pass just because one side is forbidden and the other unknown.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY), DENY)

    def test_nested_and_or_precedence_evaluation(self):
        # MIT OR (AGPL AND MPL) -> MIT wins as OR takes best.
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MPL-2.0", POLICY), ALLOW)
        # (MIT OR AGPL) AND MPL -> worst of (allow, review) = review.
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY), REVIEW)
        # (AGPL OR WTFPL) AND MIT -> deny.
        self.assertEqual(evaluate_expression("(AGPL-3.0-only OR WTFPL) AND MIT", POLICY), DENY)

    def test_with_whole_entry_allows_although_base_denied(self):
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY), DENY)

    def test_with_falls_back_to_license_alone(self):
        # Whole "MIT WITH Foo" is not listed, so MIT alone decides.
        self.assertEqual(evaluate_expression("MIT WITH Some-exception", POLICY), ALLOW)
        # Whole not listed and base unlisted: denied.
        self.assertEqual(evaluate_expression("WTFPL WITH Some-exception", POLICY), DENY)

    def test_with_whole_entry_denied_overrides_allowed_base(self):
        policy = LicensePolicy.from_lists(allowed=["MIT"], denied=["MIT WITH Bad-exception"])
        self.assertEqual(evaluate_expression("MIT WITH Bad-exception", policy), DENY)
        self.assertEqual(evaluate_expression("MIT WITH Other", policy), ALLOW)

    def test_with_whole_entry_is_case_insensitive(self):
        self.assertEqual(
            evaluate_expression("gpl-2.0-only with classpath-exception-2.0", POLICY), ALLOW
        )


class TestInventory(unittest.TestCase):
    def test_all_allowed_passes(self):
        result = evaluate_inventory(
            [Component("a", "MIT", "1.0"), {"name": "b", "version": "2", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.failures, ())
        self.assertEqual([d.decision for d in result.decisions], [ALLOW, ALLOW])

    def test_denied_component_fails_gate(self):
        result = evaluate_inventory([{"name": "x", "version": "1", "license": "AGPL-3.0-only"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertIn("denied", result.decisions[0].reason)

    def test_review_component_fails_gate_with_review_decision(self):
        result = evaluate_inventory([{"name": "y", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, REVIEW)
        self.assertIn("review", result.decisions[0].reason)

    def test_missing_license_denied_others_still_judged(self):
        result = evaluate_inventory(
            [{"name": "nolic", "version": "1"}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertEqual(result.decisions[0].reason, "license missing")
        self.assertEqual(result.decisions[1].decision, ALLOW)

    def test_blank_license_is_missing(self):
        result = evaluate_inventory([{"name": "blank", "license": "   "}], POLICY)
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertEqual(result.decisions[0].reason, "license missing")

    def test_malformed_license_denied_others_still_judged(self):
        result = evaluate_inventory(
            [
                {"name": "bad", "license": "MIT AND"},
                {"name": "unknownop", "license": "MIT XOR ISC"},
                {"name": "nonstr", "license": 42},
                {"name": "good", "license": "MIT"},
            ],
            POLICY,
        )
        decisions = [d.decision for d in result.decisions]
        self.assertEqual(decisions, [DENY, DENY, DENY, ALLOW])
        self.assertIn("malformed", result.decisions[0].reason)
        self.assertIn("malformed", result.decisions[1].reason)
        self.assertFalse(result.passed)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_unsupported_component_type_raises(self):
        with self.assertRaises(TypeError):
            evaluate_inventory(["MIT"], POLICY)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
