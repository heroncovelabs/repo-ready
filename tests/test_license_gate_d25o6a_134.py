import unittest

from repo_ready.license_gate_d25o6a_134 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicenseExpressionSyntaxError,
    LicensePolicy,
    Or,
    UnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause"],
    denied=["AGPL-3.0-only", "Proprietary"],
    review=["GPL-2.0-only", "LGPL-2.1-only"],
)


class ParserTests(unittest.TestCase):
    def test_single_license_is_leaf(self):
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self):
        # A OR B AND C  ==  A OR (B AND C)
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(
                (
                    License("MIT"),
                    And((License("Apache-2.0"), License("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    License("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_and_inside_or_inside_and(self):
        node = parse_expression("A OR (B AND (C OR D)) AND E")
        # A OR ((B AND (C OR D)) AND E)
        self.assertIsInstance(node, Or)
        self.assertIsInstance(node.operands[1], And)
        inner = node.operands[1].operands[0]
        self.assertIsInstance(inner, And)
        self.assertIsInstance(inner.operands[1], Or)

    def test_with_attaches_exception_to_license(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node, License("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_with_binds_tighter_than_and_and_or(self):
        node = parse_expression("MIT AND GPL-2.0-only WITH GCC-exception-3.1")
        self.assertEqual(
            node,
            And((License("MIT"), License("GPL-2.0-only", "GCC-exception-3.1"))),
        )

    def test_with_on_parenthesised_group_is_rejected(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_plus_suffix_is_part_of_id(self):
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))


class SyntaxErrorTests(unittest.TestCase):
    def assert_syntax_error(self, text):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_expression(text)

    def test_empty_expression(self):
        self.assert_syntax_error("")

    def test_whitespace_only(self):
        self.assert_syntax_error("   ")

    def test_dangling_and(self):
        self.assert_syntax_error("MIT AND")

    def test_dangling_or_at_start(self):
        self.assert_syntax_error("OR MIT")

    def test_unbalanced_open_paren(self):
        self.assert_syntax_error("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren(self):
        self.assert_syntax_error("MIT OR Apache-2.0)")

    def test_empty_parentheses(self):
        self.assert_syntax_error("()")

    def test_two_ids_without_operator(self):
        self.assert_syntax_error("MIT Apache-2.0")

    def test_with_without_exception(self):
        self.assert_syntax_error("GPL-2.0-only WITH")

    def test_with_followed_by_operator(self):
        self.assert_syntax_error("GPL-2.0-only WITH AND")

    def test_double_with(self):
        self.assert_syntax_error("GPL-2.0-only WITH A WITH B")

    def test_illegal_character(self):
        self.assert_syntax_error("MIT;Apache-2.0")

    def test_non_string_is_rejected(self):
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_is_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_unknown_operator(self):
        # Fail closed: "and" is not the SPDX operator AND.
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT and Apache-2.0")

    def test_unknown_operator_is_a_license_expression_error(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT NOR Apache-2.0")

    def test_unknown_word_in_license_position_is_unknown_operator(self):
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT AND NOT Apache-2.0")


class EvaluationTests(unittest.TestCase):
    def test_allowed_single_license(self):
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)

    def test_denied_single_license(self):
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_review_single_license(self):
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, REVIEW)

    def test_unlisted_license_is_denied(self):
        result = evaluate_expression("EUPL-1.2", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("no policy list", result.reason)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).decision, DENY)

    def test_or_takes_best_operand_even_with_denied_half(self):
        # Regression: a denied half must not sink an OR with an allowed half.
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW
        )

    def test_or_with_denied_and_unknown_is_denied(self):
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, DENY
        )

    def test_or_prefers_review_over_deny(self):
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR GPL-2.0-only", POLICY).decision,
            REVIEW,
        )

    def test_and_takes_worst_operand(self):
        self.assertEqual(
            evaluate_expression("MIT AND GPL-2.0-only", POLICY).decision, REVIEW
        )
        self.assertEqual(
            evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY
        )

    def test_nested_precedence_decides_correctly(self):
        # MIT OR (AGPL AND MIT) == MIT OR AGPL-part -> allow.
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY).decision,
            ALLOW,
        )
        # (MIT OR AGPL) AND GPL-2.0 -> worst of (allow, review) = review.
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND GPL-2.0-only", POLICY).decision,
            REVIEW,
        )
        # (AGPL OR AGPL) AND MIT -> deny.
        self.assertEqual(
            evaluate_expression("(AGPL-3.0-only OR AGPL-3.0-only) AND MIT", POLICY).decision,
            DENY,
        )

    def test_with_exception_whole_term_allows_although_base_denied(self):
        policy = LicensePolicy(
            allowed=["GPL-2.0-only WITH Classpath-exception-2.0"],
            denied=["GPL-2.0-only"],
        )
        result = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", policy
        )
        self.assertEqual(result.decision, ALLOW)
        # Without the whole-term entry the base id decides.
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy).decision, DENY)

    def test_with_exception_falls_back_to_base_license(self):
        policy = LicensePolicy(allowed=["GPL-2.0-only"])
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy).decision,
            ALLOW,
        )

    def test_with_exception_unlisted_base_is_denied(self):
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision,
            REVIEW,
        )
        self.assertEqual(
            evaluate_expression("WTFPL WITH Classpath-exception-2.0", POLICY).decision,
            DENY,
        )

    def test_whole_term_match_is_case_insensitive(self):
        policy = LicensePolicy(allowed=["gpl-2.0-only with classpath-exception-2.0"])
        self.assertEqual(
            evaluate_expression(
                "GPL-2.0-only WITH Classpath-exception-2.0", policy
            ).decision,
            ALLOW,
        )

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_review_wins_over_allowlist(self):
        policy = LicensePolicy(allowed=["MIT"], review=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, REVIEW)

    def test_malformed_expression_raises_from_evaluate(self):
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT AND", POLICY)


class PolicyGateTests(unittest.TestCase):
    def test_clean_inventory_passes(self):
        result = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.failures, ())

    def test_denied_component_fails_gate(self):
        result = evaluate_inventory(
            [{"name": "bad", "version": "1", "license": "AGPL-3.0-only"}], POLICY
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.failures[0].name, "bad")
        self.assertEqual(result.failures[0].decision, DENY)

    def test_review_component_fails_gate(self):
        result = evaluate_inventory(
            [{"name": "gpl", "version": "1", "license": "GPL-2.0-only"}], POLICY
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, REVIEW)

    def test_missing_license_denied_others_still_judged(self):
        result = evaluate_inventory(
            [
                {"name": "nolic", "version": "1"},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertIn("missing", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].decision, ALLOW)
        self.assertFalse(result.passed)

    def test_malformed_license_denied_with_reason_others_still_judged(self):
        result = evaluate_inventory(
            [
                {"name": "broken", "version": "1", "license": "MIT OR (Apache-2.0"},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        broken, ok = result.decisions
        self.assertEqual(broken.decision, DENY)
        self.assertIn("invalid license", broken.reason)
        self.assertEqual(ok.decision, ALLOW)

    def test_unknown_operator_denied_with_reason(self):
        decision = evaluate_component(
            {"name": "x", "license": "MIT XOR Apache-2.0"}, POLICY
        )
        self.assertEqual(decision.decision, DENY)
        self.assertIn("XOR", decision.reason)

    def test_non_string_license_is_denied_without_raising(self):
        decision = evaluate_component({"name": "x", "license": 42}, POLICY)
        self.assertEqual(decision.decision, DENY)

    def test_component_without_name_is_still_reported(self):
        decision = evaluate_component({"license": "AGPL-3.0-only"}, POLICY)
        self.assertEqual(decision.name, "<unnamed>")
        self.assertEqual(decision.decision, DENY)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
