import unittest

from repo_ready.license_gate_d26o7b_098 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    WithException,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class ParserTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.left, License("MIT"))
        self.assertIsInstance(node.right, And)

    def test_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, And)
        self.assertIsInstance(node.left, Or)
        self.assertEqual(node.right, License("BSD-3-Clause"))

    def test_nested_groups(self):
        node = parse_expression("((MIT AND (ISC OR 0BSD)) OR MPL-2.0)")
        self.assertIsInstance(node, Or)
        self.assertIsInstance(node.left, And)
        self.assertEqual(node.right, License("MPL-2.0"))

    def test_with_exception_parsed_as_leaf(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node, WithException(License("GPL-2.0-only"), "Classpath-exception-2.0")
        )

    def test_with_binds_tighter_than_and(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertIsInstance(node, And)
        self.assertIsInstance(node.left, WithException)

    def test_plus_suffix_is_part_of_id(self):
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_syntax_error_empty(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("   ")

    def test_syntax_error_unbalanced_open(self):
        with self.assertRaisesRegex(LicenseExpressionError, "missing '\\)'"):
            parse_expression("(MIT OR ISC")

    def test_syntax_error_unbalanced_close(self):
        with self.assertRaisesRegex(LicenseExpressionError, "unbalanced"):
            parse_expression("MIT)")

    def test_syntax_error_dangling_operator(self):
        for text in ("MIT AND", "OR MIT", "MIT OR )", "MIT AND AND ISC"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_syntax_error_with_without_exception(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH")

    def test_syntax_error_with_after_group(self):
        with self.assertRaisesRegex(LicenseExpressionError, "group"):
            parse_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_unknown_operator_fails_closed(self):
        with self.assertRaisesRegex(LicenseExpressionError, "unknown or missing operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_invalid_characters_rejected(self):
        for text in ("MIT && ISC", "MIT | ISC", "MIT,ISC", "!MIT"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_non_string_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_fails_closed(self):
        text = "(" * 200 + "MIT" + ")" * 200
        with self.assertRaisesRegex(LicenseExpressionError, "nesting"):
            parse_expression(text)

    def test_operators_are_case_insensitive(self):
        self.assertEqual(parse_expression("MIT or ISC"), parse_expression("MIT OR ISC"))


class EvaluationTests(unittest.TestCase):
    def test_single_license_classification(self):
        self.assertEqual(evaluate_expression("MIT", POLICY).status, ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).status, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).status, DENY)
        self.assertEqual(evaluate_expression("WTFPL", POLICY).status, DENY)

    def test_denylist_wins_over_other_lists(self):
        policy = LicensePolicy(
            allowed={"GPL-3.0-only"},
            denied={"GPL-3.0-only"},
            copyleft_review={"GPL-3.0-only"},
        )
        self.assertEqual(evaluate_expression("GPL-3.0-only", policy).status, DENY)

    def test_review_wins_over_allow(self):
        policy = LicensePolicy(allowed={"MPL-2.0"}, copyleft_review={"MPL-2.0"})
        self.assertEqual(evaluate_expression("MPL-2.0", policy).status, REVIEW)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit", POLICY).status, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).status, DENY)

    def test_or_takes_best_part(self):
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).status, ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY).status, REVIEW)

    def test_and_takes_worst_part(self):
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).status, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).status, DENY)

    def test_or_of_denied_and_unknown_is_denied(self):
        # Regression: must not pass just because each half is "not allowed" in
        # a different way; both halves are decided on their own.
        decision = evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY)
        self.assertEqual(decision.status, DENY)

    def test_nested_and_or_precedence_evaluation(self):
        # MIT OR (AGPL AND MPL): OR takes MIT's allow.
        self.assertEqual(
            evaluate_expression("MIT OR (AGPL-3.0-only AND MPL-2.0)", POLICY).status, ALLOW
        )
        # (MIT AND AGPL) OR MPL: best of deny and review is review.
        self.assertEqual(
            evaluate_expression("(MIT AND AGPL-3.0-only) OR MPL-2.0", POLICY).status, REVIEW
        )
        # Without precedence this would be (MIT OR AGPL) AND MPL -> review.
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only AND MPL-2.0", POLICY).status, ALLOW
        )

    def test_with_whole_expression_allowed_despite_denied_base(self):
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        decision = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", policy
        )
        self.assertEqual(decision.status, ALLOW)
        self.assertIn("whole expression", decision.leaves[0].source)

    def test_with_falls_back_to_base_license(self):
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        decision = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy)
        self.assertEqual(decision.status, DENY)
        self.assertIn("base license", decision.leaves[0].source)

    def test_with_whole_match_is_case_and_space_insensitive(self):
        policy = LicensePolicy(
            allowed={"gpl-2.0-only  with classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy).status,
            ALLOW,
        )

    def test_with_whole_entry_on_denylist_denies(self):
        policy = LicensePolicy(
            allowed={"MIT"},
            denied={"MIT WITH Foo-exception"},
        )
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", policy).status, DENY)

    def test_leaves_are_reported(self):
        decision = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual([leaf.status for leaf in decision.leaves], [ALLOW, REVIEW])

    def test_evaluate_accepts_parsed_ast(self):
        node = parse_expression("MIT OR ISC")
        self.assertEqual(evaluate_expression(node, POLICY).status, ALLOW)


class InventoryTests(unittest.TestCase):
    def test_inventory_pass_when_all_allowed(self):
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-2.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.counts(), {ALLOW: 2, REVIEW: 0, DENY: 0})

    def test_inventory_fail_on_denied_component(self):
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "AGPL-3.0-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.status for d in report.decisions], [ALLOW, DENY])
        self.assertIn("denylist", report.decisions[1].reason)

    def test_inventory_review_blocks_pass(self):
        report = evaluate_inventory([Component("a", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].status, REVIEW)

    def test_missing_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [Component("a", None), Component("b", "MIT"), Component("c", "  ")], POLICY
        )
        self.assertEqual([d.status for d in report.decisions], [DENY, ALLOW, DENY])
        self.assertIn("missing license", report.decisions[0].reason)
        self.assertIn("missing license", report.decisions[2].reason)

    def test_malformed_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [Component("a", "MIT AND"), Component("b", "MIT"), Component("c", "MIT XOR ISC")],
            POLICY,
        )
        self.assertEqual([d.status for d in report.decisions], [DENY, ALLOW, DENY])
        self.assertIn("malformed license expression", report.decisions[0].reason)
        self.assertIn("unknown or missing operator", report.decisions[2].reason)

    def test_mapping_components_accepted(self):
        report = evaluate_inventory(
            [{"name": "x", "license": "MIT"}, {"name": "y"}], POLICY
        )
        self.assertEqual([d.status for d in report.decisions], [ALLOW, DENY])

    def test_decisions_keep_input_order_and_names(self):
        report = evaluate_inventory(
            [Component("z", "MIT"), Component("a", "WTFPL")], POLICY
        )
        self.assertEqual([d.name for d in report.decisions], ["z", "a"])

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
