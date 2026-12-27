import unittest

from repo_ready.license_gate_d27o9b_046 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicensePolicy,
    Or,
    SPDXExpressionError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"],
    denied=["GPL-2.0-only", "AGPL-3.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertEqual(
            node,
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_deeply_nested_groups(self):
        node = parse_expression("((MIT))")
        self.assertEqual(node, License("MIT"))

    def test_with_attaches_exception_to_license(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            And(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_operators_are_case_insensitive(self):
        self.assertEqual(
            parse_expression("mit or apache-2.0"),
            Or(License("mit"), License("apache-2.0")),
        )

    def test_empty_expression_is_syntax_error(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("   ")

    def test_non_string_is_syntax_error(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestSyntaxErrors(unittest.TestCase):
    def test_unbalanced_open_parenthesis(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("(MIT OR Apache-2.0")

    def test_unbalanced_close_parenthesis(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("MIT OR Apache-2.0)")

    def test_dangling_or(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("MIT OR")

    def test_dangling_and_at_start(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("AND MIT")

    def test_unknown_operator_is_rejected(self):
        # XOR is not an SPDX operator: two adjacent ids are a syntax error.
        with self.assertRaises(SPDXExpressionError):
            parse_expression("MIT XOR Apache-2.0")

    def test_unknown_symbol_operator_is_rejected(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("MIT & Apache-2.0")

    def test_with_without_exception_is_rejected(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("GPL-2.0-only WITH")

    def test_with_with_operator_as_exception_is_rejected(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("GPL-2.0-only WITH AND")

    def test_chained_with_is_rejected(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("GPL-2.0-only WITH A-exc WITH B-exc")

    def test_with_on_parenthesised_group_is_rejected(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_empty_parentheses_are_rejected(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("()")

    def test_evaluate_propagates_syntax_error(self):
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluation(unittest.TestCase):
    def test_allowed_license_passes(self):
        self.assertEqual(evaluate_expression("MIT", POLICY), ALLOW)

    def test_denied_license_fails(self):
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY), DENY)

    def test_review_license_needs_review(self):
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY), REVIEW)

    def test_unlisted_license_is_denied(self):
        self.assertEqual(evaluate_expression("Unknown-1.0", POLICY), DENY)

    def test_or_with_denied_and_unknown_takes_best_part(self):
        # Before the fix, checking the whole expression against one list at a
        # time would deny this; the best part (WTFPL) must decide the OR.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY), ALLOW)

    def test_and_with_allowed_and_denied_takes_worst_part(self):
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY), DENY)

    def test_and_with_allowed_and_review_needs_review(self):
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY), REVIEW)

    def test_or_of_review_and_allow_is_allow(self):
        self.assertEqual(evaluate_expression("MPL-2.0 OR MIT", POLICY), ALLOW)

    def test_nested_precedence_evaluates_correctly(self):
        # MIT OR (GPL AND MIT) -> allow; (MIT OR GPL) AND GPL -> deny.
        self.assertEqual(evaluate_expression("MIT OR GPL-2.0-only AND MIT", POLICY), ALLOW)
        self.assertEqual(
            evaluate_expression("(MIT OR Apache-2.0) AND GPL-2.0-only", POLICY), DENY
        )

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy.from_lists(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy), DENY)

    def test_denylist_wins_over_review(self):
        policy = LicensePolicy.from_lists(review=["MPL-2.0"], denied=["MPL-2.0"])
        self.assertEqual(evaluate_expression("MPL-2.0", policy), DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("gpl-2.0-ONLY", POLICY), DENY)

    def test_with_exception_allowed_as_whole_despite_denied_base(self):
        policy = LicensePolicy.from_lists(
            allowed=["GPL-2.0-only WITH Classpath-exception-2.0"],
            denied=["GPL-2.0-only"],
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy),
            ALLOW,
        )

    def test_with_exception_whole_match_is_case_insensitive(self):
        policy = LicensePolicy.from_lists(
            allowed=["gpl-2.0-only with classpath-exception-2.0"],
            denied=["GPL-2.0-only"],
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy),
            ALLOW,
        )

    def test_with_exception_falls_back_to_base_license(self):
        # Whole term not named anywhere -> the bare license alone decides.
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY),
            DENY,
        )
        self.assertEqual(
            evaluate_expression("MIT WITH Some-exception", POLICY), ALLOW
        )

    def test_with_exception_on_unlisted_base_is_denied(self):
        self.assertEqual(
            evaluate_expression("Unknown-1.0 WITH Classpath-exception-2.0", POLICY),
            DENY,
        )


class TestComponentGate(unittest.TestCase):
    def test_passing_inventory(self):
        report = evaluate_inventory(
            [Component("a", "MIT"), {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_failing_inventory_reports_each_component(self):
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "MPL-2.0"),
                Component("bad", "GPL-2.0-only"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("ok", ALLOW), ("copyleft", REVIEW), ("bad", DENY)],
        )
        self.assertEqual([d.name for d in report.failing()], ["copyleft", "bad"])
        self.assertEqual(report.decisions[2].license, "GPL-2.0-only")
        self.assertTrue(report.decisions[2].reason)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_missing_license_is_denied_with_reason(self):
        decision = evaluate_component({"name": "x"}, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("missing", decision.reason)

    def test_blank_license_is_denied(self):
        self.assertEqual(evaluate_component(Component("x", "   "), POLICY).decision, DENY)

    def test_non_string_license_is_denied(self):
        decision = evaluate_component(Component("x", ["MIT"]), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("not a string", decision.reason)

    def test_malformed_license_is_denied_with_reason(self):
        decision = evaluate_component(Component("x", "MIT OR"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed", decision.reason)

    def test_malformed_component_does_not_stop_other_components(self):
        report = evaluate_inventory(
            [Component("broken", "MIT XOR ISC"), Component("fine", "MIT")],
            POLICY,
        )
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("broken", DENY), ("fine", ALLOW)],
        )
        self.assertFalse(report.passed)

    def test_parser_itself_still_raises(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression("MIT XOR ISC")

    def test_unsupported_record_type_raises(self):
        with self.assertRaises(TypeError):
            evaluate_inventory([42], POLICY)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
