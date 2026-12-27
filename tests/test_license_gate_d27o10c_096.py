import unittest

from repo_ready.license_gate_d27o10c_096 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    With,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "SSPL-1.0", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)

WITH_POLICY = LicensePolicy(
    allowed={"MIT", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"GPL-2.0-only"},
    review=set(),
)


def dec(expr, policy=POLICY):
    return evaluate_expression(expr, policy).decision


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.left, License("MIT"))
        self.assertIsInstance(node.right, And)

    def test_nested_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, And)
        self.assertIsInstance(node.left, Or)
        self.assertEqual(node.right, License("BSD-3-Clause"))

    def test_with_binds_tightest(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertIsInstance(node, Or)
        self.assertEqual(
            node.left, With(License("GPL-2.0-only"), "Classpath-exception-2.0")
        )

    def test_or_later_suffix(self):
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0", plus=True))

    def test_syntax_error_unbalanced_open(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0")

    def test_syntax_error_unbalanced_close(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT OR Apache-2.0)")

    def test_syntax_error_dangling_operator(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT AND")

    def test_syntax_error_empty_and_blank(self):
        for text in ("", "   ", "()"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_syntax_error_with_without_exception(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT WITH")

    def test_syntax_error_with_on_group(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_unknown_operator_is_dedicated_error(self):
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression("MIT XOR Apache-2.0")
        self.assertIn("unknown operator", str(ctx.exception))

    def test_lowercase_operator_is_unknown_operator(self):
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression("MIT and Apache-2.0")
        self.assertIn("unknown operator", str(ctx.exception))

    def test_unexpected_character_is_error(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT & Apache-2.0")

    def test_non_string_is_error(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestExpressionEvaluation(unittest.TestCase):
    def test_single_license_decisions(self):
        self.assertEqual(dec("MIT"), ALLOW)
        self.assertEqual(dec("LGPL-2.1-only"), REVIEW)
        self.assertEqual(dec("AGPL-3.0-only"), DENY)
        self.assertEqual(dec("Unlisted-1.0"), DENY)

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy(allowed={"X-1.0"}, denied={"X-1.0"})
        self.assertEqual(dec("X-1.0", policy), DENY)

    def test_review_beats_allow(self):
        policy = LicensePolicy(allowed={"X-1.0"}, review={"X-1.0"})
        self.assertEqual(dec("X-1.0", policy), REVIEW)

    def test_case_insensitive_ids(self):
        self.assertEqual(dec("mit"), ALLOW)
        self.assertEqual(dec("apache-2.0 OR agpl-3.0-only"), ALLOW)
        self.assertEqual(dec("agpl-3.0-only"), DENY)

    def test_or_with_denied_and_unknown_is_denied(self):
        # Regression: checking the whole expression against one list at a time
        # would let a denied half and an unknown half slip through.
        self.assertEqual(dec("AGPL-3.0-only OR WTFPL"), DENY)
        self.assertEqual(dec("AGPL-3.0-only OR MIT"), ALLOW)

    def test_and_takes_worst(self):
        self.assertEqual(dec("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(dec("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(dec("MIT AND Apache-2.0"), ALLOW)

    def test_nested_and_or_precedence(self):
        # AND binds tighter: MIT OR (AGPL AND MIT) -> MIT OR DENY -> ALLOW
        self.assertEqual(dec("MIT OR AGPL-3.0-only AND MIT"), ALLOW)
        # (MIT OR AGPL) AND LGPL -> ALLOW AND REVIEW -> REVIEW
        self.assertEqual(dec("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only"), REVIEW)
        # (AGPL OR WTFPL) AND MIT -> DENY AND ALLOW -> DENY
        self.assertEqual(dec("(AGPL-3.0-only OR WTFPL) AND MIT"), DENY)

    def test_with_exception_whole_term_allowed(self):
        self.assertEqual(
            dec("GPL-2.0-only WITH Classpath-exception-2.0", WITH_POLICY), ALLOW
        )

    def test_with_exception_falls_back_to_license_alone(self):
        # Whole term not listed -> GPL-2.0-only alone is denied.
        self.assertEqual(
            dec("GPL-2.0-only WITH GCC-exception-3.1", WITH_POLICY), DENY
        )
        self.assertEqual(dec("GPL-2.0-only", WITH_POLICY), DENY)

    def test_with_exception_whole_term_case_insensitive(self):
        self.assertEqual(
            dec("gpl-2.0-only WITH classpath-EXCEPTION-2.0", WITH_POLICY), ALLOW
        )

    def test_with_license_alone_decides_when_unlisted_whole(self):
        policy = LicensePolicy(allowed={"MIT"})
        self.assertEqual(dec("MIT WITH Some-exception", policy), ALLOW)

    def test_evaluation_reasons_present(self):
        ev = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(ev.decision, DENY)
        self.assertTrue(any("denylist" in r for r in ev.reasons))


class TestComponentGate(unittest.TestCase):
    def test_all_allowed_passes(self):
        result = evaluate_components(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR MIT")], POLICY
        )
        self.assertTrue(result.passed)
        self.assertEqual([d.decision for d in result.decisions], [ALLOW, ALLOW])

    def test_denied_component_fails_gate_with_per_component_decision(self):
        result = evaluate_components(
            [Component("a", "MIT"), Component("b", "AGPL-3.0-only")], POLICY
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[1].decision, DENY)
        self.assertEqual(result.decisions[1].name, "b")
        self.assertEqual(len(result.denied), 1)

    def test_review_component_fails_gate(self):
        result = evaluate_components([Component("a", "MPL-2.0")], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, REVIEW)
        self.assertEqual(len(result.review), 1)

    def test_missing_license_denied_others_still_judged(self):
        result = evaluate_components(
            [Component("nolic", None), Component("ok", "MIT")], POLICY
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertIn("missing", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].decision, ALLOW)

    def test_blank_license_denied(self):
        result = evaluate_components([Component("blank", "   ")], POLICY)
        self.assertEqual(result.decisions[0].decision, DENY)

    def test_malformed_license_denied_with_reason_parser_still_raises(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT AND (")
        result = evaluate_components(
            [Component("bad", "MIT AND ("), Component("ok", "MIT")], POLICY
        )
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertIn("malformed", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].decision, ALLOW)
        self.assertFalse(result.passed)

    def test_mapping_inventory_accepted(self):
        result = evaluate_components(
            [{"name": "x", "version": "1.0", "license": "MIT"}], POLICY
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.decisions[0].version, "1.0")

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_components([], POLICY).passed)

    def test_policy_ids_case_insensitive(self):
        policy = LicensePolicy(allowed={"mit"})
        self.assertEqual(dec("MIT", policy), ALLOW)


if __name__ == "__main__":
    unittest.main()
