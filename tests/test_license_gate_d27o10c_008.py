import unittest

from repo_ready.license_gate_d27o10c_008 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    gate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "WTFPL", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("A OR B AND C")
        self.assertEqual(node, Or(License("A"), And(License("B"), License("C"))))

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("(A OR B) AND (C OR (D AND E))")
        self.assertEqual(
            node,
            And(
                Or(License("A"), License("B")),
                Or(License("C"), And(License("D"), License("E"))),
            ),
        )

    def test_with_exception_attaches_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_plus_suffix_and_license_ref_are_ids(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(parse_expression("LicenseRef-acme-1"), License("LicenseRef-acme-1"))

    def test_syntax_error_unbalanced_open_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0")

    def test_syntax_error_unbalanced_close_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT)")

    def test_syntax_error_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND )"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_syntax_error_empty_and_blank(self) -> None:
        for text in ("", "   ", "()"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_syntax_error_with_without_exception(self) -> None:
        for text in ("MIT WITH", "MIT WITH AND X", "MIT WITH WITH X", "MIT WITH (X)"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_syntax_error_with_applied_to_group(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT || X"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unknown_operator_message_names_operator(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestExpressionEvaluation(unittest.TestCase):
    def test_or_takes_best_part_when_one_half_forbidden(self) -> None:
        # Regression: must not fail just because one half is denied.
        result = evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY)
        self.assertEqual(result.verdict, ALLOW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).verdict, DENY)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY).verdict, REVIEW)

    def test_unknown_license_denied_inside_or_still_allowed_by_other_part(self) -> None:
        self.assertEqual(evaluate_expression("Mystery-1.0 OR MIT", POLICY).verdict, ALLOW)
        self.assertEqual(evaluate_expression("Mystery-1.0 AND MIT", POLICY).verdict, DENY)

    def test_nested_precedence_evaluation(self) -> None:
        # MIT AND (AGPL OR LGPL): OR of deny and review is review; AND with allow is review.
        self.assertEqual(
            evaluate_expression("MIT AND (AGPL-3.0-only OR LGPL-2.1-only)", POLICY).verdict,
            REVIEW,
        )
        # Without parentheses AND binds tighter: (MIT AND AGPL) OR LGPL -> review.
        self.assertEqual(
            evaluate_expression("MIT AND AGPL-3.0-only OR LGPL-2.1-only", POLICY).verdict,
            REVIEW,
        )
        # (MIT OR AGPL) AND AGPL -> deny.
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only", POLICY).verdict,
            DENY,
        )

    def test_with_exception_whole_allowed_although_base_denied(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.verdict, ALLOW)
        self.assertIn("whole expression", result.terms[0].reason)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        # Whole not listed: base GPL-2.0-only is denied.
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY).verdict, DENY
        )
        # Whole not listed: base MIT is allowed.
        self.assertEqual(
            evaluate_expression("MIT WITH GCC-exception-3.1", POLICY).verdict, ALLOW
        )

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).verdict, DENY)

    def test_case_insensitive_ids(self) -> None:
        self.assertEqual(evaluate_expression("mit OR agpl-3.0-ONLY", POLICY).verdict, ALLOW)
        self.assertEqual(
            evaluate_expression("gpl-2.0-only WITH classpath-exception-2.0", POLICY).verdict, ALLOW
        )

    def test_lowercase_operator_is_unknown(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'or'"):
            parse_expression("mit or agpl-3.0-only")

    def test_policy_is_case_insensitive(self) -> None:
        policy = LicensePolicy(allowed={"mit"})
        self.assertEqual(evaluate_expression("MIT", policy).verdict, ALLOW)

    def test_policy_entry_rejects_blank(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowed={" "})


class TestInventoryPolicy(unittest.TestCase):
    def test_per_component_decisions(self) -> None:
        decisions = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0-only"},
                {"name": "c", "license": "LGPL-2.1-only"},
                {"name": "d", "license": "Unlisted-1.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.verdict for d in decisions], [ALLOW, DENY, REVIEW, DENY])
        self.assertEqual(decisions[0].version, "1")
        self.assertIsNone(decisions[1].version)
        self.assertTrue(all(d.reason for d in decisions))

    def test_gate_passes_when_all_allowed(self) -> None:
        result = gate_inventory([{"name": "a", "license": "MIT OR AGPL-3.0-only"}], POLICY)
        self.assertTrue(result.passed)

    def test_gate_fails_on_denied_component(self) -> None:
        result = gate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}], POLICY
        )
        self.assertFalse(result.passed)
        self.assertEqual([d.name for d in result.by_verdict(DENY)], ["b"])

    def test_gate_fails_on_review_component(self) -> None:
        result = gate_inventory([{"name": "a", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(len(result.by_verdict(REVIEW)), 1)

    def test_gate_empty_inventory_passes(self) -> None:
        self.assertTrue(gate_inventory([], POLICY).passed)

    def test_missing_license_denied_others_still_judged(self) -> None:
        decisions = evaluate_inventory(
            [
                {"name": "no-license"},
                {"name": "blank", "license": "   "},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual([d.verdict for d in decisions], [DENY, DENY, ALLOW])
        self.assertIn("missing license", decisions[0].reason)

    def test_malformed_license_denied_with_reason_others_still_judged(self) -> None:
        decisions = evaluate_inventory(
            [
                {"name": "bad", "license": "MIT XOR Apache-2.0"},
                {"name": "unbalanced", "license": "(MIT"},
                {"name": "ok", "license": "Apache-2.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.verdict for d in decisions], [DENY, DENY, ALLOW])
        self.assertIn("malformed license", decisions[0].reason)
        self.assertIn("unknown operator", decisions[0].reason)

    def test_non_string_license_denied(self) -> None:
        decisions = evaluate_inventory([{"name": "x", "license": 42}], POLICY)
        self.assertEqual(decisions[0].verdict, DENY)
        self.assertIn("not a string", decisions[0].reason)

    def test_parser_itself_still_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT AND", POLICY)


if __name__ == "__main__":
    unittest.main()
