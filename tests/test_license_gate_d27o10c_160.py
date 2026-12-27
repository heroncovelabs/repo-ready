import unittest

from repo_ready.license_gate_d27o10c_160 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    License,
    LicenseExpressionError,
    LicenseExpressionSyntaxError,
    LicensePolicy,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, Compound)
        self.assertEqual(tree.operator, "OR")
        self.assertEqual(tree.operands[0], License("MIT"))
        inner = tree.operands[1]
        self.assertIsInstance(inner, Compound)
        self.assertEqual(inner.operator, "AND")

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertEqual(tree.operator, "AND")
        self.assertEqual(tree.operands[0].operator, "OR")
        self.assertEqual(tree.operands[1].operator, "OR")

    def test_with_exception_attaches_to_single_license(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(tree.operator, "OR")
        self.assertEqual(
            tree.operands[0], License("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_with_on_parenthesised_group_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_unbalanced_parentheses_are_syntax_errors(self) -> None:
        for text in ("(MIT OR ISC", "MIT OR ISC)", "((MIT)"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionSyntaxError):
                parse_expression(text)

    def test_dangling_operator_is_syntax_error(self) -> None:
        for text in ("MIT OR", "AND MIT", "MIT AND", "MIT WITH", "MIT WITH OR ISC", "", "   "):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionSyntaxError):
                parse_expression(text)

    def test_lowercase_operator_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_expression("MIT or ISC")

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR ISC")
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT && ISC")
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT | ISC")

    def test_non_string_expression_is_syntax_error(self) -> None:
        with self.assertRaises(LicenseExpressionSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionSyntaxError, LicenseExpressionError))
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))


class TestEvaluation(unittest.TestCase):
    def test_nested_and_or_precedence_in_evaluation(self) -> None:
        # AND binds tighter: MIT OR (AGPL AND MIT) -> MIT wins -> allow.
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY).verdict, ALLOW)
        # (MIT OR AGPL) AND AGPL -> AGPL denied -> deny.
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only", POLICY).verdict, DENY
        )

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).verdict, DENY)
        self.assertEqual(evaluate_expression("MPL-2.0 OR MIT", POLICY).verdict, ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0 AND MIT", POLICY).verdict, REVIEW)
        self.assertEqual(evaluate_expression("MPL-2.0 AND AGPL-3.0-only", POLICY).verdict, DENY)

    def test_with_exception_whole_lookup_overrides_denied_base(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.verdict, ALLOW)

    def test_with_falls_back_to_license_alone_when_whole_unlisted(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(result.verdict, DENY)
        self.assertIn("GPL-2.0-ONLY is on the denylist", result.leaves[0].reason)

    def test_case_insensitive_ids(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).verdict, ALLOW)
        self.assertEqual(
            evaluate_expression("gpl-2.0-ONLY WITH classpath-EXCEPTION-2.0", POLICY).verdict,
            ALLOW,
        )

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL", POLICY).verdict, DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=["X-1.0"], denied=["X-1.0"])
        self.assertEqual(evaluate_expression("X-1.0", policy).verdict, DENY)

    def test_review_list_gives_review_verdict(self) -> None:
        self.assertEqual(evaluate_expression("LGPL-2.1-only", POLICY).verdict, REVIEW)


class TestInventoryPolicy(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"},
             {"name": "b", "version": "2", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.allowed_count, 2)

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.denied_count, 1)
        self.assertEqual(report.decisions[1].verdict, DENY)
        self.assertIn("denylist", report.decisions[1].reason)

    def test_review_component_does_not_pass_gate(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.review_count, 1)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "ok", "license": "MIT"}, {"name": "blank", "license": "  "}],
            POLICY,
        )
        self.assertEqual([d.verdict for d in report.decisions], [DENY, ALLOW, DENY])
        self.assertEqual(report.decisions[0].reason, "missing license")

    def test_malformed_license_denied_with_reason_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT OR"}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.decisions[0].verdict, DENY)
        self.assertIn("malformed license expression", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].verdict, ALLOW)
        self.assertFalse(report.passed)

    def test_unknown_operator_in_component_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": "MIT XOR ISC"}], POLICY)
        self.assertEqual(report.decisions[0].verdict, DENY)
        self.assertIn("malformed license expression", report.decisions[0].reason)

    def test_non_mapping_component_is_denied(self) -> None:
        report = evaluate_inventory(["not-a-mapping", {"name": "ok", "license": "MIT"}], POLICY)
        self.assertEqual([d.verdict for d in report.decisions], [DENY, ALLOW])

    def test_non_string_license_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": 42}], POLICY)
        self.assertEqual(report.decisions[0].verdict, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_policy_rejects_bare_string_list(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowed="MIT")


if __name__ == "__main__":
    unittest.main()
