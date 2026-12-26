import unittest

from repo_ready.license_gate_d26o7a_122 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicensePolicy,
    LicenseTerm,
    OrNode,
    SPDXExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only", "Proprietary"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    # C1: recursive-descent parsing of AND, OR, WITH and nested parentheses.
    def test_and_binds_tighter_than_or(self):
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, OrNode)
        self.assertEqual(tree.children[0], LicenseTerm("MIT"))
        self.assertIsInstance(tree.children[1], AndNode)

    def test_nested_parentheses_group_or_under_and(self):
        tree = parse_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertIsInstance(tree, AndNode)
        self.assertEqual(len(tree.children), 2)
        self.assertIsInstance(tree.children[0], OrNode)
        self.assertIsInstance(tree.children[1], OrNode)

    def test_with_binds_to_its_simple_license(self):
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertIsInstance(tree, OrNode)
        self.assertEqual(
            tree.children[0],
            LicenseTerm("GPL-2.0-only", False, "Classpath-exception-2.0"),
        )

    def test_or_later_plus_suffix(self):
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0", True))

    # C1/C4: WITH exception handling.
    def test_with_exception_is_parsed(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            LicenseTerm("GPL-2.0-only", False, "Classpath-exception-2.0"),
        )

    def test_with_exception_whole_entry_allows_when_license_denied(self):
        # GPL-2.0-only is denied, but the exact combination is allowed.
        result = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", POLICY
        )
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(result.terms[0].matched, "GPL-2.0-ONLY WITH CLASSPATH-EXCEPTION-2.0")

    def test_with_exception_falls_back_to_license_alone(self):
        # No list names this exception, so the license alone decides.
        result = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertEqual(result.terms[0].matched, "GPL-2.0-ONLY")

    # C4: nested AND/OR precedence in evaluation.
    def test_or_takes_best_and_takes_worst(self):
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY).decision, REVIEW)

    def test_nested_and_or_precedence_in_evaluation(self):
        # MIT OR (AGPL AND MIT): OR of allow and deny -> allow.
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY).decision, ALLOW
        )
        # (MIT AND AGPL) OR LGPL: deny OR review -> review (best of parts).
        self.assertEqual(
            evaluate_expression("(MIT AND AGPL-3.0-only) OR LGPL-2.1-only", POLICY).decision,
            REVIEW,
        )
        # (MIT OR AGPL) AND LGPL: allow AND review -> review.
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only", POLICY).decision,
            REVIEW,
        )

    # C1/C4: syntax errors.
    def test_syntax_errors_raise(self):
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH Classpath-exception-2.0 WITH GCC-exception-3.1",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT Apache-2.0",
            "MIT++",
        ]
        for expr in bad:
            with self.subTest(expr=expr), self.assertRaises(SPDXExpressionError):
                parse_expression(expr)

    # C3: unknown operators fail closed with the dedicated error.
    def test_unknown_operator_raises_dedicated_error(self):
        for expr in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT NOT GPL-2.0-only"]:
            with self.subTest(expr=expr), self.assertRaisesRegex(SPDXExpressionError, "unknown operator"):
                parse_expression(expr)

    def test_lowercase_operator_is_unknown_operator(self):
        with self.assertRaisesRegex(SPDXExpressionError, "unknown operator"):
            parse_expression("GPL-2.0-only with Classpath-exception-2.0")

    def test_non_string_expression_raises(self):
        with self.assertRaises(SPDXExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self):
        self.assertTrue(issubclass(SPDXExpressionError, ValueError))


class TestPolicy(unittest.TestCase):
    # C2: each license decided on its own; denylist wins; unknown is denied.
    def test_single_license_decisions(self):
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("Proprietary", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("WTFPL", POLICY).decision, DENY)

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_denylist_wins_over_review(self):
        policy = LicensePolicy(review={"MPL-2.0"}, denied={"MPL-2.0"})
        self.assertEqual(evaluate_expression("MPL-2.0", policy).decision, DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).decision, DENY)
        self.assertEqual(
            evaluate_expression("gpl-2.0-only WITH classpath-exception-2.0", POLICY).decision,
            ALLOW,
        )

    def test_or_later_falls_back_to_base_id(self):
        self.assertEqual(evaluate_expression("LGPL-2.1-only+", POLICY).decision, REVIEW)

    def test_inventory_pass_and_fail(self):
        ok = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT OR Apache-2.0"}], POLICY
        )
        self.assertTrue(ok.passed)
        self.assertEqual(ok.decisions[0].decision, ALLOW)

        fail = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0-only OR WTFPL"},
            ],
            POLICY,
        )
        self.assertFalse(fail.passed)
        self.assertEqual([d.name for d in fail.denied], ["b"])
        self.assertEqual(fail.review, ())

    def test_review_component_fails_gate_but_is_reported(self):
        report = evaluate_inventory([{"name": "x", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)
        self.assertEqual([d.name for d in report.review], ["x"])

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    # C3: a malformed or missing license on one component is denied with a
    # reason, while the others are still judged.
    def test_bad_components_denied_others_judged(self):
        report = evaluate_inventory(
            [
                {"name": "bad", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
                {"name": "blank", "license": "   "},
                {"name": "good", "license": "MIT"},
                {"name": "review", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["bad"].decision, DENY)
        self.assertIn("unknown operator", by_name["bad"].reasons[0])
        self.assertEqual(by_name["missing"].decision, DENY)
        self.assertIn("missing license", by_name["missing"].reasons[0])
        self.assertEqual(by_name["blank"].decision, DENY)
        self.assertEqual(by_name["good"].decision, ALLOW)
        self.assertEqual(by_name["review"].decision, REVIEW)
        self.assertFalse(report.passed)

    def test_parser_still_raises_directly(self):
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("MIT XOR Apache-2.0", POLICY)

    def test_component_reasons_and_version_recorded(self):
        report = evaluate_inventory(
            [{"name": "pkg", "version": 2, "license": "MIT"}], POLICY
        )
        decision = report.decisions[0]
        self.assertEqual(decision.version, "2")
        self.assertEqual(decision.license, "MIT")
        self.assertTrue(decision.reasons)
        self.assertIn("allowed", decision.reasons[0])


if __name__ == "__main__":
    unittest.main()
