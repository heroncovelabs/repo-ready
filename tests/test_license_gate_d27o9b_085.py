import unittest

from repo_ready.license_gate_d27o9b_085 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicensePolicy,
    LicenseRef,
    OrNode,
    SPDXSyntaxError,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParsing(unittest.TestCase):
    def test_nested_and_or_precedence(self):
        # AND binds tighter than OR: "A OR B AND C" == "A OR (B AND C)"
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode((
                LicenseRef("MIT"),
                AndNode((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
            )),
        )

    def test_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndNode((
                OrNode((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                LicenseRef("BSD-3-Clause"),
            )),
        )

    def test_deeply_nested_parentheses(self):
        node = parse_expression("((MIT))")
        self.assertEqual(node, LicenseRef("MIT"))

    def test_with_exception_binds_to_license(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrNode((
                LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"),
                LicenseRef("MIT"),
            )),
        )

    def test_operators_case_insensitive(self):
        node = parse_expression("mit or apache-2.0")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(
            evaluate_expression("mit or apache-2.0", POLICY).decision, ALLOW
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("   ")

    def test_missing_operand_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT AND")

    def test_unbalanced_open_paren_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT OR Apache-2.0)")

    def test_with_without_exception_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT WITH")

    def test_invalid_character_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT & Apache-2.0")

    def test_unknown_operator_raises_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError) as ctx:
            parse_expression("MIT XOR Apache-2.0")
        self.assertIn("XOR", str(ctx.exception))

    def test_unknown_operator_is_a_syntax_error(self):
        self.assertTrue(issubclass(UnknownOperatorError, SPDXSyntaxError))

    def test_non_string_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_takes_best_of_parts(self):
        # AGPL is denied, MIT is allowed: OR picks the allowed side.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)

    def test_or_with_denied_and_unknown_is_denied_not_passed(self):
        # Regression: "AGPL-3.0-only OR WTFPL" must not pass.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, DENY)

    def test_and_takes_worst_of_parts(self):
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)

    def test_nested_expression_decision(self):
        # (MIT OR AGPL) AND MPL -> (allow) AND (review) -> review
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY).decision,
            REVIEW,
        )

    def test_with_exception_whole_expression_allowed(self):
        # GPL-2.0-only is denied, but the whole WITH expression is allowed.
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision,
            ALLOW,
        )

    def test_with_exception_falls_back_to_license_alone(self):
        # No list names "GPL-2.0-only WITH GCC-exception-3.1": the license alone decides.
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY).decision,
            DENY,
        )

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy(allow=["X-1"], deny=["X-1"])
        self.assertEqual(evaluate_expression("X-1", policy).decision, DENY)

    def test_denylist_wins_over_review(self):
        policy = LicensePolicy(review=["X-1"], deny=["X-1"])
        self.assertEqual(evaluate_expression("X-1", policy).decision, DENY)

    def test_unlisted_license_denied(self):
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertTrue(result.reasons)

    def test_case_insensitive_ids(self):
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(
            evaluate_expression("gpl-2.0-only with CLASSPATH-EXCEPTION-2.0", POLICY).decision,
            ALLOW,
        )

    def test_evaluate_expression_raises_on_syntax_error(self):
        with self.assertRaises(SPDXSyntaxError):
            evaluate_expression("MIT OR", POLICY)


class TestInventoryPolicy(unittest.TestCase):
    def test_all_allowed_passes(self):
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"},
             {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_denied_component_fails_gate_with_per_component_decision(self):
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"},
             {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, ALLOW)
        self.assertEqual(report.decisions[1].decision, DENY)
        self.assertEqual([d.name for d in report.denied], ["b"])

    def test_review_component_fails_gate(self):
        report = evaluate_inventory([{"name": "a", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)
        self.assertEqual(len(report.review), 1)

    def test_missing_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "ok", "license": "MIT"}], POLICY
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("missing", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_malformed_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT XOR Apache-2.0"},
             {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("malformed", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
