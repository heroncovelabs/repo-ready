import unittest

from repo_ready.license_gate_d26o7a_198 import (
    ALLOW,
    DENY,
    REVIEW,
    BinaryExpr,
    LicensePolicy,
    LicenseTerm,
    SpdxError,
    SpdxSyntaxError,
    SpdxUnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"GPL-2.0-only", "AGPL-3.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_expression("MIT OR Apache-2.0 AND MPL-2.0")
        self.assertIsInstance(node, BinaryExpr)
        self.assertEqual(node.operator, "OR")
        self.assertEqual(node.operands[0], LicenseTerm("MIT"))
        self.assertEqual(node.operands[1].operator, "AND")

    def test_parentheses_override_precedence(self):
        node = parse_expression("(MIT OR Apache-2.0) AND MPL-2.0")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.operands[0].operator, "OR")

    def test_nested_parentheses(self):
        node = parse_expression("((MIT))")
        self.assertEqual(node, LicenseTerm("MIT"))

    def test_with_attaches_exception_to_license(self):
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node.operator, "OR")
        self.assertEqual(
            node.operands[0], LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_with_on_group_is_syntax_error(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")


class TestEvaluationPrecedence(unittest.TestCase):
    def test_nested_and_or_precedence_or_takes_best(self):
        # MIT AND (MPL-2.0 OR GPL-2.0-only): AND -> worst of MIT(allow) and
        # OR(best of review, deny) = review.
        decision, _ = evaluate_expression("MIT AND (MPL-2.0 OR GPL-2.0-only)", POLICY)
        self.assertIs(decision, REVIEW)

    def test_and_precedence_without_parentheses(self):
        # MIT OR (GPL-2.0-only AND MIT): OR takes best -> allow.
        decision, _ = evaluate_expression("MIT OR GPL-2.0-only AND MIT", POLICY)
        self.assertIs(decision, ALLOW)

    def test_or_with_denied_and_unknown_is_not_denied_if_one_side_ok(self):
        decision, _ = evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY)
        self.assertIs(decision, DENY)  # both halves fail: no list / denied

    def test_or_picks_best_available_option(self):
        decision, _ = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertIs(decision, ALLOW)

    def test_and_takes_worst(self):
        decision, _ = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertIs(decision, REVIEW)
        decision, _ = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertIs(decision, DENY)

    def test_denylist_wins_over_other_lists(self):
        policy = LicensePolicy(allowed={"X-1.0"}, denied={"X-1.0"}, review={"X-1.0"})
        decision, _ = evaluate_expression("X-1.0", policy)
        self.assertIs(decision, DENY)

    def test_unlisted_license_is_denied(self):
        decision, reason = evaluate_expression("WTFPL", POLICY)
        self.assertIs(decision, DENY)
        self.assertIn("not on any policy list", reason)


class TestWithExceptions(unittest.TestCase):
    def test_whole_expression_allowed_although_license_denied(self):
        decision, _ = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", POLICY
        )
        self.assertIs(decision, ALLOW)

    def test_whole_expression_is_matched_case_insensitively(self):
        decision, _ = evaluate_expression(
            "gpl-2.0-ONLY WITH classpath-exception-2.0", POLICY
        )
        self.assertIs(decision, ALLOW)

    def test_license_alone_decides_when_whole_not_listed(self):
        decision, _ = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertIs(decision, DENY)

    def test_allowed_license_with_unlisted_exception_stays_allowed(self):
        decision, _ = evaluate_expression("MIT WITH GCC-exception-3.1", POLICY)
        self.assertIs(decision, ALLOW)

    def test_whole_listed_as_denied_overrides_allowed_license(self):
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT WITH Foo-exception"})
        decision, _ = evaluate_expression("MIT WITH Foo-exception", policy)
        self.assertIs(decision, DENY)


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self):
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failing(), ())

    def test_denied_component_fails_gate_with_per_component_decision(self):
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "bad", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "rev", "version": "3", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        by_name = {d.name: d for d in report.decisions}
        self.assertIs(by_name["ok"].decision, ALLOW)
        self.assertIs(by_name["bad"].decision, DENY)
        self.assertIs(by_name["rev"].decision, REVIEW)
        self.assertEqual([d.name for d in report.failing()], ["bad", "rev"])

    def test_missing_license_is_denied_with_reason_and_others_judged(self):
        report = evaluate_inventory(
            [
                {"name": "nolic", "version": "1"},
                {"name": "none", "version": "1", "license": None},
                {"name": "good", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertIs(by_name["nolic"].decision, DENY)
        self.assertIn("missing", by_name["nolic"].reason)
        self.assertIs(by_name["none"].decision, DENY)
        self.assertIs(by_name["good"].decision, ALLOW)

    def test_malformed_license_is_denied_and_others_still_judged(self):
        report = evaluate_inventory(
            [
                {"name": "broken", "version": "1", "license": "MIT OR"},
                {"name": "numeric", "version": "1", "license": 42},
                {"name": "good", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertIs(by_name["broken"].decision, DENY)
        self.assertIn("malformed", by_name["broken"].reason)
        self.assertIs(by_name["numeric"].decision, DENY)
        self.assertIs(by_name["good"].decision, ALLOW)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_policy_lists_are_case_insensitive(self):
        policy = LicensePolicy(allowed={"mit"})
        decision, _ = evaluate_expression("MIT", policy)
        self.assertIs(decision, ALLOW)


class TestSyntaxErrors(unittest.TestCase):
    def test_unbalanced_open_parenthesis(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR Apache-2.0")

    def test_unbalanced_close_parenthesis(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT OR Apache-2.0)")

    def test_empty_expression(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("   ")

    def test_empty_group(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("()")

    def test_dangling_operator(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT OR")

    def test_leading_operator(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("AND MIT")

    def test_with_without_exception(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("GPL-2.0-only WITH")

    def test_double_with(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT WITH A WITH B")

    def test_malformed_identifier(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT$%")

    def test_non_string_input(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_xor_is_dedicated_error(self):
        with self.assertRaises(SpdxUnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_unknown_operator(self):
        with self.assertRaises(SpdxUnknownOperatorError):
            parse_expression("MIT and Apache-2.0")

    def test_unknown_operator_inside_group(self):
        with self.assertRaises(SpdxUnknownOperatorError):
            parse_expression("(MIT NOT Apache-2.0)")

    def test_unknown_operator_error_is_syntax_error_and_spdx_error(self):
        self.assertTrue(issubclass(SpdxUnknownOperatorError, SpdxSyntaxError))
        self.assertTrue(issubclass(SpdxSyntaxError, SpdxError))

    def test_gate_denies_malformed_expression_without_raising(self):
        report = evaluate_inventory(
            [{"name": "x", "version": "1", "license": "(MIT"}], POLICY
        )
        self.assertIs(report.decisions[0].decision, DENY)
        self.assertIn("malformed", report.decisions[0].reason)

    def test_evaluate_raises_on_syntax_error(self):
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT OR", POLICY)


class TestPolicyValidation(unittest.TestCase):
    def test_bare_string_list_rejected(self):
        with self.assertRaises(TypeError):
            LicensePolicy(allowed="MIT")  # type: ignore[arg-type]

    def test_non_string_entry_rejected(self):
        with self.assertRaises(TypeError):
            LicensePolicy(denied=[1])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
