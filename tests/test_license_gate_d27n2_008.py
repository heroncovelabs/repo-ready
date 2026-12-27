import unittest

from repo_ready.license_gate_d27n2_008 import (
    ALLOW,
    DENY,
    REVIEW,
    CompoundExpression,
    LicensePolicy,
    LicenseTerm,
    SpdxExpressionError,
    SpdxSyntaxError,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause"],
    denied=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class ParserPrecedenceTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, CompoundExpression)
        self.assertEqual(tree.operator, "OR")
        self.assertEqual(tree.left, LicenseTerm("MIT"))
        self.assertIsInstance(tree.right, CompoundExpression)
        self.assertEqual(tree.right.operator, "AND")

    def test_parentheses_override_precedence(self):
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(tree.operator, "AND")
        self.assertIsInstance(tree.left, CompoundExpression)
        self.assertEqual(tree.left.operator, "OR")

    def test_nested_and_or_precedence_evaluates(self):
        # AND binds tighter: MIT OR (GPL AND MIT) -> MIT -> allow
        self.assertEqual(
            evaluate_expression("MIT OR GPL-2.0-only AND MIT", POLICY).decision, ALLOW
        )
        # (MIT OR GPL) AND GPL -> AND of allow-or-deny with deny -> deny
        self.assertEqual(
            evaluate_expression("(MIT OR GPL-2.0-only) AND GPL-2.0-only", POLICY).decision,
            DENY,
        )

    def test_deeply_nested_parentheses(self):
        tree = parse_expression("((((MIT))) OR ((Apache-2.0 AND (BSD-3-Clause))))")
        self.assertEqual(tree.operator, "OR")


class WithExceptionTests(unittest.TestCase):
    def test_with_attaches_exception_to_license(self):
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            tree, LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_whole_expression_entry_overrides_denied_license(self):
        policy = LicensePolicy.from_lists(
            allowed=["GPL-2.0-only WITH Classpath-exception-2.0"],
            denied=["GPL-2.0-only"],
        )
        result = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", policy
        )
        self.assertEqual(result.decision, ALLOW)
        self.assertIn("named as a whole", result.leaves[0].reason)

    def test_without_whole_entry_license_alone_decides(self):
        result = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", POLICY
        )
        self.assertEqual(result.decision, DENY)
        self.assertIn("decided by the license alone", result.leaves[0].reason)

    def test_whole_entry_only_matches_exact_exception(self):
        policy = LicensePolicy.from_lists(
            allowed=["GPL-2.0-only WITH Classpath-exception-2.0"],
            denied=["GPL-2.0-only"],
        )
        result = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy)
        self.assertEqual(result.decision, DENY)

    def test_with_requires_single_license_and_exception(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT WITH")
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT WITH AND")
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("A WITH B WITH C")


class CombinationTests(unittest.TestCase):
    def test_or_takes_best_of_parts(self):
        # One half forbidden, the other unknown: OR must not pass on the
        # forbidden half, and must not deny while an allowed half exists.
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, DENY
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR LGPL-2.1-only", POLICY).decision,
            REVIEW,
        )

    def test_and_takes_worst_of_parts(self):
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT AND WTFPL", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", POLICY).decision, ALLOW)

    def test_denylist_wins_over_other_lists(self):
        policy = LicensePolicy.from_lists(
            allowed=["X-1.0"], denied=["X-1.0"], review=["X-1.0"]
        )
        self.assertEqual(evaluate_expression("X-1.0", policy).decision, DENY)

    def test_unlisted_license_is_denied(self):
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("not on any policy list", result.leaves[0].reason)

    def test_or_later_suffix_is_part_of_id(self):
        self.assertEqual(evaluate_expression("MIT+", POLICY).decision, DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("gpl-2.0-ONLY", POLICY).decision, DENY)
        self.assertEqual(
            evaluate_expression("mit OR APACHE-2.0", POLICY).decision, ALLOW
        )
        policy = LicensePolicy.from_lists(
            allowed=["gpl-2.0-only with CLASSPATH-EXCEPTION-2.0"],
            denied=["GPL-2.0-only"],
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy).decision,
            ALLOW,
        )


class SyntaxErrorTests(unittest.TestCase):
    def test_empty_and_whitespace_expressions(self):
        for text in ("", "   "):
            with self.assertRaises(SpdxSyntaxError):
                parse_expression(text)

    def test_unbalanced_parentheses(self):
        for text in ("(MIT", "MIT)", "((MIT OR Apache-2.0)", "()"):
            with self.assertRaises(SpdxSyntaxError, msg=text):
                parse_expression(text)

    def test_dangling_operators(self):
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR Apache-2.0"):
            with self.assertRaises(SpdxSyntaxError, msg=text):
                parse_expression(text)

    def test_two_adjacent_licenses(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT Apache-2.0")

    def test_illegal_characters(self):
        for text in ("MIT;", "MIT/Apache", "+MIT", "MIT +", "MIT,Apache-2.0"):
            with self.assertRaises(SpdxSyntaxError, msg=text):
                parse_expression(text)

    def test_non_string_expression(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_is_rejected(self):
        text = "(" * 200 + "MIT" + ")" * 200
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(text)

    def test_all_parser_errors_share_base_class(self):
        self.assertTrue(issubclass(SpdxSyntaxError, SpdxExpressionError))
        self.assertTrue(issubclass(UnknownOperatorError, SpdxExpressionError))


class UnknownOperatorTests(unittest.TestCase):
    def test_unknown_infix_operator_is_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError) as ctx:
            parse_expression("MIT XOR Apache-2.0")
        self.assertIn("XOR", str(ctx.exception))

    def test_lowercase_operators_are_unknown(self):
        for text in ("MIT and Apache-2.0", "MIT or Apache-2.0", "MIT with Foo"):
            with self.assertRaises(UnknownOperatorError, msg=text):
                parse_expression(text)

    def test_unknown_operator_in_leading_position(self):
        with self.assertRaises(UnknownOperatorError):
            parse_expression("NOT MIT")


class PolicyGateTests(unittest.TestCase):
    def test_all_allowed_passes(self):
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.counts, {ALLOW: 2, REVIEW: 0, DENY: 0})
        self.assertEqual(report.failing(), ())

    def test_review_fails_gate(self):
        report = evaluate_inventory(
            [{"name": "lib", "license": "MPL-2.0"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.components[0].decision, REVIEW)

    def test_denied_component_fails_gate_with_reason(self):
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "bad", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([c.name for c in report.failing()], ["bad"])
        self.assertIn("AGPL-3.0-only", report.components[1].reason)

    def test_missing_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [
                {"name": "no-license"},
                {"name": "null", "license": None},
                {"name": "blank", "license": "   "},
                {"name": "number", "license": 3},
                {"name": "good", "license": "MIT"},
            ],
            POLICY,
        )
        decisions = [c.decision for c in report.components]
        self.assertEqual(decisions, [DENY, DENY, DENY, DENY, ALLOW])
        self.assertIn("missing or non-string", report.components[0].reason)

    def test_malformed_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "(MIT AND"},
                {"name": "xor", "license": "MIT XOR Apache-2.0"},
                {"name": "good", "license": "BSD-3-Clause"},
            ],
            POLICY,
        )
        self.assertEqual(
            [c.decision for c in report.components], [DENY, DENY, ALLOW]
        )
        self.assertIn("malformed license expression", report.components[0].reason)
        self.assertIn("XOR", report.components[1].reason)

    def test_component_name_fallback_and_order_preserved(self):
        report = evaluate_inventory(
            [{"license": "MIT"}, {"name": "z", "license": "MIT"}, {"name": "a", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(
            [c.name for c in report.components],
            ["<component 0>", "z", "a"],
        )

    def test_empty_inventory_passes(self):
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.components, ())


if __name__ == "__main__":
    unittest.main()
