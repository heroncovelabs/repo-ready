import unittest

from repo_ready.license_gate_d25o6a_122 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    LicenseExpressionError,
    LicensePolicy,
    LicenseRef,
    Or,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_license_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class ParserPrecedenceTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_license_expression("MIT OR Apache-2.0 AND WTFPL")
        self.assertEqual(
            node,
            Or((LicenseRef("MIT"), And((LicenseRef("Apache-2.0"), LicenseRef("WTFPL"))))),
        )

    def test_nested_parentheses_override_precedence(self):
        node = parse_license_expression("(MIT OR Apache-2.0) AND (WTFPL OR BSD-3-Clause)")
        self.assertEqual(
            node,
            And((
                Or((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                Or((LicenseRef("WTFPL"), LicenseRef("BSD-3-Clause"))),
            )),
        )

    def test_deeply_nested_groups(self):
        node = parse_license_expression("((MIT AND (Apache-2.0 OR (WTFPL))))")
        self.assertIsInstance(node, And)
        self.assertEqual(str(node), "(MIT AND (Apache-2.0 OR WTFPL))")

    def test_single_parenthesised_license(self):
        self.assertEqual(parse_license_expression("(MIT)"), LicenseRef("MIT"))

    def test_plus_suffix_is_recorded(self):
        self.assertEqual(parse_license_expression("GPL-2.0+"), LicenseRef("GPL-2.0", plus=True))


class WithExceptionParseTests(unittest.TestCase):
    def test_with_attaches_exception_to_license(self):
        node = parse_license_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, LicenseRef("GPL-2.0-only", False, "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and_and_or(self):
        node = parse_license_expression("MIT OR GPL-2.0-only WITH GCC-exception-3.1 AND Apache-2.0")
        self.assertEqual(
            node,
            Or((
                LicenseRef("MIT"),
                And((LicenseRef("GPL-2.0-only", False, "GCC-exception-3.1"), LicenseRef("Apache-2.0"))),
            )),
        )

    def test_with_on_group_is_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_second_with_is_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression("GPL-2.0-only WITH A-exc WITH B-exc")


class SyntaxErrorTests(unittest.TestCase):
    def assert_rejected(self, text):
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression(text)

    def test_empty_and_blank(self):
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_dangling_operators(self):
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT OR OR Apache-2.0")

    def test_unbalanced_parentheses(self):
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_unknown_operator_is_rejected(self):
        self.assert_rejected("MIT XOR Apache-2.0")
        self.assert_rejected("MIT NOT Apache-2.0")

    def test_lowercase_operator_is_rejected(self):
        self.assert_rejected("MIT or Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")

    def test_with_without_exception_is_rejected(self):
        self.assert_rejected("GPL-2.0-only WITH")
        self.assert_rejected("GPL-2.0-only WITH AND MIT")

    def test_illegal_character_is_rejected(self):
        self.assert_rejected("MIT;Apache-2.0")
        self.assert_rejected("MIT,Apache-2.0")

    def test_excessive_nesting_is_rejected(self):
        self.assert_rejected("(" * 200 + "MIT" + ")" * 200)

    def test_non_string_is_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self):
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class ExpressionEvaluationTests(unittest.TestCase):
    def test_or_takes_best_branch(self):
        # AGPL is denied, WTFPL allowed -> OR passes.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, ALLOW)

    def test_or_with_denied_and_unknown_is_denied(self):
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY).decision, DENY)

    def test_and_takes_worst_branch(self):
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY).decision, REVIEW)

    def test_review_beats_allow_under_or_loses_to_deny_under_and(self):
        self.assertEqual(evaluate_expression("MIT OR LGPL-2.1-only", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("LGPL-2.1-only AND AGPL-3.0-only", POLICY).decision, DENY)

    def test_nested_precedence_is_evaluated(self):
        # MIT OR (AGPL AND MIT) -> MIT wins under OR.
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY).decision, ALLOW)
        # (MIT OR AGPL) AND LGPL -> worst of (allow|deny) and review = deny-or-review.
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only", POLICY).decision, DENY)


class WithPolicyTests(unittest.TestCase):
    def test_whole_with_expression_can_be_allowed_though_license_is_denied(self):
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, ALLOW
        )

    def test_license_alone_is_denied_without_exception(self):
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, DENY)

    def test_unlisted_exception_falls_back_to_license(self):
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY).decision, DENY)

    def test_whole_expression_on_denylist_wins(self):
        policy = LicensePolicy(allowed={"GPL-2.0-only WITH X"}, denied={"GPL-2.0-only WITH X"})
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH X", policy).decision, DENY)

    def test_license_alone_on_allowlist_allows_with_exception(self):
        policy = LicensePolicy(allowed={"MIT"})
        self.assertEqual(evaluate_expression("MIT WITH Some-exception", policy).decision, ALLOW)


class PolicyDecisionTests(unittest.TestCase):
    def test_allowlisted_license_passes(self):
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)

    def test_denylisted_license_fails(self):
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_review_license_needs_review(self):
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)

    def test_unlisted_license_is_denied(self):
        result = evaluate_expression("Totally-Made-Up-1.0", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("not on any policy list", result.reasons[0])

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_denylist_wins_over_review(self):
        policy = LicensePolicy(review={"MIT"}, denied={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("apache-2.0 OR agpl-3.0-ONLY", POLICY).decision, ALLOW)
        self.assertEqual(
            evaluate_expression("gpl-2.0-only WITH classpath-EXCEPTION-2.0", POLICY).decision, ALLOW
        )

    def test_policy_entries_are_case_insensitive(self):
        policy = LicensePolicy(allowed={"mit"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, ALLOW)


class ComponentGateTests(unittest.TestCase):
    def test_missing_license_is_denied_with_reason(self):
        decision = evaluate_component({"name": "a", "version": "1"}, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("missing license", decision.reasons[0])

    def test_malformed_license_is_denied_with_reason(self):
        decision = evaluate_component({"name": "b", "license": "MIT XOR Apache-2.0"}, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed", decision.reasons[0])

    def test_non_string_license_is_denied(self):
        decision = evaluate_component({"name": "c", "license": 42}, POLICY)
        self.assertEqual(decision.decision, DENY)

    def test_bad_component_does_not_stop_inventory(self):
        report = evaluate_inventory(
            [
                {"name": "good", "version": "1.0", "license": "MIT"},
                {"name": "broken", "license": "(MIT"},
                {"name": "missing"},
                {"name": "copyleft", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.name for d in report.decisions], ["good", "broken", "missing", "copyleft"])
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, DENY, DENY, REVIEW])
        self.assertEqual([d.name for d in report.denied], ["broken", "missing"])
        self.assertEqual([d.name for d in report.review], ["copyleft"])
        self.assertFalse(report.passed)

    def test_inventory_passes_when_nothing_denied(self):
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "MPL-2.0"},
                {"name": "c", "version": "3", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())
        self.assertEqual(len(report.review), 1)

    def test_inventory_fails_on_single_denied_component(self):
        report = evaluate_inventory([{"name": "x", "license": "AGPL-3.0-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.denied[0].name, "x")
        self.assertFalse(report.decisions[0].passed)

    def test_component_reason_names_the_denied_license(self):
        decision = evaluate_component({"name": "x", "license": "AGPL-3.0-only OR Unknown-1.0"}, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertTrue(any("Unknown-1.0" in r for r in decision.reasons))

    def test_or_component_passes_with_one_allowed_branch(self):
        decision = evaluate_component({"name": "x", "license": "AGPL-3.0-only OR WTFPL"}, POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reasons, ("WTFPL: allow (allowlist)",))


if __name__ == "__main__":
    unittest.main()
