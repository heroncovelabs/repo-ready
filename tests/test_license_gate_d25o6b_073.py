import unittest

from repo_ready.license_gate_d25o6b_073 import (
    ALLOW,
    DENY,
    REVIEW,
    CompoundNode,
    LicenseNode,
    LicensePolicy,
    SPDXSyntaxError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only", "WTFPL", "MIT-DENIED-OVERLAP"},
    review={"LGPL-2.1-only", "MPL-2.0", "MIT-DENIED-OVERLAP"},
)


class TestParsing(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, CompoundNode)
        self.assertEqual(node.operator, "OR")
        self.assertIsInstance(node.right, CompoundNode)
        self.assertEqual(node.right.operator, "AND")

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(node.operator, "AND")
        self.assertIsInstance(node.left, CompoundNode)
        self.assertEqual(node.left.operator, "OR")

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT)) OR (Apache-2.0 AND (BSD-3-Clause OR MPL-2.0))")
        self.assertEqual(node.operator, "OR")
        self.assertEqual(node.left, LicenseNode("MIT"))

    def test_with_binds_exception_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.left, LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(parse_expression("MIT or Apache-2.0").operator, "OR")


class TestWithExceptions(unittest.TestCase):
    def test_whole_pair_entry_overrides_denied_base_license(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy), DENY)

    def test_base_license_decides_when_pair_not_listed(self) -> None:
        policy = LicensePolicy(allowed={"GPL-2.0-only"})
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Some-exception", policy), ALLOW
        )

    def test_pair_matching_is_case_insensitive(self) -> None:
        policy = LicensePolicy(allowed={"gpl-2.0-only with classpath-exception-2.0"})
        self.assertEqual(
            evaluate_expression("GPL-2.0-ONLY WITH Classpath-Exception-2.0", policy), ALLOW
        )


class TestPolicyDecisions(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY), ALLOW)

    def test_denied_license_fails(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY), DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("Unlisted-1.0", POLICY), DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        self.assertEqual(evaluate_expression("MIT-DENIED-OVERLAP", POLICY), DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY), DENY)

    def test_or_takes_best_part(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY), ALLOW)

    def test_or_with_denied_and_unknown_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY), DENY)

    def test_or_prefers_review_over_deny(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY), REVIEW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT AND Unlisted-1.0", POLICY), DENY)

    def test_nested_precedence_in_policy(self) -> None:
        # AND binds tighter: MIT OR (MPL-2.0 AND AGPL) -> MIT -> allow
        self.assertEqual(evaluate_expression("MIT OR MPL-2.0 AND AGPL-3.0-only", POLICY), ALLOW)
        # (MIT OR MPL-2.0) AND AGPL -> worst of (allow/review) and deny -> deny
        self.assertEqual(
            evaluate_expression("(MIT OR MPL-2.0) AND AGPL-3.0-only", POLICY), DENY
        )

    def test_gate_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())

    def test_gate_fails_on_denied_component_and_reports_it(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.failures], ["b"])
        self.assertEqual(report.failures[0].decision, DENY)

    def test_gate_fails_on_review_component(self) -> None:
        report = evaluate_inventory([{"name": "c", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)

    def test_per_component_decisions_have_reasons(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "rev", "license": "MPL-2.0"},
                {"name": "bad", "license": "WTFPL"},
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW, DENY])
        for decision in report.decisions:
            self.assertTrue(decision.reason)


class TestMalformedInput(unittest.TestCase):
    def test_empty_expression_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("   ")

    def test_unbalanced_open_parenthesis_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR Apache-2.0")

    def test_unbalanced_close_parenthesis_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT) OR Apache-2.0")

    def test_dangling_operator_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT AND")

    def test_leading_operator_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("OR MIT")

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT XOR Apache-2.0")

    def test_with_without_exception_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("GPL-2.0-only WITH")

    def test_with_after_parenthesis_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT) WITH Classpath-exception-2.0")

    def test_invalid_character_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT; Apache-2.0")

    def test_non_string_expression_raises(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_missing_license_is_denied_with_reason(self) -> None:
        decision = evaluate_component("pkg", None, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("missing", decision.reason)

    def test_malformed_license_is_denied_but_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT AND (Apache-2.0"},
                {"name": "fine", "license": "MIT"},
                {"name": "empty", "license": ""},
                {"name": "wrongtype", "license": 42},
            ],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("malformed", decisions["broken"].reason)
        self.assertEqual(decisions["fine"].decision, ALLOW)
        self.assertEqual(decisions["empty"].decision, DENY)
        self.assertEqual(decisions["wrongtype"].decision, DENY)
        self.assertFalse(report.passed)

    def test_non_mapping_component_is_denied(self) -> None:
        report = evaluate_inventory(["MIT", {"name": "ok", "license": "MIT"}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_policy_rejects_blank_entries(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowed={"  "})


if __name__ == "__main__":
    unittest.main()
