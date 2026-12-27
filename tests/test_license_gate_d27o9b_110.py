import unittest

from repo_ready.license_gate_d27o9b_110 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
    LicensePolicy,
    LicenseRef,
    OrExpression,
    SPDXSyntaxError,
    WithExpression,
    evaluate_components,
    evaluate_expression,
    parse_spdx,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"},
    denied={"GPL-2.0-only", "AGPL-3.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class ParserPrecedenceTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, OrExpression)
        self.assertIsInstance(tree.operands[1], AndExpression)

    def test_nested_parentheses_change_grouping(self) -> None:
        tree = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(tree, AndExpression)
        self.assertIsInstance(tree.operands[0], OrExpression)

    def test_nested_and_or_precedence_evaluates(self) -> None:
        # OR of (AND of allowed, denied) and allowed -> allow via the right side
        self.assertEqual(
            evaluate_expression("(MIT AND GPL-2.0-only) OR Apache-2.0", POLICY), ALLOW
        )
        # AND of (OR of allowed, denied) and denied -> deny
        self.assertEqual(
            evaluate_expression("(MIT OR GPL-2.0-only) AND AGPL-3.0-only", POLICY), DENY
        )

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parse_spdx("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertIsInstance(tree, AndExpression)
        self.assertEqual(
            tree.operands[1],
            WithExpression("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_plus_suffix_is_part_of_id(self) -> None:
        self.assertEqual(parse_spdx("GPL-2.0+"), LicenseRef("GPL-2.0+"))


class WithExceptionTests(unittest.TestCase):
    def test_whole_with_string_listed_overrides_denied_base(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy),
            ALLOW,
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy), DENY)

    def test_without_whole_listed_base_license_decides(self) -> None:
        policy = LicensePolicy(allowed={"GPL-2.0-only"})
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy),
            ALLOW,
        )

    def test_unlisted_base_with_exception_is_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY), DENY
        )

    def test_with_exception_requires_license_id_not_group(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("(MIT OR Apache-2.0) WITH GCC-exception-3.1")


class PolicyDecisionTests(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY), ALLOW)

    def test_denied_license_fails(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY), DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("Proprietary", POLICY), DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"X-1"}, denied={"X-1"}, review={"X-1"})
        self.assertEqual(evaluate_expression("X-1", policy), DENY)

    def test_review_wins_over_allow(self) -> None:
        policy = LicensePolicy(allowed={"X-1"}, review={"X-1"})
        self.assertEqual(evaluate_expression("X-1", policy), REVIEW)

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND WTFPL", POLICY), DENY)
        self.assertEqual(evaluate_expression("MPL-2.0 OR Proprietary", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MPL-2.0 AND MIT", POLICY), REVIEW)

    def test_or_with_unknown_and_denied_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY), DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY), DENY)
        self.assertEqual(evaluate_expression("mpl-2.0 with gcc-exception-3.1", POLICY), REVIEW)

    def test_component_inventory_pass(self) -> None:
        report = evaluate_components(
            [Component("a", "MIT"), {"name": "b", "license": "MIT OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_component_inventory_fail_with_per_component_decisions(self) -> None:
        report = evaluate_components(
            [
                Component("ok", "MIT"),
                Component("copyleft", "MPL-2.0"),
                Component("bad", "AGPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(decisions, {"ok": ALLOW, "copyleft": REVIEW, "bad": DENY})
        self.assertTrue(report.decisions[2].reasons)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_components(
            [Component("none", None), {"name": "blank", "license": "  "}, Component("ok", "MIT")],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["none"].decision, DENY)
        self.assertEqual(decisions["blank"].decision, DENY)
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertIn("license missing", decisions["none"].reasons[0])
        self.assertFalse(report.passed)

    def test_malformed_component_denied_with_reason_others_judged(self) -> None:
        report = evaluate_components(
            [Component("broken", "MIT AND"), Component("ok", "Apache-2.0")], POLICY
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("malformed", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_non_string_license_denied(self) -> None:
        report = evaluate_components([{"name": "x", "license": 42}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_report_to_dict(self) -> None:
        report = evaluate_components([Component("ok", "MIT")], POLICY)
        self.assertEqual(report.to_dict()["passed"], True)
        self.assertEqual(report.to_dict()["components"][0]["decision"], ALLOW)


class SyntaxErrorTests(unittest.TestCase):
    def test_empty_expression(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("   ")

    def test_non_string_expression(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx(None)  # type: ignore[arg-type]

    def test_unbalanced_parentheses(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("(MIT OR Apache-2.0")
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("MIT OR Apache-2.0)")

    def test_dangling_operator(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("MIT AND")
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("OR MIT")

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("MIT XOR Apache-2.0")

    def test_missing_operator_between_ids(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("MIT Apache-2.0")

    def test_with_without_exception(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("GPL-2.0-only WITH")

    def test_double_with_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("GPL-2.0-only WITH A WITH B")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx("MIT; GPL")

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SPDXSyntaxError, ValueError))


if __name__ == "__main__":
    unittest.main()
