import unittest

from repo_ready.license_gate_d25o6a_085 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SpdxExpressionError,
    SpdxSyntaxError,
    SpdxUnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "WTFPL", "Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


def decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy)[0]


class TestParserPrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.left, License("MIT"))
        self.assertIsInstance(node.right, And)
        self.assertEqual(node.right.left, License("Apache-2.0"))
        self.assertEqual(node.right.right, License("BSD-3-Clause"))

    def test_parentheses_override_precedence(self) -> None:
        node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, And)
        self.assertIsInstance(node.left, Or)
        self.assertEqual(node.right, License("BSD-3-Clause"))

    def test_nested_parentheses_build_nested_tree(self) -> None:
        node = parse_spdx_expression("MIT AND ((ISC OR BSD-2-Clause) AND Zlib)")
        self.assertIsInstance(node, And)
        self.assertEqual(node.left, License("MIT"))
        self.assertIsInstance(node.right, And)
        self.assertIsInstance(node.right.left, Or)

    def test_nested_and_or_precedence_evaluates_correctly(self) -> None:
        # allow OR (deny AND review) -> allow
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND LGPL-2.1-only"), ALLOW)
        # (allow OR deny) AND review -> worst of review and allow -> review
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only"), REVIEW)
        # deny AND (allow OR review) -> deny
        self.assertEqual(decide("AGPL-3.0-only AND (MIT OR LGPL-2.1-only)"), DENY)

    def test_operators_are_case_insensitive(self) -> None:
        node = parse_spdx_expression("mit or apache-2.0")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.left.license_id.upper(), "MIT")
        self.assertEqual(node.right.license_id.upper(), "APACHE-2.0")

    def test_or_later_suffix_is_kept(self) -> None:
        self.assertEqual(parse_spdx_expression("GPL-2.0+"),
                         License("GPL-2.0", or_later=True))


class TestWithExceptions(unittest.TestCase):
    def test_with_parses_into_license_exception(self) -> None:
        node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, License("GPL-2.0-only", False, "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and_and_or(self) -> None:
        node = parse_spdx_expression("MIT AND GPL-2.0-only WITH GCC-exception-3.1 OR ISC")
        self.assertIsInstance(node, Or)
        self.assertIsInstance(node.left, And)
        self.assertEqual(node.left.right.exception, "GCC-exception-3.1")

    def test_whole_with_term_can_be_allowed_when_bare_license_denied(self) -> None:
        policy = LicensePolicy(
            allowed=["GPL-2.0-only WITH Classpath-exception-2.0"],
            denied=["GPL-2.0-only"],
        )
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW)
        self.assertEqual(decide("GPL-2.0-only", policy), DENY)
        self.assertEqual(decide("GPL-2.0-only WITH Other-exception", policy), DENY)

    def test_whole_with_term_on_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(
            allowed=["GPL-2.0-only WITH X"], denied=["GPL-2.0-only WITH X"]
        )
        self.assertEqual(decide("GPL-2.0-only WITH X", policy), DENY)

    def test_license_alone_decides_when_whole_not_listed(self) -> None:
        self.assertEqual(decide("MIT WITH Some-exception"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only WITH Some-exception"), DENY)

    def test_with_must_be_followed_by_exception_id(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("GPL-2.0-only WITH")
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("GPL-2.0-only WITH AND MIT")

    def test_with_cannot_follow_parenthesised_group(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("(MIT OR ISC) WITH Classpath-exception-2.0")


class TestPolicyDecisions(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)

    def test_denied_license_fails(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only"), DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(decide("MPL-2.0"), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(decide("Unknown-1.0"), DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed=["X"], denied=["X"], review=["X"])
        self.assertEqual(decide("X", policy), DENY)

    def test_review_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=["X"], review=["X"])
        self.assertEqual(decide("X", policy), REVIEW)

    def test_or_takes_best_so_forbidden_or_unknown_is_not_a_pass_by_accident(self) -> None:
        # One half forbidden and the other unknown: OR picks the allowed side.
        self.assertEqual(decide("AGPL-3.0-only OR WTFPL"), ALLOW)
        # Both halves forbidden or unknown: denied.
        self.assertEqual(decide("AGPL-3.0-only OR Unknown-1.0"), DENY)

    def test_and_takes_worst(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("MIT AND WTFPL"), ALLOW)

    def test_or_of_review_and_allow_is_allow(self) -> None:
        self.assertEqual(decide("MPL-2.0 OR MIT"), ALLOW)

    def test_or_of_review_and_deny_is_review(self) -> None:
        self.assertEqual(decide("MPL-2.0 OR AGPL-3.0-only"), REVIEW)

    def test_leaf_results_explain_each_term(self) -> None:
        decision, leaves = evaluate_expression("MIT OR AGPL-3.0-only", POLICY)
        self.assertEqual(decision, ALLOW)
        self.assertEqual([leaf.decision for leaf in leaves], [ALLOW, DENY])
        self.assertIn("denylist", leaves[1].reason)

    def test_license_ids_match_case_insensitively(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("agpl-3.0-ONLY"), DENY)
        self.assertEqual(decide("mpl-2.0"), REVIEW)

    def test_policy_rejects_invalid_entries(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowed=[""])
        with self.assertRaises(TypeError):
            LicensePolicy(allowed="MIT")


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.components[0].decision, ALLOW)
        self.assertEqual(report.failures, ())

    def test_denied_component_fails_inventory(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([c.name for c in report.failures], ["b"])
        self.assertEqual(report.components[1].decision, DENY)
        self.assertIn("denylist", report.components[1].reasons[0])

    def test_review_component_is_not_a_pass(self) -> None:
        report = evaluate_inventory([{"name": "m", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.components[0].decision, REVIEW)
        self.assertFalse(report.passed)

    def test_missing_license_is_denied_and_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "nolic"},
                {"name": "empty", "license": "   "},
                {"name": "num", "license": 42},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        decisions = [c.decision for c in report.components]
        self.assertEqual(decisions, [DENY, DENY, DENY, ALLOW])
        self.assertIn("missing", report.components[0].reasons[0])

    def test_malformed_expression_is_denied_without_raising(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "license": "MIT AND (ISC"},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], [DENY, ALLOW])
        self.assertIn("malformed", report.components[0].reasons[0])

    def test_non_mapping_component_is_denied(self) -> None:
        report = evaluate_inventory(["not-a-mapping", {"name": "ok", "license": "MIT"}], POLICY)
        self.assertEqual([c.decision for c in report.components], [DENY, ALLOW])

    def test_report_to_dict_is_json_ready(self) -> None:
        report = evaluate_inventory([{"name": "a", "version": "1", "license": "MIT"}], POLICY)
        data = report.to_dict()
        self.assertEqual(data["passed"], True)
        self.assertEqual(data["components"][0]["decision"], ALLOW)


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax_error(self, text: str) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression(text)

    def test_empty_expression_rejected(self) -> None:
        self.assert_syntax_error("")
        self.assert_syntax_error("   ")

    def test_unbalanced_parentheses_rejected(self) -> None:
        self.assert_syntax_error("(MIT OR ISC")
        self.assert_syntax_error("MIT OR ISC)")

    def test_dangling_operator_rejected(self) -> None:
        self.assert_syntax_error("MIT AND")
        self.assert_syntax_error("OR MIT")
        self.assert_syntax_error("MIT OR")

    def test_empty_group_rejected(self) -> None:
        self.assert_syntax_error("()")
        self.assert_syntax_error("MIT AND ()")

    def test_two_licenses_without_operator_rejected(self) -> None:
        # A bare word in operator position is reported as an unknown operator,
        # which is still a SpdxExpressionError, so the gate fails closed.
        with self.assertRaises(SpdxExpressionError):
            parse_spdx_expression("MIT ISC")
        self.assert_syntax_error("MIT (ISC)")

    def test_illegal_characters_rejected(self) -> None:
        self.assert_syntax_error("MIT & ISC")
        self.assert_syntax_error("MIT,ISC")

    def test_malformed_license_id_rejected(self) -> None:
        self.assert_syntax_error("MIT-")
        self.assert_syntax_error("-MIT")

    def test_exception_with_plus_rejected(self) -> None:
        self.assert_syntax_error("GPL-2.0-only WITH Classpath-exception-2.0+")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression(None)  # type: ignore[arg-type]

    def test_all_syntax_errors_are_spdx_expression_errors(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            parse_spdx_expression("MIT AND")


class TestUnknownOperators(unittest.TestCase):
    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(SpdxUnknownOperatorError) as ctx:
            parse_spdx_expression("MIT XOR ISC")
        self.assertIn("XOR", str(ctx.exception))

    def test_unknown_operator_is_fail_closed_in_evaluation(self) -> None:
        with self.assertRaises(SpdxExpressionError):
            evaluate_expression("MIT NAND ISC", POLICY)

    def test_unknown_operator_in_inventory_is_denied(self) -> None:
        report = evaluate_inventory(
            [{"name": "x", "license": "MIT XOR ISC"}, {"name": "y", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], [DENY, ALLOW])
        self.assertIn("unknown operator", report.components[0].reasons[0])


if __name__ == "__main__":
    unittest.main()
