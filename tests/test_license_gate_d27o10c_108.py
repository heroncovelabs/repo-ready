import unittest

from repo_ready.license_gate_d27o10c_108 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    SPDXSyntaxError,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class ParserTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND WTFPL")
        self.assertEqual(
            tree,
            Or((License("MIT"), And((License("Apache-2.0"), License("WTFPL"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND WTFPL")
        self.assertEqual(
            tree,
            And((Or((License("MIT"), License("Apache-2.0"))), License("WTFPL"))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT AND (Apache-2.0 OR WTFPL)))")
        self.assertEqual(
            tree,
            And((License("MIT"), Or((License("Apache-2.0"), License("WTFPL"))))),
        )

    def test_with_exception_attaches_to_simple_license(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(parse_expression("MIT or Apache-2.0"), parse_expression("MIT OR Apache-2.0"))

    def test_syntax_error_empty(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("   ")

    def test_syntax_error_dangling_operator(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT AND")

    def test_syntax_error_leading_operator(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("OR MIT")

    def test_syntax_error_missing_close_paren(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR Apache-2.0")

    def test_syntax_error_extra_close_paren(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT)")

    def test_syntax_error_empty_parentheses(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("()")

    def test_syntax_error_with_without_exception(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("GPL-2.0-only WITH")

    def test_syntax_error_with_on_parenthesised_group(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_syntax_error_reserved_word_as_license(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("AND")

    def test_syntax_error_two_licenses_without_operator(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT Apache-2.0")

    def test_syntax_error_illegal_character(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT && Apache-2.0")

    def test_syntax_error_non_string(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_unknown_operator_is_a_syntax_error_and_license_error(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT NOT Apache-2.0")
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT XOR Apache-2.0")


class EvaluationTests(unittest.TestCase):
    def test_single_allowed_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)

    def test_single_denied_license(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_single_review_license(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        verdict = evaluate_expression("Unknown-1.0", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertIn("no policy list", verdict.reason)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).decision, DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"X-1.0"}), denied=frozenset({"X-1.0"}))
        self.assertEqual(evaluate_expression("X-1.0", policy).decision, DENY)

    def test_denylist_wins_over_review(self) -> None:
        policy = LicensePolicy(denied=frozenset({"X-1.0"}), copyleft_review=frozenset({"X-1.0"}))
        self.assertEqual(evaluate_expression("X-1.0", policy).decision, DENY)

    def test_review_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"X-1.0"}), copyleft_review=frozenset({"X-1.0"}))
        self.assertEqual(evaluate_expression("X-1.0", policy).decision, REVIEW)

    def test_or_with_forbidden_and_unknown_halves_is_not_denied_by_order(self) -> None:
        # Deciding each half first: AGPL denied, WTFPL allowed -> OR passes.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, ALLOW)

    def test_or_of_denied_and_unlisted_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY).decision, DENY)

    def test_or_takes_best_of_review_and_allow(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0 OR MIT", POLICY).decision, ALLOW)

    def test_and_takes_worst_of_allow_and_review(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)

    def test_and_with_denied_half_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)

    def test_nested_precedence_decides_correctly(self) -> None:
        # AND binds tighter: MIT OR (AGPL AND WTFPL) -> allow via MIT.
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND WTFPL", POLICY).decision, ALLOW)
        # (MIT OR AGPL) AND WTFPL -> AGPL side is denied but MIT allows -> allow.
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND WTFPL", POLICY).decision, ALLOW)
        # (AGPL OR MPL) AND MIT -> best of AGPL/MPL is review, worst with MIT is review.
        self.assertEqual(evaluate_expression("(AGPL-3.0-only OR MPL-2.0) AND MIT", POLICY).decision, REVIEW)

    def test_with_exception_whole_allowed_though_license_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, ALLOW
        )

    def test_with_exception_whole_is_case_insensitive(self) -> None:
        self.assertEqual(
            evaluate_expression("gpl-2.0-only with classpath-EXCEPTION-2.0", POLICY).decision, ALLOW
        )

    def test_with_exception_falls_back_to_license_alone(self) -> None:
        # Whole is on no list, so GPL-2.0-only alone (denied) decides.
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY).decision, DENY)

    def test_with_exception_whole_on_denylist_denies(self) -> None:
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only"}),
            denied=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy).decision, DENY
        )

    def test_with_exception_whole_is_used_not_license_alone(self) -> None:
        # License alone is allowed here; the whole is on the review list and must win.
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only"}),
            copyleft_review=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy).decision, REVIEW
        )

    def test_with_exception_applies_inside_or(self) -> None:
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision,
            ALLOW,
        )

    def test_evaluate_raises_on_malformed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class InventoryGateTests(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        result = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}, {"name": "b", "license": "WTFPL"}],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual([d.decision for d in result.decisions], [ALLOW, ALLOW])
        self.assertEqual(result.violations, ())

    def test_denied_component_fails_gate(self) -> None:
        result = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, ALLOW)
        self.assertEqual(result.decisions[1].decision, DENY)
        self.assertIn("denylist", result.decisions[1].reason)
        self.assertEqual([v.name for v in result.violations], ["b"])

    def test_review_component_fails_gate(self) -> None:
        result = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, REVIEW)
        self.assertIn("copyleft review", result.decisions[0].reason)

    def test_missing_license_denied_others_still_judged(self) -> None:
        result = evaluate_inventory(
            [{"name": "a"}, {"name": "b", "license": "MIT"}, {"name": "c", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertEqual([d.decision for d in result.decisions], [DENY, ALLOW, DENY])
        self.assertIn("missing", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].reason, "MIT is on the allowlist")

    def test_blank_license_denied_as_missing(self) -> None:
        result = evaluate_inventory([{"name": "a", "license": "   "}], POLICY)
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertIn("missing", result.decisions[0].reason)

    def test_malformed_license_denied_with_reason_others_judged(self) -> None:
        result = evaluate_inventory(
            [{"name": "a", "license": "MIT AND"}, {"name": "b", "license": "MIT XOR Apache-2.0"}, {"name": "c", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual([d.decision for d in result.decisions], [DENY, DENY, ALLOW])
        self.assertIn("malformed", result.decisions[0].reason)
        self.assertIn("unknown operator", result.decisions[1].reason)

    def test_non_string_license_denied(self) -> None:
        result = evaluate_inventory([{"name": "a", "license": 42}], POLICY)
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertIn("malformed", result.decisions[0].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
