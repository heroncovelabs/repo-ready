import unittest

from repo_ready.license_gate_d25o5_198 import (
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
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_spdx_expression("MIT"), License("MIT"))

    def test_with_exception_binds_to_license(self) -> None:
        self.assertEqual(
            parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_and_before_or_on_left(self) -> None:
        node = parse_spdx_expression("MIT AND ISC OR Apache-2.0")
        self.assertEqual(node, Or(And(License("MIT"), License("ISC")), License("Apache-2.0")))

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_spdx_expression("(MIT OR ISC) AND (Apache-2.0 OR BSD-2-Clause)")
        self.assertEqual(
            node,
            And(
                Or(License("MIT"), License("ISC")),
                Or(License("Apache-2.0"), License("BSD-2-Clause")),
            ),
        )

    def test_deeply_nested_parentheses(self) -> None:
        node = parse_spdx_expression("((MIT))")
        self.assertEqual(node, License("MIT"))

    def test_operators_case_insensitive(self) -> None:
        self.assertEqual(parse_spdx_expression("mit or isc"), Or(License("mit"), License("isc")))

    def test_unbalanced_open_paren_is_syntax_error(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("(MIT OR ISC")

    def test_unbalanced_close_paren_is_syntax_error(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("MIT OR ISC)")

    def test_empty_expression_is_syntax_error(self) -> None:
        for text in ("", "   ", "()"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_spdx_expression(text)

    def test_dangling_operator_is_syntax_error(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR ISC"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_spdx_expression(text)

    def test_with_without_exception_is_syntax_error(self) -> None:
        for text in ("MIT WITH", "MIT WITH AND ISC", "(MIT) WITH Classpath-exception-2.0"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_spdx_expression(text)

    def test_missing_operator_is_syntax_error(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("MIT ISC")

    def test_unknown_word_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_spdx_expression("MIT XOR ISC")

    def test_symbol_operators_raise_dedicated_error(self) -> None:
        for text in ("MIT && ISC", "MIT | ISC", "!MIT", "MIT ^ ISC"):
            with self.subTest(text=text), self.assertRaises(UnknownOperatorError):
                parse_spdx_expression(text)

    def test_unknown_operator_is_fail_closed_through_gate(self) -> None:
        result = evaluate_component({"name": "x", "license": "MIT XOR ISC"}, POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("malformed", result.reason)

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(SPDXSyntaxError, LicenseExpressionError))
        self.assertTrue(issubclass(UnknownOperatorError, SPDXSyntaxError))


class TestLeafDecisions(unittest.TestCase):
    def test_allowlist_allows(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)

    def test_denylist_denies(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_review_list_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        result = evaluate_expression("Beerware", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("not on any policy list", result.reason)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"}, copyleft_review={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_review_wins_over_allow(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, copyleft_review={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, REVIEW)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).decision, DENY)
        self.assertEqual(LicensePolicy(allowed={"mit"}).allowed, frozenset({"MIT"}))

    def test_with_pair_listed_as_whole_overrides_denied_base(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision,
            ALLOW,
        )

    def test_with_pair_not_listed_falls_back_to_license_alone(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertEqual(result.leaves[0][2], "denylist")

    def test_with_pair_whole_denied_wins_over_allowed_base(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT WITH Foo-exception"})
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", policy).decision, DENY)

    def test_with_pair_matches_case_insensitively(self) -> None:
        result = evaluate_expression("gpl-2.0-only with classpath-exception-2.0", POLICY)
        self.assertEqual(result.decision, ALLOW)


class TestCombination(unittest.TestCase):
    def test_or_takes_best_part(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)

    def test_or_with_forbidden_and_unknown_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL-unknown", POLICY).decision, DENY)

    def test_or_with_review_and_allow_is_allow(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0 OR MIT", POLICY).decision, ALLOW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)

    def test_and_with_all_allowed_is_allow(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", POLICY).decision, ALLOW)

    def test_nested_precedence_and_inside_or(self) -> None:
        # MIT OR (AGPL AND MIT) == MIT OR deny == allow
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY).decision, ALLOW)
        # (MIT OR AGPL) AND MPL == best(allow, deny) worst review == review
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY).decision, REVIEW
        )

    def test_precedence_changes_outcome(self) -> None:
        # Without parentheses AND binds first: AGPL AND MIT -> deny; OR MPL -> review.
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT OR MPL-2.0", POLICY).decision, REVIEW)
        # With parentheses the OR binds first: AGPL AND (MIT OR MPL) -> deny.
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND (MIT OR MPL-2.0)", POLICY).decision, DENY)

    def test_trace_lists_every_license(self) -> None:
        result = evaluate_expression("MIT OR AGPL-3.0-only", POLICY)
        self.assertEqual([leaf[0] for leaf in result.leaves], ["MIT", "AGPL-3.0-only"])


class TestInventoryPolicy(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}, {"name": "b", "license": "Apache-2.0"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "version": "2", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([c.name for c in report.failures], ["b"])
        self.assertEqual(report.components[1].decision, DENY)
        self.assertEqual(report.components[1].version, "2")

    def test_review_component_fails_gate_with_decision(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.components[0].decision, REVIEW)

    def test_per_component_decisions_are_independent(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "review", "license": "LGPL-2.1-only"},
                {"name": "deny", "license": "Beerware"},
            ],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], [ALLOW, REVIEW, DENY])

    def test_missing_license_denied_others_still_judged(self) -> None:
        for raw in (None, "", "   "):
            with self.subTest(raw=raw):
                report = evaluate_inventory(
                    [{"name": "nolic", "license": raw}, {"name": "ok", "license": "MIT"}], POLICY
                )
                self.assertEqual(report.components[0].decision, DENY)
                self.assertEqual(report.components[0].reason, "missing license")
                self.assertEqual(report.components[1].decision, ALLOW)

    def test_malformed_license_denied_with_reason_others_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT AND (ISC"}, {"name": "ok", "license": "MIT"}], POLICY
        )
        self.assertEqual(report.components[0].decision, DENY)
        self.assertTrue(report.components[0].reason.startswith("malformed license:"))
        self.assertEqual(report.components[1].decision, ALLOW)

    def test_non_string_license_denied(self) -> None:
        result = evaluate_component({"name": "x", "license": ["MIT"]}, POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("malformed", result.reason)

    def test_missing_name_still_reported(self) -> None:
        result = evaluate_component({"license": "MIT"}, POLICY)
        self.assertEqual(result.name, "<unnamed>")
        self.assertEqual(result.decision, ALLOW)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_invalid_policy_entry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowed={"  "})


if __name__ == "__main__":
    unittest.main()
