import unittest

from repo_ready.license_gate_d27o9a_134 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    Or,
    Policy,
    SPDXSyntaxError,
    UnknownOperatorError,
    evaluate_inventory,
    parse_expression,
)

POLICY = Policy(
    allowed=["MIT", "Apache-2.0", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["GPL-2.0-only", "AGPL-3.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND WTFPL")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.left, License("MIT"))
        self.assertIsInstance(node.right, And)
        self.assertEqual(node.right.left, License("Apache-2.0"))
        self.assertEqual(node.right.right, License("WTFPL"))

    def test_nested_parentheses_change_grouping(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND (WTFPL OR ISC)")
        self.assertIsInstance(node, And)
        self.assertIsInstance(node.left, Or)
        self.assertIsInstance(node.right, Or)
        self.assertEqual(node.right.right, License("ISC"))

    def test_deeply_nested_parentheses(self) -> None:
        node = parse_expression("((MIT))")
        self.assertEqual(node, License("MIT"))

    def test_with_exception_attaches_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertIsInstance(node, Or)
        self.assertEqual(
            node.left, License("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_with_exception_inside_parentheses(self) -> None:
        node = parse_expression("(GPL-2.0-only WITH GCC-exception-3.1) AND MIT")
        self.assertEqual(node.left, License("GPL-2.0-only", "GCC-exception-3.1"))

    def test_plus_suffix_and_plus_or_later_accepted(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_syntax_error_unbalanced_open_paren(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR Apache-2.0")

    def test_syntax_error_unbalanced_close_paren(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT) OR Apache-2.0")

    def test_syntax_error_dangling_operator(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT AND")

    def test_syntax_error_leading_operator(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("OR MIT")

    def test_syntax_error_empty_expression(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("   ")

    def test_syntax_error_with_without_exception(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("GPL-2.0-only WITH")

    def test_syntax_error_with_on_parenthesised_group(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT) WITH Classpath-exception-2.0")

    def test_syntax_error_empty_parentheses(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("()")

    def test_syntax_error_non_string(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_symbols_rejected(self) -> None:
        for text in ("MIT && Apache-2.0", "MIT || Apache-2.0", "MIT & WTFPL"):
            with self.subTest(text=text), self.assertRaises(UnknownOperatorError):
                parse_expression(text)

    def test_unknown_operator_word_rejected(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_unknown(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT and Apache-2.0")

    def test_unknown_operator_is_a_syntax_error_subclass(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, SPDXSyntaxError))


class TestPolicyDecisions(unittest.TestCase):
    def test_allowlisted_license_allowed(self) -> None:
        self.assertEqual(POLICY.evaluate("MIT")[0], ALLOW)

    def test_denylisted_license_denied(self) -> None:
        self.assertEqual(POLICY.evaluate("AGPL-3.0-only")[0], DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(POLICY.evaluate("MPL-2.0")[0], REVIEW)

    def test_unlisted_license_denied(self) -> None:
        verdict, reasons = POLICY.evaluate("Beerware")
        self.assertEqual(verdict, DENY)
        self.assertIn("no policy list", reasons[0])

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = Policy(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(policy.evaluate("MIT")[0], DENY)

    def test_denylist_wins_over_review(self) -> None:
        policy = Policy(denied=["MPL-2.0"], review=["MPL-2.0"])
        self.assertEqual(policy.evaluate("MPL-2.0")[0], DENY)

    def test_review_wins_over_allowlist(self) -> None:
        policy = Policy(allowed=["MPL-2.0"], review=["MPL-2.0"])
        self.assertEqual(policy.evaluate("MPL-2.0")[0], REVIEW)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(POLICY.evaluate("mit")[0], ALLOW)
        self.assertEqual(POLICY.evaluate("agpl-3.0-ONLY")[0], DENY)
        self.assertEqual(Policy(allowed=["mit"]).evaluate("MIT")[0], ALLOW)

    def test_or_takes_best_so_agpl_or_wtfpl_passes(self) -> None:
        verdict, _ = POLICY.evaluate("AGPL-3.0-only OR WTFPL")
        self.assertEqual(verdict, ALLOW)

    def test_and_takes_worst(self) -> None:
        self.assertEqual(POLICY.evaluate("MIT AND AGPL-3.0-only")[0], DENY)
        self.assertEqual(POLICY.evaluate("MIT AND MPL-2.0")[0], REVIEW)

    def test_or_of_review_and_deny_needs_review(self) -> None:
        self.assertEqual(POLICY.evaluate("AGPL-3.0-only OR MPL-2.0")[0], REVIEW)

    def test_or_of_two_unknowns_denied(self) -> None:
        self.assertEqual(POLICY.evaluate("Foo OR Bar")[0], DENY)

    def test_nested_precedence_decision(self) -> None:
        # MIT AND (GPL-2.0-only OR AGPL-3.0-only) -> worst(allow, deny) = deny
        self.assertEqual(POLICY.evaluate("MIT AND (GPL-2.0-only OR AGPL-3.0-only)")[0], DENY)
        # MIT OR GPL-2.0-only AND AGPL-3.0-only -> allow OR (deny AND deny)
        self.assertEqual(POLICY.evaluate("MIT OR GPL-2.0-only AND AGPL-3.0-only")[0], ALLOW)

    def test_with_whole_listed_allows_despite_denied_base(self) -> None:
        verdict, _ = POLICY.evaluate("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(verdict, ALLOW)

    def test_with_whole_not_listed_falls_back_to_base(self) -> None:
        verdict, _ = POLICY.evaluate("GPL-2.0-only WITH GCC-exception-3.1")
        self.assertEqual(verdict, DENY)

    def test_with_whole_lookup_case_insensitive_ids(self) -> None:
        verdict, _ = POLICY.evaluate("gpl-2.0-only WITH classpath-exception-2.0")
        self.assertEqual(verdict, ALLOW)

    def test_lowercase_with_operator_is_unknown(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            POLICY.evaluate("gpl-2.0-only with classpath-exception-2.0")

    def test_with_base_allowed_and_whole_unlisted(self) -> None:
        policy = Policy(allowed=["GPL-2.0-only"])
        self.assertEqual(policy.evaluate("GPL-2.0-only WITH Foo-exception")[0], ALLOW)

    def test_with_whole_denied_overrides_allowed_base(self) -> None:
        policy = Policy(allowed=["GPL-2.0-only"], denied=["GPL-2.0-only WITH X"])
        self.assertEqual(policy.evaluate("GPL-2.0-only WITH X")[0], DENY)

    def test_reasons_cover_each_leaf(self) -> None:
        _, reasons = POLICY.evaluate("MIT AND Beerware")
        self.assertEqual(len(reasons), 2)

    def test_policy_rejects_bare_string_list(self) -> None:
        with self.assertRaises(TypeError):
            Policy(allowed="MIT")


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "WTFPL OR GPL-2.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())

    def test_failure_is_reported_per_component(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "AGPL-3.0-only"), Component("c", "MPL-2.0")],
            POLICY,
        )
        self.assertFalse(report.passed)
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["a"].decision, ALLOW)
        self.assertEqual(by_name["b"].decision, DENY)
        self.assertEqual(by_name["c"].decision, REVIEW)
        self.assertEqual([d.name for d in report.failures], ["b", "c"])
        self.assertTrue(by_name["b"].reason)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [Component("nolic", None), Component("ok", "MIT")], POLICY
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["nolic"].decision, DENY)
        self.assertIn("missing", by_name["nolic"].reason)
        self.assertEqual(by_name["ok"].decision, ALLOW)

    def test_blank_license_denied(self) -> None:
        report = evaluate_inventory([Component("blank", "   ")], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_malformed_license_denied_with_reason_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [Component("bad", "MIT AND"), Component("ok", "Apache-2.0")], POLICY
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["bad"].decision, DENY)
        self.assertIn("malformed", by_name["bad"].reason)
        self.assertEqual(by_name["ok"].decision, ALLOW)

    def test_unknown_operator_component_denied(self) -> None:
        report = evaluate_inventory([Component("bad", "MIT && WTFPL")], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("malformed", report.decisions[0].reason)

    def test_non_string_license_denied(self) -> None:
        report = evaluate_inventory([Component("odd", 42)], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
