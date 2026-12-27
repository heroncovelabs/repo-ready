import unittest

from repo_ready.license_gate_d27o9a_198 import (
    AndNode,
    LicenseExpressionError,
    LicenseNode,
    LicensePolicy,
    LicenseSyntaxError,
    OrNode,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    gate_passes,
    parse_expression,
    rank_expression,
)


def _only(*ids):
    return lambda lic, exc: lic in ids


class TestParser(unittest.TestCase):
    def test_single_license(self):
        self.assertEqual(parse_expression("MIT"), LicenseNode("MIT"))

    def test_or_and_precedence_and_binds_tighter(self):
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode(LicenseNode("MIT"), AndNode(LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))),
        )

    def test_and_or_precedence_with_parentheses(self):
        node = parse_expression("(MIT OR ISC) AND BSD-2-Clause")
        self.assertEqual(
            node,
            AndNode(OrNode(LicenseNode("MIT"), LicenseNode("ISC")), LicenseNode("BSD-2-Clause")),
        )

    def test_nested_parentheses(self):
        node = parse_expression("A OR (B AND (C OR D))")
        self.assertEqual(
            node,
            OrNode(
                LicenseNode("A"),
                AndNode(LicenseNode("B"), OrNode(LicenseNode("C"), LicenseNode("D"))),
            ),
        )

    def test_with_exception(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_with_binds_to_leaf_inside_and(self):
        node = parse_expression("MIT AND GPL-2.0-only WITH GCC-exception-3.1")
        self.assertEqual(
            node,
            AndNode(LicenseNode("MIT"), LicenseNode("GPL-2.0-only", "GCC-exception-3.1")),
        )

    def test_or_later_plus_suffix(self):
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseNode("GPL-2.0+"))

    def test_whitespace_is_flexible(self):
        self.assertEqual(parse_expression("  (MIT)OR(ISC)  "), OrNode(LicenseNode("MIT"), LicenseNode("ISC")))

    def test_operators_are_left_associative(self):
        self.assertEqual(
            parse_expression("A OR B OR C"),
            OrNode(OrNode(LicenseNode("A"), LicenseNode("B")), LicenseNode("C")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression(self):
        with self.assertRaises(LicenseSyntaxError):
            parse_expression("")
        with self.assertRaises(LicenseSyntaxError):
            parse_expression("   ")

    def test_non_string_rejected(self):
        with self.assertRaises(LicenseSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_dangling_operator(self):
        for text in ("MIT AND", "MIT OR", "AND MIT", "OR"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses(self):
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseSyntaxError):
                    parse_expression(text)

    def test_with_without_exception(self):
        with self.assertRaises(LicenseSyntaxError):
            parse_expression("GPL-2.0-only WITH")
        with self.assertRaises(LicenseSyntaxError):
            parse_expression("GPL-2.0-only WITH AND MIT")

    def test_with_after_parenthesised_expression_rejected(self):
        with self.assertRaises(LicenseSyntaxError):
            parse_expression("(MIT) WITH Classpath-exception-2.0")

    def test_chained_with_rejected(self):
        with self.assertRaises(LicenseSyntaxError):
            parse_expression("GPL-2.0-only WITH A-exception WITH B-exception")

    def test_invalid_characters(self):
        for text in ("MIT & ISC", "MIT || ISC", "MIT !", "MIT,ISC", "MIT/ISC"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseSyntaxError):
                    parse_expression(text)

    def test_invalid_identifier(self):
        for text in ("+", "-MIT", "MIT+-", "LicenseRef-"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseSyntaxError):
                    parse_expression(text)

    def test_errors_are_license_expression_errors(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT AND")


class TestUnknownOperators(unittest.TestCase):
    def test_unknown_word_operator(self):
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR ISC")

    def test_identifier_juxtaposition_is_unknown_operator(self):
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT ISC")

    def test_lowercase_operators_fail_closed(self):
        for text in ("MIT and ISC", "MIT or ISC", "GPL-2.0-only with X-exception"):
            with self.subTest(text=text):
                with self.assertRaises(UnknownOperatorError):
                    parse_expression(text)

    def test_unknown_operator_is_license_expression_error(self):
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))
        self.assertTrue(issubclass(LicenseSyntaxError, LicenseExpressionError))


class TestEvaluate(unittest.TestCase):
    def test_single_leaf(self):
        self.assertTrue(evaluate_expression("MIT", _only("MIT")))
        self.assertFalse(evaluate_expression("MIT", _only("ISC")))

    def test_and_requires_all(self):
        self.assertTrue(evaluate_expression("MIT AND ISC", _only("MIT", "ISC")))
        self.assertFalse(evaluate_expression("MIT AND ISC", _only("MIT")))

    def test_or_requires_any(self):
        self.assertTrue(evaluate_expression("MIT OR ISC", _only("ISC")))
        self.assertFalse(evaluate_expression("MIT OR ISC", _only()))

    def test_nested_precedence(self):
        # MIT OR (ISC AND BSD) : MIT alone satisfies it
        self.assertTrue(evaluate_expression("MIT OR ISC AND BSD", _only("MIT")))
        # ISC AND BSD binds first, so ISC alone does not satisfy it
        self.assertFalse(evaluate_expression("MIT OR ISC AND BSD", _only("ISC")))
        self.assertTrue(evaluate_expression("MIT OR ISC AND BSD", _only("ISC", "BSD")))

    def test_parentheses_override_precedence(self):
        self.assertFalse(evaluate_expression("(MIT OR ISC) AND BSD", _only("MIT")))
        self.assertTrue(evaluate_expression("(MIT OR ISC) AND BSD", _only("MIT", "BSD")))

    def test_predicate_receives_exception(self):
        seen = []

        def allowed(lic, exc):
            seen.append((lic, exc))
            return True

        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", allowed))
        self.assertEqual(seen, [("GPL-2.0-only", "Classpath-exception-2.0")])

    def test_malformed_raises(self):
        with self.assertRaises(LicenseSyntaxError):
            evaluate_expression("MIT AND", _only("MIT"))

    def test_rank_and_takes_max_or_takes_min(self):
        ranks = {"A": 0, "B": 2}
        rank = lambda leaf: ranks[leaf.identifier]
        self.assertEqual(rank_expression("A AND B", rank), 2)
        self.assertEqual(rank_expression("A OR B", rank), 0)
        self.assertEqual(rank_expression("(A OR B) AND A", rank), 0)


class TestPolicy(unittest.TestCase):
    def test_default_policy_allows_permissive(self):
        decisions = evaluate_inventory([{"name": "x", "version": "1", "license": "MIT"}], LicensePolicy())
        self.assertEqual(decisions[0].verdict, "allow")
        self.assertTrue(decisions[0].passed)
        self.assertTrue(gate_passes(decisions))

    def test_allowlist_pass_and_fail(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT", "ISC"}))
        decisions = evaluate_inventory(
            [
                {"name": "a", "license": "mit"},
                {"name": "b", "license": "BSD-3-Clause"},
            ],
            policy,
        )
        self.assertEqual([d.verdict for d in decisions], ["allow", "deny"])
        self.assertEqual([d.passed for d in decisions], [True, False])
        self.assertFalse(gate_passes(decisions))

    def test_allowlist_or_expression_passes_if_one_option_allowed(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT"}))
        (decision,) = evaluate_inventory([{"name": "a", "license": "BSD-3-Clause OR MIT"}], policy)
        self.assertTrue(decision.passed)

    def test_allowlist_and_expression_fails_if_one_option_disallowed(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT"}))
        (decision,) = evaluate_inventory([{"name": "a", "license": "MIT AND BSD-3-Clause"}], policy)
        self.assertEqual(decision.verdict, "deny")
        self.assertFalse(decision.passed)

    def test_denylist_blocks_even_with_allowlist(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT", "SSPL-1.0"}), denylist=frozenset({"SSPL-1.0"}))
        (decision,) = evaluate_inventory([{"name": "a", "license": "SSPL-1.0"}], policy)
        self.assertEqual(decision.verdict, "deny")

    def test_denylist_or_expression_passes_via_other_option(self):
        policy = LicensePolicy(denylist=frozenset({"SSPL-1.0"}))
        (decision,) = evaluate_inventory([{"name": "a", "license": "SSPL-1.0 OR MIT"}], policy)
        self.assertEqual(decision.verdict, "allow")

    def test_copyleft_review(self):
        for lic in ("GPL-2.0-only", "LGPL-3.0+", "AGPL-3.0-only", "MPL-2.0", "EPL-2.0"):
            with self.subTest(lic=lic):
                (decision,) = evaluate_inventory([{"name": "a", "license": lic}], LicensePolicy())
                self.assertEqual(decision.verdict, "review")
                self.assertFalse(decision.passed)

    def test_copyleft_review_disabled(self):
        policy = LicensePolicy(copyleft_review=False)
        (decision,) = evaluate_inventory([{"name": "a", "license": "GPL-3.0-only"}], policy)
        self.assertEqual(decision.verdict, "allow")

    def test_copyleft_or_permissive_passes(self):
        (decision,) = evaluate_inventory([{"name": "a", "license": "GPL-3.0-only OR MIT"}], LicensePolicy())
        self.assertEqual(decision.verdict, "allow")

    def test_copyleft_and_permissive_needs_review(self):
        (decision,) = evaluate_inventory([{"name": "a", "license": "GPL-3.0-only AND MIT"}], LicensePolicy())
        self.assertEqual(decision.verdict, "review")

    def test_missing_license_fails_closed(self):
        decisions = evaluate_inventory(
            [{"name": "a", "license": None}, {"name": "b"}, {"name": "c", "license": "  "}],
            LicensePolicy(),
        )
        self.assertTrue(all(d.verdict == "deny" and not d.passed for d in decisions))
        self.assertIsNone(decisions[0].license)

    def test_unknown_placeholder_licenses_denied(self):
        for lic in ("NOASSERTION", "NONE"):
            with self.subTest(lic=lic):
                (decision,) = evaluate_inventory([{"name": "a", "license": lic}], LicensePolicy())
                self.assertEqual(decision.verdict, "deny")

    def test_malformed_expression_in_inventory_raises(self):
        with self.assertRaises(LicenseSyntaxError):
            evaluate_inventory([{"name": "a", "license": "MIT AND"}], LicensePolicy())
        with self.assertRaises(UnknownOperatorError):
            evaluate_inventory([{"name": "a", "license": "MIT XOR ISC"}], LicensePolicy())

    def test_version_and_order_preserved(self):
        decisions = evaluate_inventory(
            [{"name": "z", "version": 2, "license": "MIT"}, {"name": "a", "license": "ISC"}],
            LicensePolicy(),
        )
        self.assertEqual([d.name for d in decisions], ["z", "a"])
        self.assertEqual(decisions[0].version, "2")
        self.assertIsNone(decisions[1].version)

    def test_empty_inventory_passes(self):
        self.assertEqual(evaluate_inventory([], LicensePolicy()), [])
        self.assertTrue(gate_passes([]))


if __name__ == "__main__":
    unittest.main()
