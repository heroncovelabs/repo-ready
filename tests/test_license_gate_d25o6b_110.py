import unittest

from repo_ready.license_gate_d25o6b_110 import (
    AndExpr,
    LicenseId,
    LicensePolicy,
    OrExpr,
    SPDXSyntaxError,
    Verdict,
    WithException,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"GPL-2.0-only", "AGPL-3.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


def verdict(expression: str, policy: LicensePolicy = POLICY) -> Verdict:
    return evaluate_expression(expression, policy).verdict


class ParserTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only")
        self.assertEqual(
            node,
            OrExpr((
                LicenseId("MIT"),
                AndExpr((LicenseId("Apache-2.0"), LicenseId("GPL-2.0-only"))),
            )),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND GPL-2.0-only")
        self.assertEqual(
            node,
            AndExpr((
                OrExpr((LicenseId("MIT"), LicenseId("Apache-2.0"))),
                LicenseId("GPL-2.0-only"),
            )),
        )

    def test_nested_and_or_precedence_in_evaluation(self) -> None:
        # Correct: MIT OR (Apache AND GPL-deny) -> MIT is review, so review.
        # A left-to-right reading (MIT OR Apache) AND GPL would give deny.
        policy = LicensePolicy(allowed={"Apache-2.0"}, denied={"GPL-2.0-only"}, review={"MIT"})
        self.assertIs(verdict("MIT OR Apache-2.0 AND GPL-2.0-only", policy), Verdict.REVIEW)
        self.assertIs(verdict("(MIT OR Apache-2.0) AND GPL-2.0-only", policy), Verdict.DENY)

    def test_deeply_nested_parentheses_evaluate(self) -> None:
        expr = "((MIT OR (GPL-2.0-only AND Apache-2.0)) AND (Apache-2.0 OR MIT))"
        self.assertIs(verdict(expr), Verdict.ALLOW)

    def test_with_binds_to_single_license_inside_and(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            AndExpr((
                WithException("GPL-2.0-only", "Classpath-exception-2.0"),
                LicenseId("MIT"),
            )),
        )

    def test_with_exception_allows_whole_term_despite_denied_base(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(decision.verdict, Verdict.ALLOW)
        self.assertEqual(decision.leaves[0].term, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_with_term_falls_back_to_base_license_when_whole_unlisted(self) -> None:
        # Whole term not listed -> base GPL-2.0-only is denied.
        self.assertIs(verdict("GPL-2.0-only WITH Bison-exception-2.2"), Verdict.DENY)
        # Whole term not listed -> base LGPL-2.1-only needs review.
        self.assertIs(verdict("LGPL-2.1-only WITH Bison-exception-2.2"), Verdict.REVIEW)

    def test_with_term_denied_whole_wins_over_allowed_base(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT WITH Bad-exception"})
        self.assertIs(verdict("MIT WITH Bad-exception", policy), Verdict.DENY)

    def test_with_exception_must_be_an_identifier(self) -> None:
        for text in ("MIT WITH", "MIT WITH AND Apache-2.0", "MIT WITH (Apache-2.0)"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_expression(text)

    def test_chained_with_is_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT WITH A-exception WITH B-exception")

    def test_with_after_parenthesised_group_is_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")


class SyntaxErrorTests(unittest.TestCase):
    def test_empty_expression_is_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_expression(text)

    def test_unbalanced_parentheses_are_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR Apache-2.0)", "()"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_expression(text)

    def test_dangling_operators_are_rejected(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT AND OR Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_expression(text)

    def test_missing_operator_between_ids_is_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT Apache-2.0")

    def test_unknown_operator_fails_closed(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT || Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_expression(text)

    def test_lowercase_operator_is_not_an_operator(self) -> None:
        # "or" is parsed as an identifier, so the expression is malformed.
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT or Apache-2.0")

    def test_stray_characters_are_rejected(self) -> None:
        for text in ("MIT/Apache-2.0", "MIT;", "'MIT'", "MIT,Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(SPDXSyntaxError):
                parse_expression(text)

    def test_non_string_expression_is_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_is_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(" * 200 + "MIT" + ")" * 200)

    def test_syntax_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SPDXSyntaxError, ValueError))


class PolicyEvaluationTests(unittest.TestCase):
    def test_allowlisted_license_passes(self) -> None:
        self.assertIs(verdict("MIT"), Verdict.ALLOW)

    def test_denylisted_license_fails(self) -> None:
        self.assertIs(verdict("AGPL-3.0-only"), Verdict.DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertIs(verdict("MPL-2.0"), Verdict.REVIEW)

    def test_unlisted_license_is_denied_fail_closed(self) -> None:
        decision = evaluate_expression("WTFPL", POLICY)
        self.assertIs(decision.verdict, Verdict.DENY)
        self.assertIn("on no policy list", decision.leaves[0].reason)

    def test_denylist_wins_when_several_lists_name_a_license(self) -> None:
        policy = LicensePolicy(allowed={"X-1.0"}, denied={"X-1.0"}, review={"X-1.0"})
        self.assertIs(verdict("X-1.0", policy), Verdict.DENY)

    def test_or_takes_best_verdict(self) -> None:
        self.assertIs(verdict("AGPL-3.0-only OR MIT"), Verdict.ALLOW)
        self.assertIs(verdict("AGPL-3.0-only OR MPL-2.0"), Verdict.REVIEW)

    def test_and_takes_worst_verdict(self) -> None:
        self.assertIs(verdict("MIT AND MPL-2.0"), Verdict.REVIEW)
        self.assertIs(verdict("MIT AND AGPL-3.0-only"), Verdict.DENY)

    def test_one_forbidden_and_one_unknown_or_is_denied(self) -> None:
        self.assertIs(verdict("AGPL-3.0-only OR WTFPL"), Verdict.DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertIs(verdict("mit"), Verdict.ALLOW)
        self.assertIs(verdict("agpl-3.0-ONLY"), Verdict.DENY)
        self.assertIs(verdict("gpl-2.0-only WITH classpath-EXCEPTION-2.0"), Verdict.ALLOW)

    def test_leaf_decisions_are_reported_per_term(self) -> None:
        decision = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual([leaf.term for leaf in decision.leaves], ["MIT", "AGPL-3.0-only"])
        self.assertEqual(
            [leaf.verdict for leaf in decision.leaves], [Verdict.ALLOW, Verdict.DENY]
        )

    def test_inventory_judges_each_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0-only"},
                {"name": "c", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.verdict for d in report.decisions],
                         [Verdict.ALLOW, Verdict.DENY, Verdict.REVIEW])
        self.assertEqual([d.name for d in report.denied], ["b"])
        self.assertEqual([d.name for d in report.review], ["c"])
        self.assertFalse(report.passed)

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())

    def test_review_component_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "c", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)

    def test_inventory_with_missing_license_denies_and_continues(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "no-license"},
                {"name": "blank", "license": "   "},
                {"name": "none", "license": None},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual([d.verdict for d in report.decisions],
                         [Verdict.DENY, Verdict.DENY, Verdict.DENY, Verdict.ALLOW])
        self.assertEqual(report.decisions[0].reasons, ("missing license",))

    def test_inventory_with_malformed_license_denies_and_continues(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT AND (Apache-2.0"},
                {"name": "unknown-op", "license": "MIT XOR Apache-2.0"},
                {"name": "ok", "license": "Apache-2.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.verdict for d in report.decisions],
                         [Verdict.DENY, Verdict.DENY, Verdict.ALLOW])
        self.assertTrue(report.decisions[0].reasons[0].startswith("malformed license expression"))

    def test_inventory_with_non_mapping_component_is_denied(self) -> None:
        report = evaluate_inventory(["MIT", {"name": "ok", "license": "MIT"}], POLICY)
        self.assertIs(report.decisions[0].verdict, Verdict.DENY)
        self.assertIs(report.decisions[1].verdict, Verdict.ALLOW)

    def test_policy_lists_reject_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowed="MIT")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
