import unittest

from repo_ready.license_gate_m23_d04 import (
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Verdict,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            Conjunction((Disjunction((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (Apache-2.0 OR GPL-3.0-only)) OR SSPL-1.0)")
        self.assertEqual(str(node), "(MIT AND (Apache-2.0 OR GPL-3.0-only)) OR SSPL-1.0")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        node = parse_expression("LicenseRef-Internal AND GPL-2.0+")
        self.assertEqual(node, Conjunction((License("LicenseRef-Internal"), License("GPL-2.0+"))))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assertRejected("")
        self.assertRejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0")
        self.assertRejected("MIT OR Apache-2.0)")
        self.assertRejected("()")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND")
        self.assertRejected("OR MIT")
        self.assertRejected("MIT AND OR Apache-2.0")
        self.assertRejected("GPL-2.0-only WITH")

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0")
        self.assertRejected("MIT and Apache-2.0")
        self.assertRejected("MIT / Apache-2.0")
        self.assertRejected("MIT Apache-2.0")

    def test_with_requires_plain_license_and_exception(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")
        self.assertRejected("GPL-2.0-only WITH Classpath-exception-2.0+")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(caught.exception.position, 4)
        self.assertIn("unknown operator 'XOR'", str(caught.exception))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_leaf_classification(self) -> None:
        self.assertIs(evaluate_expression("MIT", POLICY).verdict, Verdict.ALLOW)
        self.assertIs(evaluate_expression("GPL-3.0-only", POLICY).verdict, Verdict.REVIEW)
        self.assertIs(evaluate_expression("SSPL-1.0", POLICY).verdict, Verdict.DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        decision = evaluate_expression("WTFPL", POLICY)
        self.assertIs(decision.verdict, Verdict.DENY)
        self.assertEqual(decision.reasons, ("WTFPL: not on allowlist",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertIs(evaluate_expression("mit", POLICY).verdict, Verdict.ALLOW)

    def test_or_picks_best_option(self) -> None:
        decision = evaluate_expression("SSPL-1.0 OR MIT", POLICY)
        self.assertIs(decision.verdict, Verdict.ALLOW)
        self.assertEqual(decision.reasons, ("MIT: allowlisted",))

    def test_and_imposes_worst_option(self) -> None:
        decision = evaluate_expression("MIT AND GPL-3.0-only AND LGPL-2.1-only", POLICY)
        self.assertIs(decision.verdict, Verdict.REVIEW)
        self.assertEqual(
            decision.reasons,
            ("GPL-3.0-only: copyleft, requires review", "LGPL-2.1-only: copyleft, requires review"),
        )

    def test_precedence_changes_outcome(self) -> None:
        # MIT OR (SSPL AND Apache) -> MIT is allowed.
        self.assertIs(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).verdict, Verdict.ALLOW)
        # (MIT OR SSPL) AND AGPL -> AGPL is denied.
        self.assertIs(evaluate_expression("(MIT OR SSPL-1.0) AND AGPL-3.0-only", POLICY).verdict, Verdict.DENY)

    def test_nested_expression(self) -> None:
        expression = "(SSPL-1.0 OR (GPL-3.0-only AND (MIT OR AGPL-3.0-only))) AND Apache-2.0"
        self.assertIs(evaluate_expression(expression, POLICY).verdict, Verdict.REVIEW)

    def test_with_exception_matches_full_term_first(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(decision.verdict, Verdict.ALLOW)
        self.assertEqual(decision.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: allowlisted",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY)
        self.assertIs(decision.verdict, Verdict.REVIEW)
        self.assertEqual(decision.reasons, ("GPL-2.0-only: copyleft, requires review",))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertIs(evaluate_expression("MIT", policy).verdict, Verdict.DENY)

    def test_accepts_parsed_tree(self) -> None:
        node = parse_expression("MIT OR GPL-3.0-only")
        self.assertIs(evaluate_expression(node, POLICY).verdict, Verdict.ALLOW)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([decision.verdict for decision in report.decisions], [Verdict.ALLOW, Verdict.ALLOW])
        self.assertEqual(report.decisions[0].version, "2.32.0")

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "copyleft", "version": "2.0", "license": "GPL-3.0-only"},
                {"name": "banned", "version": "3.0", "license": "SSPL-1.0 AND MIT"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(decision.name, decision.verdict) for decision in report.decisions],
            [("ok", Verdict.ALLOW), ("copyleft", Verdict.REVIEW), ("banned", Verdict.DENY)],
        )
        self.assertEqual([decision.name for decision in report.by_verdict(Verdict.DENY)], ["banned"])
        self.assertEqual(report.decisions[2].reasons, ("SSPL-1.0: denylisted",))

    def test_review_alone_blocks_gate(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertIs(report.decisions[0].verdict, Verdict.REVIEW)

    def test_malformed_or_missing_license_is_denied(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
                {"name": "blank", "license": "  "},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([decision.verdict for decision in report.decisions], [Verdict.DENY] * 3)
        self.assertIn("malformed expression", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].reasons, ("no license expression declared",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
