import unittest

from repo_ready.license_gate_d27o9b_073 import (
    AndNode,
    Component,
    Decision,
    LicensePolicy,
    LicenseRef,
    OrNode,
    SpdxSyntaxError,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_single_identifier(self):
        self.assertEqual(parse("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self):
        node = parse("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode((LicenseRef("MIT"), AndNode((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self):
        node = parse("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndNode((OrNode((LicenseRef("MIT"), LicenseRef("Apache-2.0"))), LicenseRef("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self):
        node = parse("MIT OR ((Apache-2.0 AND (BSD-3-Clause OR ISC)))")
        self.assertEqual(
            node,
            OrNode((
                LicenseRef("MIT"),
                AndNode((
                    LicenseRef("Apache-2.0"),
                    OrNode((LicenseRef("BSD-3-Clause"), LicenseRef("ISC"))),
                )),
            )),
        )

    def test_with_exception_binds_to_license(self):
        node = parse("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrNode((LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"), LicenseRef("MIT"))),
        )

    def test_with_exception_inside_and(self):
        node = parse("MIT AND GPL-2.0-only WITH GCC-exception-3.1")
        self.assertEqual(
            node,
            AndNode((LicenseRef("MIT"), LicenseRef("GPL-2.0-only", "GCC-exception-3.1"))),
        )

    def test_or_later_suffix_and_operator_case(self):
        self.assertEqual(parse("gpl-2.0+ or mit"), OrNode((LicenseRef("gpl-2.0+"), LicenseRef("mit"))))

    def test_syntax_error_empty(self):
        with self.assertRaises(SpdxSyntaxError):
            parse("   ")

    def test_syntax_error_dangling_operator(self):
        for text in ("MIT OR", "AND MIT", "MIT AND"):
            with self.subTest(text=text), self.assertRaises(SpdxSyntaxError):
                parse(text)

    def test_syntax_error_unbalanced_parentheses(self):
        for text in ("(MIT OR ISC", "MIT OR ISC)", "()", "((MIT)"):
            with self.subTest(text=text), self.assertRaises(SpdxSyntaxError):
                parse(text)

    def test_syntax_error_with_without_exception(self):
        for text in ("MIT WITH", "MIT WITH OR ISC", "MIT WITH (ISC)"):
            with self.subTest(text=text), self.assertRaises(SpdxSyntaxError):
                parse(text)

    def test_syntax_error_with_on_parenthesised_or_double_with(self):
        for text in ("(MIT OR ISC) WITH Classpath-exception-2.0", "MIT WITH A-exc WITH B-exc"):
            with self.subTest(text=text), self.assertRaises(SpdxSyntaxError):
                parse(text)

    def test_unknown_operator_is_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError):
            parse("MIT XOR ISC")
        self.assertTrue(issubclass(UnknownOperatorError, SpdxSyntaxError))

    def test_invalid_characters_rejected(self):
        for text in ("MIT; ISC", "MIT,ISC", "+MIT", "MIT+ +"):
            with self.subTest(text=text), self.assertRaises(SpdxSyntaxError):
                parse(text)

    def test_non_string_rejected(self):
        with self.assertRaises(SpdxSyntaxError):
            parse(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_unlisted_license_is_denied(self):
        decision, _ = evaluate_expression("Unknown-1.0", POLICY)
        self.assertIs(decision, Decision.DENY)

    def test_or_takes_best_of_parts(self):
        decision, _ = evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY)
        self.assertIs(decision, Decision.DENY)
        decision, _ = evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        decision, _ = evaluate_expression("MIT OR AGPL-3.0-only", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        decision, _ = evaluate_expression("LGPL-2.1-only OR AGPL-3.0-only", POLICY)
        self.assertIs(decision, Decision.REVIEW)

    def test_and_takes_worst_of_parts(self):
        decision, _ = evaluate_expression("MIT AND LGPL-2.1-only", POLICY)
        self.assertIs(decision, Decision.REVIEW)
        decision, _ = evaluate_expression("MIT AND Unknown-1.0", POLICY)
        self.assertIs(decision, Decision.DENY)
        decision, _ = evaluate_expression("MIT AND WTFPL", POLICY)
        self.assertIs(decision, Decision.ALLOW)

    def test_nested_precedence_decision(self):
        # OR binds looser than AND: MIT OR (AGPL AND WTFPL) -> allow
        decision, _ = evaluate_expression("MIT OR AGPL-3.0-only AND WTFPL", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        decision, _ = evaluate_expression("(MIT OR AGPL-3.0-only) AND WTFPL", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        decision, _ = evaluate_expression("(AGPL-3.0-only OR Unknown-1.0) AND MIT", POLICY)
        self.assertIs(decision, Decision.DENY)

    def test_denylist_wins_over_other_lists(self):
        policy = LicensePolicy(allowed={"X-1.0"}, denied={"X-1.0"}, review={"X-1.0"})
        decision, leaves = evaluate_expression("X-1.0", policy)
        self.assertIs(decision, Decision.DENY)
        self.assertEqual(leaves[0].source, "denylist")

    def test_with_exception_whole_lookup_overrides_base(self):
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        decision, leaves = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)
        self.assertIs(decision, Decision.ALLOW)
        self.assertEqual(leaves[0].source, "allowlist")
        decision, _ = evaluate_expression("GPL-2.0-only", policy)
        self.assertIs(decision, Decision.DENY)

    def test_with_exception_falls_back_to_license_alone(self):
        decision, leaves = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertIs(decision, Decision.DENY)
        self.assertEqual(leaves[0].source, "denylist")

    def test_ids_match_case_insensitively(self):
        decision, _ = evaluate_expression("mit or agpl-3.0-ONLY", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        policy = LicensePolicy(allowed={"gpl-2.0-only with classpath-EXCEPTION-2.0"})
        decision, _ = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)
        self.assertIs(decision, Decision.ALLOW)

    def test_syntax_error_propagates_from_evaluate(self):
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT OR", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self):
        report = evaluate_inventory(
            [Component("a", "MIT"), {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())
        self.assertEqual([d.decision for d in report.decisions], [Decision.ALLOW, Decision.ALLOW])

    def test_denied_component_fails_gate(self):
        report = evaluate_inventory([Component("a", "MIT"), Component("gpl", "AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.failures], ["gpl"])
        self.assertEqual(report.failures[0].decision, Decision.DENY)
        self.assertIn("denylist", report.failures[0].reason)

    def test_review_component_fails_gate_with_review_decision(self):
        report = evaluate_inventory([Component("lgpl", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, Decision.REVIEW)
        self.assertIn("copyleft-review", report.decisions[0].reason)

    def test_missing_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [Component("none", None), Component("blank", "   "), Component("ok", "MIT")], POLICY
        )
        self.assertEqual([d.decision for d in report.decisions], [Decision.DENY, Decision.DENY, Decision.ALLOW])
        self.assertEqual(report.decisions[0].reason, "missing license")
        self.assertFalse(report.passed)

    def test_malformed_license_denied_with_reason_others_still_judged(self):
        report = evaluate_inventory(
            [Component("bad", "MIT OR"), Component("xor", "MIT XOR ISC"), Component("ok", "MIT")], POLICY
        )
        self.assertEqual([d.decision for d in report.decisions], [Decision.DENY, Decision.DENY, Decision.ALLOW])
        self.assertTrue(report.decisions[0].reason.startswith("malformed license"))
        self.assertIn("unknown operator", report.decisions[1].reason)
        self.assertEqual(report.decisions[2].reason, "MIT: allow (allowlist)")

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
