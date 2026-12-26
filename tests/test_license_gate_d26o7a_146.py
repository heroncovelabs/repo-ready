import unittest

from repo_ready.license_gate_d26o7a_146 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseExpressionError,
    LicensePolicy,
    LicenseRef,
    OrNode,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class ParserTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode(LicenseRef("MIT"), AndNode(LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self):
        node = parse("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertEqual(
            node,
            AndNode(
                OrNode(LicenseRef("MIT"), LicenseRef("Apache-2.0")),
                OrNode(LicenseRef("BSD-3-Clause"), LicenseRef("ISC")),
            ),
        )

    def test_deeply_nested_groups(self):
        node = parse("((MIT AND (ISC OR BSD-2-Clause)) OR Apache-2.0)")
        self.assertEqual(
            node,
            OrNode(
                AndNode(LicenseRef("MIT"), OrNode(LicenseRef("ISC"), LicenseRef("BSD-2-Clause"))),
                LicenseRef("Apache-2.0"),
            ),
        )

    def test_and_is_left_associative_chain(self):
        node = parse("MIT AND ISC AND BSD-2-Clause")
        self.assertEqual(
            node,
            AndNode(AndNode(LicenseRef("MIT"), LicenseRef("ISC")), LicenseRef("BSD-2-Clause")),
        )

    def test_with_exception_binds_to_its_license(self):
        node = parse("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrNode(LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"), LicenseRef("MIT")),
        )

    def test_with_exception_inside_and(self):
        node = parse("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node,
            AndNode(LicenseRef("MIT"), LicenseRef("GPL-2.0-only", "Classpath-exception-2.0")),
        )

    def test_operators_and_ids_are_case_insensitive(self):
        self.assertIsInstance(parse("mit or apache-2.0"), OrNode)
        policy = LicensePolicy(allowed={"gpl-2.0-only WITH classpath-exception-2.0"})
        self.assertIs(evaluate_expression("mit or apache-2.0", POLICY)[0], ALLOW)
        self.assertIs(
            evaluate_expression("gpl-2.0-only with CLASSPATH-exception-2.0", policy)[0], ALLOW
        )

    def test_or_later_suffix_is_part_of_id(self):
        self.assertEqual(parse("GPL-2.0+"), LicenseRef("GPL-2.0+"))

    def test_syntax_error_empty(self):
        for text in ("", "   "):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse(text)

    def test_syntax_error_dangling_operator(self):
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT WITH"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse(text)

    def test_syntax_error_unbalanced_parentheses(self):
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "(MIT OR ISC))", "()"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse(text)

    def test_syntax_error_with_needs_simple_exception(self):
        for text in ("MIT WITH", "MIT WITH (ISC)", "(MIT) WITH ISC"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse(text)

    def test_syntax_error_two_licenses_without_operator(self):
        for text in ("MIT Apache-2.0", "(MIT) Apache-2.0", "MIT (ISC)"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse(text)

    def test_unknown_operator_is_dedicated_error(self):
        for text in ("MIT XOR Apache-2.0", "MIT & ISC", "MIT AND/OR ISC", "MIT || ISC", "MIT NOT ISC"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse(text)
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse("MIT XOR Apache-2.0")

    def test_invalid_identifier_characters(self):
        for text in ("MIT;", "MIT,ISC", "'MIT'", "-MIT"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse(text)

    def test_non_string_expression_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            parse(None)  # type: ignore[arg-type]


class EvaluationTests(unittest.TestCase):
    def test_or_takes_best_of_parts(self):
        decision, _ = evaluate_expression("GPL-2.0-only OR MIT", POLICY)
        self.assertIs(decision, ALLOW)

    def test_or_with_forbidden_and_unknown_is_denied(self):
        # Regression: must not pass with one half forbidden and the other unknown.
        decision, _ = evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY)
        self.assertIs(decision, DENY)
        decision, _ = evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY)
        self.assertIs(decision, ALLOW)

    def test_and_takes_worst_of_parts(self):
        decision, _ = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertIs(decision, REVIEW)
        decision, _ = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertIs(decision, DENY)

    def test_nested_precedence_decision(self):
        # MIT OR (GPL AND MIT): OR takes ALLOW from MIT even though the AND is denied.
        decision, _ = evaluate_expression("MIT OR GPL-2.0-only AND MIT", POLICY)
        self.assertIs(decision, ALLOW)
        # (MIT OR GPL) AND MPL: AND takes the review from MPL.
        decision, _ = evaluate_expression("(MIT OR GPL-2.0-only) AND MPL-2.0", POLICY)
        self.assertIs(decision, REVIEW)

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        decision, _ = evaluate_expression("MIT", policy)
        self.assertIs(decision, DENY)

    def test_denylist_wins_over_review(self):
        policy = LicensePolicy(review={"MPL-2.0"}, denied={"MPL-2.0"})
        decision, _ = evaluate_expression("MPL-2.0", policy)
        self.assertIs(decision, DENY)

    def test_unknown_license_is_denied(self):
        decision, leaves = evaluate_expression("Totally-Made-Up-1.0", POLICY)
        self.assertIs(decision, DENY)
        self.assertEqual(leaves[0].source, "not on any policy list")

    def test_case_insensitive_matching(self):
        decision, _ = evaluate_expression("mit", POLICY)
        self.assertIs(decision, ALLOW)
        decision, _ = evaluate_expression("agpl-3.0-ONLY", POLICY)
        self.assertIs(decision, DENY)

    def test_with_exception_whole_entry_wins(self):
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        decision, leaves = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)
        self.assertIs(decision, ALLOW)
        self.assertEqual(leaves[0].source, "allowlist")
        # Without the exception, the license alone decides.
        decision, _ = evaluate_expression("GPL-2.0-only", policy)
        self.assertIs(decision, DENY)

    def test_with_exception_falls_back_to_license_alone(self):
        policy = LicensePolicy(allowed={"GPL-2.0-only"})
        decision, leaves = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)
        self.assertIs(decision, ALLOW)
        self.assertEqual(leaves[0].source, "allowlist")

    def test_with_exception_unknown_whole_and_base_is_denied(self):
        decision, _ = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(decision, DENY)

    def test_with_exception_whole_entry_denied_overrides_base_allowed(self):
        policy = LicensePolicy(allowed={"GPL-2.0-only"}, denied={"GPL-2.0-only WITH Classpath-exception-2.0"})
        decision, _ = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)
        self.assertIs(decision, DENY)

    def test_malformed_expression_raises_from_evaluator(self):
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT XOR ISC", POLICY)


class ComponentPolicyTests(unittest.TestCase):
    def test_component_pass_and_fail(self):
        ok = evaluate_component({"name": "a", "version": "1", "license": "MIT"}, POLICY)
        bad = evaluate_component({"name": "b", "version": "2", "license": "AGPL-3.0-only"}, POLICY)
        self.assertTrue(ok.passed)
        self.assertFalse(bad.passed)
        self.assertIs(bad.decision, DENY)
        self.assertEqual(bad.reasons, ("AGPL-3.0-only: deny (denylist)",))

    def test_missing_license_denied_with_reason(self):
        for record in ({"name": "x"}, {"name": "x", "license": None}, {"name": "x", "license": "   "}):
            with self.subTest(record=record):
                result = evaluate_component(record, POLICY)
                self.assertIs(result.decision, DENY)
                self.assertIn("missing license", result.reasons[0])

    def test_non_string_license_denied_with_reason(self):
        result = evaluate_component({"name": "x", "license": ["MIT"]}, POLICY)
        self.assertIs(result.decision, DENY)
        self.assertIn("malformed license", result.reasons[0])

    def test_malformed_license_denied_without_raising(self):
        result = evaluate_component({"name": "x", "license": "MIT XOR ISC"}, POLICY)
        self.assertIs(result.decision, DENY)
        self.assertIn("unknown operator", result.reasons[0])

    def test_inventory_judges_all_components_despite_bad_ones(self):
        inventory = [
            {"name": "good", "version": "1.0", "license": "MIT"},
            {"name": "broken", "version": "1.0", "license": "MIT XOR ISC"},
            {"name": "missing", "version": "1.0"},
            {"name": "copyleft", "version": "2.0", "license": "MPL-2.0"},
            {"name": "forbidden", "version": "3.0", "license": "GPL-2.0-only"},
        ]
        report = evaluate_inventory(inventory, POLICY)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {"good": ALLOW, "broken": DENY, "missing": DENY, "copyleft": REVIEW, "forbidden": DENY},
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.violations], ["broken", "missing", "copyleft", "forbidden"])
        self.assertEqual(report.counts(), {"allow": 1, "review": 1, "deny": 3})

    def test_inventory_passes_when_all_allowed(self):
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT OR GPL-2.0-only"},
                {"name": "b", "version": "1", "license": "(BSD-3-Clause AND Apache-2.0) OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.violations, ())

    def test_inventory_fails_on_review_item(self):
        report = evaluate_inventory([{"name": "a", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertIs(report.decisions[0].decision, REVIEW)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_leaf_reasons_list_each_license(self):
        result = evaluate_component({"name": "x", "license": "MIT AND MPL-2.0"}, POLICY)
        self.assertEqual(
            result.reasons,
            ("MIT: allow (allowlist)", "MPL-2.0: review (copyleft review list)"),
        )
        self.assertIs(result.decision, REVIEW)


class PolicyTests(unittest.TestCase):
    def test_policy_ids_normalised_case_insensitively(self):
        policy = LicensePolicy(allowed={"mit"}, denied={"GPL-2.0-ONLY"})
        self.assertIs(evaluate_expression("MIT", policy)[0], ALLOW)
        self.assertIs(evaluate_expression("gpl-2.0-only", policy)[0], DENY)

    def test_policy_rejects_blank_ids(self):
        with self.assertRaises(ValueError):
            LicensePolicy(allowed={""})


if __name__ == "__main__":
    unittest.main()
