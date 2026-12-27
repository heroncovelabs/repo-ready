import unittest

from repo_ready.license_gate_d27n2_060 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    Component,
    LicenseNode,
    OrNode,
    Policy,
    SPDXSyntaxError,
    UnknownOperatorError,
    WithNode,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = Policy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"}),
    denied=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_license_is_leaf(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseNode("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C  ==  A OR (B AND C)
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.left, LicenseNode("MIT"))
        self.assertIsInstance(node.right, AndNode)

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, AndNode)
        self.assertIsInstance(node.left, OrNode)

    def test_nested_and_or_precedence_evaluates(self) -> None:
        # MIT OR (GPL-2.0-only AND Apache-2.0): allow via MIT.
        self.assertEqual(
            evaluate_expression("MIT OR (GPL-2.0-only AND Apache-2.0)", POLICY).decision,
            ALLOW,
        )
        # (MIT OR GPL-2.0-only) AND GPL-2.0-only: deny via the right side.
        self.assertEqual(
            evaluate_expression("(MIT OR GPL-2.0-only) AND GPL-2.0-only", POLICY).decision,
            DENY,
        )

    def test_with_binds_to_single_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(
            node.left, WithNode("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_operators_are_case_insensitive_and_whitespace_free_parens(self) -> None:
        self.assertEqual(
            parse_expression("(MIT or Apache-2.0)and BSD-3-Clause"),
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
        )

    def test_or_later_suffix_is_part_of_id(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseNode("GPL-2.0+"))


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, expression: str) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(expression)

    def test_empty_expression(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0")
        self.assertSyntaxError("MIT OR Apache-2.0)")

    def test_dangling_operator(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")
        self.assertSyntaxError("MIT OR OR Apache-2.0")

    def test_empty_parentheses(self) -> None:
        self.assertSyntaxError("()")
        self.assertSyntaxError("MIT AND ()")

    def test_with_without_exception(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND MIT")

    def test_with_applied_to_compound_is_rejected(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_invalid_character(self) -> None:
        self.assertSyntaxError("MIT/Apache-2.0")
        self.assertSyntaxError("MIT,Apache-2.0")

    def test_non_string_expression(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_deep_nesting_fails_closed(self) -> None:
        expression = "(" * 200 + "MIT" + ")" * 200
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(expression)

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_unknown_operator_error_is_a_syntax_error(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, SPDXSyntaxError))

    def test_unknown_operator_after_parenthesis_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("(MIT AND Apache-2.0) NOT BSD-3-Clause")


class TestWithExceptions(unittest.TestCase):
    def test_whole_with_term_listed_allows_although_base_denied(self) -> None:
        policy = Policy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        verdict = evaluate_expression(
            "GPL-2.0-only WITH Classpath-exception-2.0", policy
        )
        self.assertEqual(verdict.decision, ALLOW)

    def test_whole_with_lookup_is_case_insensitive(self) -> None:
        policy = Policy(allowed=frozenset({"gpl-2.0-only with classpath-exception-2.0"}))
        self.assertEqual(
            evaluate_expression(
                "GPL-2.0-only WITH Classpath-exception-2.0", policy
            ).decision,
            ALLOW,
        )

    def test_unlisted_with_term_falls_back_to_license_alone(self) -> None:
        # Only the base id is listed, so it decides even though a WITH is present.
        self.assertEqual(
            evaluate_expression(
                "GPL-2.0-only WITH Classpath-exception-2.0", POLICY
            ).decision,
            DENY,
        )
        policy = Policy(review=frozenset({"LGPL-2.1-only"}))
        self.assertEqual(
            evaluate_expression(
                "LGPL-2.1-only WITH Some-exception", policy
            ).decision,
            REVIEW,
        )

    def test_whole_with_term_on_denylist_denies(self) -> None:
        policy = Policy(
            allowed=frozenset({"GPL-2.0-only"}),
            denied=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
        )
        self.assertEqual(
            evaluate_expression(
                "GPL-2.0-only WITH Classpath-exception-2.0", policy
            ).decision,
            DENY,
        )


class TestCombination(unittest.TestCase):
    def test_or_takes_best_of_denied_unknown_and_allowed(self) -> None:
        # The worked example from the policy: one half forbidden, one unknown.
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR Mystery-1.0", POLICY).decision,
            DENY,
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision,
            ALLOW,
        )

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT AND WTFPL", POLICY).decision, ALLOW)

    def test_or_takes_best_part(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0 OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0 OR AGPL-3.0-only", POLICY).decision, REVIEW)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = Policy(
            allowed=frozenset({"X-1.0"}),
            denied=frozenset({"X-1.0"}),
            review=frozenset({"X-1.0"}),
        )
        self.assertEqual(evaluate_expression("X-1.0", policy).decision, DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("Unknown-1.0", POLICY).decision, DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).decision, DENY)

    def test_reasons_name_each_leaf(self) -> None:
        verdict = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(len(verdict.reasons), 2)
        self.assertIn("MPL-2.0", verdict.reasons[1])


class TestPolicyEvaluation(unittest.TestCase):
    def test_component_passing_policy(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-2.0-only")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "AGPL-3.0-only")], POLICY
        )
        self.assertFalse(report.passed)
        denied = report.by_decision(DENY)
        self.assertEqual([d.name for d in denied], ["b"])

    def test_review_component_fails_gate(self) -> None:
        report = evaluate_inventory([Component("c", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)

    def test_missing_license_denied_and_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                Component("none", None),
                Component("blank", "   "),
                Component("num", 42),
                Component("ok", "MIT"),
                Component("bad", "MIT AND"),
            ],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["none"].decision, DENY)
        self.assertEqual(by_name["none"].reason, "missing license")
        self.assertEqual(by_name["blank"].decision, DENY)
        self.assertEqual(by_name["num"].decision, DENY)
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertEqual(by_name["bad"].decision, DENY)
        self.assertIn("malformed", by_name["bad"].reason)
        self.assertFalse(report.passed)

    def test_unknown_operator_component_denied_with_reason(self) -> None:
        decision = evaluate_component(
            {"name": "weird", "license": "MIT XOR Apache-2.0"}, POLICY
        )
        self.assertEqual(decision.decision, DENY)
        self.assertIn("unknown operator", decision.reason)

    def test_mapping_components_are_accepted(self) -> None:
        report = evaluate_inventory(
            [{"name": "m", "license": "BSD-3-Clause"}], POLICY
        )
        self.assertTrue(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
