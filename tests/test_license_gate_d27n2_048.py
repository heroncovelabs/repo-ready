import unittest

from repo_ready.license_gate_d27n2_048 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SPDXExpressionError,
    SPDXUnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse,
)


def policy(allowed=(), denied=(), review=()):
    return LicensePolicy.from_lists(allowed=allowed, denied=denied, review=review)


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse("MIT OR Apache-2.0 AND GPL-2.0-only")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("GPL-2.0-only"))))),
        )

    def test_parentheses_override_precedence(self):
        node = parse("(MIT OR Apache-2.0) AND (GPL-2.0-only OR BSD-3-Clause)")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("GPL-2.0-only"), License("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_and_inside_or_inside_and(self):
        node = parse("A AND (B OR (C AND D))")
        self.assertEqual(
            node,
            And((License("A"), Or((License("B"), And((License("C"), License("D"))))))),
        )

    def test_with_binds_tighter_than_and(self):
        node = parse("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            node,
            And((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_operators_are_case_insensitive(self):
        node = parse("mit or apache-2.0")
        self.assertEqual(node, Or((License("mit"), License("apache-2.0"))))


class TestWithExceptions(unittest.TestCase):
    def test_parse_attaches_exception_to_license(self):
        self.assertEqual(
            parse("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_whole_pair_allowed_although_base_denied(self):
        p = policy(allowed=["GPL-2.0-only WITH Classpath-exception-2.0"], denied=["GPL-2.0-only"])
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", p)
        self.assertEqual(result.decision, ALLOW)

    def test_base_denied_without_listed_pair(self):
        p = policy(allowed=["MIT"], denied=["GPL-2.0-only"])
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", p)
        self.assertEqual(result.decision, DENY)

    def test_whole_pair_denied_even_if_base_allowed(self):
        p = policy(allowed=["GPL-2.0-only"], denied=["GPL-2.0-only WITH Classpath-exception-2.0"])
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", p)
        self.assertEqual(result.decision, DENY)

    def test_no_whole_entry_falls_back_to_license_alone(self):
        p = policy(allowed=["GPL-2.0-only"])
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", p)
        self.assertEqual(result.decision, ALLOW)


class TestPolicyDecisions(unittest.TestCase):
    def test_denylist_wins_over_allowlist(self):
        p = policy(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(evaluate_expression("MIT", p).decision, DENY)

    def test_unlisted_license_is_denied(self):
        p = policy(allowed=["MIT"])
        self.assertEqual(evaluate_expression("WTFPL", p).decision, DENY)

    def test_review_list_gives_review(self):
        p = policy(allowed=["MIT"], review=["GPL-3.0-only"])
        self.assertEqual(evaluate_expression("GPL-3.0-only", p).decision, REVIEW)

    def test_or_takes_best_of_its_parts(self):
        p = policy(allowed=["WTFPL"], denied=["AGPL-3.0-only"])
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", p).decision, ALLOW)

    def test_or_with_forbidden_and_unknown_is_denied(self):
        p = policy(denied=["AGPL-3.0-only"])
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", p).decision, DENY)

    def test_and_takes_worst_of_its_parts(self):
        p = policy(allowed=["MIT"], review=["GPL-2.0-only"])
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", p).decision, REVIEW)

    def test_and_with_denied_part_is_denied(self):
        p = policy(allowed=["MIT"], denied=["AGPL-3.0-only"], review=["GPL-2.0-only"])
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", p).decision, DENY)

    def test_nested_precedence_decision(self):
        p = policy(allowed=["MIT"], denied=["AGPL-3.0-only"])
        # MIT OR (AGPL AND MIT) -> OR picks MIT's allow
        self.assertEqual(evaluate_expression("MIT OR (AGPL-3.0-only AND MIT)", p).decision, ALLOW)
        # (MIT OR AGPL) AND AGPL -> AND picks AGPL's deny
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only", p).decision, DENY)

    def test_ids_match_case_insensitively(self):
        p = policy(allowed=["mit"], denied=["gpl-3.0-ONLY"])
        self.assertEqual(evaluate_expression("MIT", p).decision, ALLOW)
        self.assertEqual(evaluate_expression("Gpl-3.0-only", p).decision, DENY)

    def test_component_pass_and_fail(self):
        p = policy(allowed=["MIT"], denied=["AGPL-3.0-only"], review=["GPL-2.0-only"])
        inventory = [
            {"name": "good", "license": "MIT"},
            {"name": "bad", "license": "AGPL-3.0-only"},
            {"name": "review", "license": "GPL-2.0-only"},
            {"name": "unknown", "license": "WTFPL"},
        ]
        report = evaluate_inventory(inventory, p)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {"good": ALLOW, "bad": DENY, "review": REVIEW, "unknown": DENY},
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.failures], ["bad", "review", "unknown"])

    def test_inventory_passes_when_all_allowed(self):
        p = policy(allowed=["MIT", "Apache-2.0"])
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "MIT OR Apache-2.0"}], p
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())

    def test_missing_license_denied_others_still_judged(self):
        p = policy(allowed=["MIT"])
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "ok", "license": "MIT"}], p
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("missing license", report.decisions[0].reasons)
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_malformed_license_denied_others_still_judged(self):
        p = policy(allowed=["MIT"])
        report = evaluate_inventory(
            [{"name": "broken", "license": "MIT OR"}, {"name": "ok", "license": "MIT"}], p
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertTrue(report.decisions[0].reasons[0].startswith("malformed license"))
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_evaluate_component_does_not_raise_on_non_string(self):
        d = evaluate_component("x", 42, policy(allowed=["MIT"]))
        self.assertEqual(d.decision, DENY)


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, expression):
        with self.assertRaises(SPDXExpressionError):
            parse(expression)

    def test_empty_expression(self):
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_unbalanced_parentheses(self):
        self.assertSyntaxError("(MIT OR Apache-2.0")
        self.assertSyntaxError("MIT OR Apache-2.0)")

    def test_empty_parentheses(self):
        self.assertSyntaxError("()")

    def test_dangling_operators(self):
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")
        self.assertSyntaxError("MIT OR OR Apache-2.0")

    def test_with_without_exception(self):
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND MIT")

    def test_operator_word_used_as_license(self):
        self.assertSyntaxError("AND")

    def test_invalid_character(self):
        self.assertSyntaxError("MIT & Apache-2.0")
        self.assertSyntaxError("MIT/Apache-2.0")

    def test_unknown_operator_raises_dedicated_error(self):
        with self.assertRaises(SPDXUnknownOperatorError):
            parse("MIT XOR Apache-2.0")
        with self.assertRaises(SPDXUnknownOperatorError):
            parse("(MIT) NOT (GPL-2.0-only)")

    def test_unknown_operator_is_a_syntax_error(self):
        self.assertTrue(issubclass(SPDXUnknownOperatorError, SPDXExpressionError))

    def test_non_string_expression(self):
        with self.assertRaises(SPDXExpressionError):
            parse(None)

    def test_excessive_nesting_fails_closed(self):
        expression = "(" * 100 + "MIT" + ")" * 100
        with self.assertRaises(SPDXExpressionError):
            parse(expression)

    def test_evaluate_expression_raises_on_malformed(self):
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("MIT OR", policy(allowed=["MIT"]))


if __name__ == "__main__":
    unittest.main()
