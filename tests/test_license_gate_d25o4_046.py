import unittest

from repo_ready.license_gate_d25o4_046 import (
    Component,
    CompoundNode,
    Decision,
    LicenseNode,
    LicensePolicy,
    SPDXError,
    SPDXSyntaxError,
    evaluate,
    evaluate_inventory,
    parse,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["GPL-3.0-only", "AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


def decide(expression: str, policy: LicensePolicy = POLICY):
    return evaluate(parse(expression), policy).decision


class TestParserPrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertIsInstance(node, CompoundNode)
        self.assertEqual(node.operator, "OR")
        self.assertEqual(node.children[0], LicenseNode("MIT"))
        inner = node.children[1]
        self.assertIsInstance(inner, CompoundNode)
        self.assertEqual(inner.operator, "AND")
        self.assertEqual(inner.children, (LicenseNode("Apache-2.0"), LicenseNode("GPL-3.0-only")))

    def test_nested_parentheses_override_precedence(self):
        node = parse("(MIT OR Apache-2.0) AND GPL-3.0-only")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.children[0].operator, "OR")
        self.assertEqual(node.children[1], LicenseNode("GPL-3.0-only"))

    def test_deeply_nested_and_or_evaluates(self):
        # (MIT AND (GPL-3.0-only OR BSD-3-Clause)) OR AGPL-3.0-only
        self.assertEqual(decide("(MIT AND (GPL-3.0-only OR BSD-3-Clause)) OR AGPL-3.0-only"), Decision.ALLOW)
        # Same shape with the BSD branch removed: every branch denied.
        self.assertEqual(decide("(MIT AND (GPL-3.0-only OR WTFPL)) OR AGPL-3.0-only"), Decision.DENY)

    def test_or_takes_best_and_takes_worst(self):
        self.assertEqual(decide("AGPL-3.0-only OR WTFPL"), Decision.DENY)
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), Decision.ALLOW)
        self.assertEqual(decide("LGPL-2.1-only OR GPL-3.0-only"), Decision.REVIEW)
        self.assertEqual(decide("MIT AND LGPL-2.1-only"), Decision.REVIEW)
        self.assertEqual(decide("MIT AND GPL-3.0-only"), Decision.DENY)
        self.assertEqual(decide("LGPL-2.1-only AND GPL-3.0-only"), Decision.DENY)


class TestWithExceptions(unittest.TestCase):
    def test_with_parses_to_exception_node(self):
        node = parse("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_with_binds_inside_and(self):
        node = parse("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.children[1].exception, "Classpath-exception-2.0")

    def test_whole_term_allowed_overrides_denied_license(self):
        # GPL-2.0-only alone is denied, but the whole term is allowlisted.
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), Decision.ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), Decision.DENY)

    def test_whole_term_denied_overrides_allowed_license(self):
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT WITH Bad-exception"])
        self.assertEqual(decide("MIT WITH Bad-exception", policy), Decision.DENY)
        self.assertEqual(decide("MIT", policy), Decision.ALLOW)

    def test_unlisted_whole_term_falls_back_to_license_alone(self):
        self.assertEqual(decide("MIT WITH Some-exception"), Decision.ALLOW)
        self.assertEqual(decide("GPL-3.0-only WITH Some-exception"), Decision.DENY)
        self.assertEqual(decide("LGPL-2.1-only WITH Some-exception"), Decision.REVIEW)

    def test_unknown_license_with_exception_is_denied(self):
        self.assertEqual(decide("WTFPL WITH Some-exception"), Decision.DENY)

    def test_whole_term_match_is_case_insensitive(self):
        self.assertEqual(decide("gpl-2.0-only WITH classpath-EXCEPTION-2.0"), Decision.ALLOW)


class TestPolicyPassFail(unittest.TestCase):
    def test_allowed_license_passes(self):
        self.assertEqual(decide("MIT"), Decision.ALLOW)

    def test_denylisted_license_fails(self):
        self.assertEqual(decide("GPL-3.0-only"), Decision.DENY)

    def test_unknown_license_fails_closed(self):
        self.assertEqual(decide("Totally-Unknown-1.0"), Decision.DENY)

    def test_review_license_is_not_a_pass(self):
        self.assertEqual(decide("MPL-2.0"), Decision.REVIEW)

    def test_denylist_wins_over_allowlist(self):
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(decide("MIT", policy), Decision.DENY)

    def test_denylist_wins_over_review(self):
        policy = LicensePolicy(denied=["MPL-2.0"], review=["MPL-2.0"])
        self.assertEqual(decide("MPL-2.0", policy), Decision.DENY)

    def test_ids_match_regardless_of_case(self):
        self.assertEqual(decide("mit"), Decision.ALLOW)
        self.assertEqual(decide("gpl-3.0-ONLY"), Decision.DENY)

    def test_inventory_passes_when_all_allowed(self):
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-3.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())

    def test_inventory_fails_with_per_component_decisions(self):
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("bad", "GPL-3.0-only"),
                Component("review", "MPL-2.0"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(decisions, {"ok": Decision.ALLOW, "bad": Decision.DENY, "review": Decision.REVIEW})
        self.assertEqual([d.name for d in report.denied], ["bad"])
        self.assertEqual([d.name for d in report.needs_review], ["review"])
        self.assertTrue(all(d.reason for d in report.decisions))

    def test_missing_license_denied_and_others_still_judged(self):
        report = evaluate_inventory(
            [Component("nolic", None), Component("blank", "   "), Component("ok", "MIT")],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["nolic"].decision, Decision.DENY)
        self.assertIn("missing", decisions["nolic"].reason)
        self.assertEqual(decisions["blank"].decision, Decision.DENY)
        self.assertEqual(decisions["ok"].decision, Decision.ALLOW)

    def test_malformed_license_denied_and_others_still_judged(self):
        report = evaluate_inventory(
            [Component("broken", "MIT AND"), Component("ok", "Apache-2.0")], POLICY
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["broken"].decision, Decision.DENY)
        self.assertIn("malformed", decisions["broken"].reason)
        self.assertEqual(decisions["ok"].decision, Decision.ALLOW)

    def test_policy_rejects_empty_entries(self):
        with self.assertRaises(ValueError):
            LicensePolicy(allowed=["  "])


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, expression):
        with self.assertRaises(SPDXSyntaxError):
            parse(expression)

    def test_error_is_subclass_of_spdx_error(self):
        self.assertTrue(issubclass(SPDXSyntaxError, SPDXError))

    def test_empty_expression(self):
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_dangling_operator(self):
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("MIT OR")

    def test_leading_operator(self):
        self.assertSyntaxError("AND MIT")
        self.assertSyntaxError("OR MIT")

    def test_unbalanced_parentheses(self):
        self.assertSyntaxError("(MIT")
        self.assertSyntaxError("MIT)")
        self.assertSyntaxError("((MIT OR Apache-2.0)")

    def test_empty_parentheses(self):
        self.assertSyntaxError("()")

    def test_unknown_operator_word(self):
        self.assertSyntaxError("MIT XOR Apache-2.0")

    def test_unknown_symbol_operator(self):
        self.assertSyntaxError("MIT && Apache-2.0")
        self.assertSyntaxError("MIT | Apache-2.0")

    def test_lowercase_operator_rejected(self):
        self.assertSyntaxError("MIT and Apache-2.0")
        self.assertSyntaxError("MIT or Apache-2.0")

    def test_missing_operator_between_ids(self):
        self.assertSyntaxError("MIT Apache-2.0")

    def test_with_without_exception(self):
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND MIT")

    def test_with_on_compound_expression_rejected(self):
        self.assertSyntaxError("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_chained_with_rejected(self):
        self.assertSyntaxError("MIT WITH A WITH B")

    def test_invalid_character_rejected(self):
        self.assertSyntaxError("MIT, Apache-2.0")
        self.assertSyntaxError("MIT/Apache-2.0")

    def test_non_string_rejected(self):
        with self.assertRaises(SPDXSyntaxError):
            parse(None)  # type: ignore[arg-type]

    def test_excessive_nesting_rejected(self):
        self.assertSyntaxError("(" * 200 + "MIT" + ")" * 200)


if __name__ == "__main__":
    unittest.main()
