import unittest

from repo_ready.license_gate_d26o8b_046 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_components,
    is_satisfied,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


def _decide(expression):
    report = evaluate_components([{"name": "pkg", "license": expression}], POLICY)
    return report.decisions[0]


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            node,
            Compound("OR", (LicenseTerm("MIT"), Compound("AND", (LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))))),
        )
        self.assertEqual(str(node), "MIT OR (Apache-2.0 AND GPL-3.0-only)")

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND GPL-3.0-only")

    def test_deeply_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (BSD-3-Clause OR (Apache-2.0))))")
        self.assertEqual(str(node), "MIT AND (BSD-3-Clause OR Apache-2.0)")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node.operands[0], LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_plus_suffix_and_license_ref(self) -> None:
        node = parse_expression("GPL-2.0+ AND LicenseRef-Custom-1")
        self.assertEqual(node.operands, (LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-Custom-1")))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression, fragment) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        self.assertIn(fragment, str(caught.exception))

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "missing closing ')'")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "unexpected end")
        self.assertRejected("OR MIT", "expected license id but found 'OR'")

    def test_with_requires_exception_and_simple_license(self) -> None:
        self.assertRejected("MIT WITH", "unexpected end")
        self.assertRejected("GPL-2.0-only WITH (Classpath-exception-2.0)", "expected exception id")
        self.assertRejected("(GPL-2.0-only) WITH Classpath-exception-2.0", "unexpected 'WITH'")

    def test_invalid_characters_and_empty(self) -> None:
        self.assertRejected("MIT / Apache-2.0", "unexpected character '/'")
        self.assertRejected("   ", "non-empty string")
        self.assertRejected("()", "expected license id but found ')'")
        self.assertRejected(None, "non-empty string")


class TestIsSatisfied(unittest.TestCase):
    def test_or_needs_one_and_needs_all(self) -> None:
        self.assertTrue(is_satisfied("MIT OR GPL-3.0-only AND AGPL-3.0-only", {"MIT"}))
        self.assertFalse(is_satisfied("(MIT OR GPL-3.0-only) AND AGPL-3.0-only", {"MIT"}))

    def test_with_term_matches_full_term_or_base(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(is_satisfied(expression, {"gpl-2.0-only with classpath-exception-2.0"}))
        self.assertTrue(is_satisfied(expression, {"GPL-2.0-only"}))
        self.assertFalse(is_satisfied(expression, {"MIT"}))


class TestPolicyDecisions(unittest.TestCase):
    def test_allowlisted_license_passes(self) -> None:
        decision = _decide("MIT")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reason, "MIT is allowlisted")

    def test_denylisted_license_fails(self) -> None:
        self.assertEqual(_decide("SSPL-1.0").decision, DENY)

    def test_unknown_license_fails_closed(self) -> None:
        decision = _decide("WTFPL")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("not on the allowlist", decision.reason)

    def test_copyleft_requires_review(self) -> None:
        decision = _decide("GPL-3.0-only")
        self.assertEqual(decision.decision, REVIEW)
        self.assertIn("needs review", decision.reason)

    def test_or_picks_best_choice(self) -> None:
        self.assertEqual(_decide("AGPL-3.0-only OR MIT").decision, ALLOW)
        self.assertEqual(_decide("AGPL-3.0-only OR GPL-3.0-only").decision, REVIEW)

    def test_and_takes_worst_operand(self) -> None:
        decision = _decide("MIT AND SSPL-1.0")
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "SSPL-1.0 is denylisted")
        self.assertEqual(_decide("MIT AND Apache-2.0").reason, "MIT is allowlisted; Apache-2.0 is allowlisted")

    def test_precedence_changes_decision(self) -> None:
        self.assertEqual(_decide("MIT OR Apache-2.0 AND AGPL-3.0-only").decision, ALLOW)
        self.assertEqual(_decide("(MIT OR Apache-2.0) AND AGPL-3.0-only").decision, DENY)

    def test_allowlisted_exception_overrides_copyleft_review(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0").decision, ALLOW)
        self.assertEqual(_decide("GPL-2.0-only WITH Autoconf-exception-2.0").decision, REVIEW)

    def test_denylisted_base_beats_exception(self) -> None:
        self.assertEqual(_decide("AGPL-3.0-only WITH Classpath-exception-2.0").decision, DENY)

    def test_malformed_expression_is_denied(self) -> None:
        decision = _decide("MIT XOR Apache-2.0")
        self.assertEqual(decision.decision, DENY)
        self.assertIn("invalid license expression: unknown operator 'XOR'", decision.reason)
        self.assertEqual(_decide(None).decision, DENY)


class TestGateReport(unittest.TestCase):
    def test_all_allowed_inventory_passes(self) -> None:
        report = evaluate_components(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-3.0-only"}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.name for item in report.decisions], ["a", "b"])

    def test_inventory_with_review_or_deny_fails(self) -> None:
        report = evaluate_components(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-2.1-only"},
                {"name": "c", "license": "AGPL-3.0-only"},
                {"license": "(MIT"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, REVIEW, DENY, DENY])
        self.assertEqual([item.name for item in report.with_decision(DENY)], ["c", "components[3]"])
        self.assertEqual([item.name for item in report.with_decision(REVIEW)], ["b"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
