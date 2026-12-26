import unittest

from repo_ready.license_gate_d25o6b_085 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    License,
    LicenseExpressionError,
    LicensePolicy,
    OrExpression,
    WithException,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(License("MIT"), AndExpression(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            AndExpression(
                OrExpression(License("MIT"), License("Apache-2.0")),
                OrExpression(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            AndExpression(WithException(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT")),
        )

    def test_str_round_trips(self) -> None:
        text = "(MIT OR (Apache-2.0 AND GPL-2.0+ WITH Classpath-exception-2.0))"
        self.assertEqual(str(parse_expression(text)), text)
        self.assertEqual(parse_expression(str(parse_expression(text))), parse_expression(text))


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(text)
        self.assertIn(message, str(caught.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assert_rejected("(MIT NOT Apache-2.0)", "unknown operator 'NOT'")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "invalid character '&' at position 4")
        self.assert_rejected("MIT/Apache-2.0", "invalid character '/'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "missing ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced ')'")
        self.assert_rejected("()", "expected license identifier, got ')'")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND", "got end of expression")
        self.assert_rejected("OR MIT", "expected license identifier, got 'OR'")
        self.assert_rejected("MIT AND OR Apache-2.0", "got 'OR'")

    def test_misplaced_with(self) -> None:
        self.assert_rejected("MIT WITH", "expected exception identifier")
        self.assert_rejected("(MIT OR ISC) WITH Classpath-exception-2.0", "WITH must follow a license identifier")
        self.assert_rejected("MIT WITH (ISC)", "expected exception identifier, got '('")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestSatisfies(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", accepted))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", accepted))

    def test_case_insensitive_identifiers(self) -> None:
        self.assertTrue(satisfies("mit AND apache-2.0", ["MIT", "Apache-2.0"]))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, ["GPL-2.0-only WITH Classpath-exception-2.0"]))
        self.assertTrue(satisfies(expression, ["GPL-2.0-only"]))
        self.assertFalse(satisfies(expression, ["Classpath-exception-2.0"]))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", ["MIT"])


class TestLicensePolicy(unittest.TestCase):
    def test_term_rules(self) -> None:
        self.assertEqual(POLICY.decide("MIT"), (ALLOW, ("MIT is on the allowlist",)))
        self.assertEqual(POLICY.decide("AGPL-3.0-only"), (DENY, ("AGPL-3.0-only is on the denylist",)))
        self.assertEqual(POLICY.decide("MPL-2.0"), (REVIEW, ("MPL-2.0 requires copyleft review",)))
        self.assertEqual(POLICY.decide("WTFPL"), (DENY, ("WTFPL is not on the allowlist",)))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        self.assertEqual(policy.decide("MIT")[0], DENY)

    def test_and_takes_strictest_or_takes_most_lenient(self) -> None:
        self.assertEqual(POLICY.decide("MIT AND MPL-2.0")[0], REVIEW)
        self.assertEqual(POLICY.decide("MIT OR AGPL-3.0-only")[0], ALLOW)
        self.assertEqual(POLICY.decide("MPL-2.0 OR AGPL-3.0-only")[0], REVIEW)
        self.assertEqual(POLICY.decide("MIT OR MPL-2.0 AND AGPL-3.0-only")[0], ALLOW)
        self.assertEqual(POLICY.decide("(MIT OR MPL-2.0) AND AGPL-3.0-only")[0], DENY)

    def test_and_collects_reasons_of_equally_strict_operands(self) -> None:
        self.assertEqual(
            POLICY.decide("MPL-2.0 AND (LGPL-2.1-only OR AGPL-3.0-only)"),
            (REVIEW, ("MPL-2.0 requires copyleft review", "LGPL-2.1-only requires copyleft review")),
        )

    def test_with_exception_specific_entry_overrides_base(self) -> None:
        self.assertEqual(POLICY.decide("GPL-2.0-only WITH Classpath-exception-2.0")[0], ALLOW)
        self.assertEqual(POLICY.decide("GPL-2.0-only WITH LLVM-exception")[0], DENY)
        self.assertEqual(POLICY.decide("Apache-2.0 WITH LLVM-exception"), (ALLOW, ("Apache-2.0 is on the allowlist",)))


class TestEvaluateInventory(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR AGPL-3.0-only"},
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, ALLOW)
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW, ALLOW])

    def test_review_blocks_gate(self) -> None:
        report = evaluate_inventory(
            [{"name": "ok", "license": "MIT"}, {"name": "lgpl", "license": "LGPL-2.1-only"}],
            POLICY,
        )
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.by_decision(REVIEW)], ["lgpl"])

    def test_failing_inventory_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "agpl", "license": "AGPL-3.0-only"},
                {"name": "lgpl", "license": "LGPL-2.1-only"},
                {"name": "broken", "license": "MIT XOR GPL-2.0-only"},
                {"name": "missing", "license": ""},
                {"name": "unlisted", "license": "Unlicense"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, DENY)
        self.assertFalse(report.passed)
        decisions = {d.name: (d.decision, d.reasons) for d in report.decisions}
        self.assertEqual(decisions["ok"], (ALLOW, ("MIT is on the allowlist",)))
        self.assertEqual(decisions["agpl"], (DENY, ("AGPL-3.0-only is on the denylist",)))
        self.assertEqual(decisions["lgpl"], (REVIEW, ("LGPL-2.1-only requires copyleft review",)))
        self.assertEqual(
            decisions["broken"], (DENY, ("invalid license expression: unknown operator 'XOR'",))
        )
        self.assertEqual(decisions["missing"], (DENY, ("no license declared",)))
        self.assertEqual(decisions["unlisted"], (DENY, ("Unlicense is not on the allowlist",)))
        self.assertEqual([d.name for d in report.by_decision(DENY)], ["agpl", "broken", "missing", "unlisted"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
