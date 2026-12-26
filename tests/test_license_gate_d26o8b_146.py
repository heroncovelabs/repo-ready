import unittest

from repo_ready.license_gate_d26o8b_146 import (
    ALLOW,
    DENY,
    REVIEW,
    Component,
    Compound,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.build(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"],
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        expression = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            expression,
            Compound("OR", LicenseTerm("MIT"), Compound("AND", LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        expression = parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only")
        self.assertEqual(str(expression), "((MIT OR Apache-2.0) AND GPL-3.0-only)")

    def test_nested_parentheses(self) -> None:
        expression = parse_expression("((MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0)")
        self.assertEqual(str(expression), "((MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0)")

    def test_with_exception(self) -> None:
        expression = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expression,
            Compound("OR", LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")
        self.assert_rejected("MIT WITH")
        self.assert_rejected("MIT WITH (Classpath-exception-2.0)")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")
        self.assert_rejected("MIT Apache-2.0")

    def test_illegal_characters(self) -> None:
        self.assert_rejected("MIT && Apache-2.0")
        self.assert_rejected("MIT, Apache-2.0")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("GPL-3.0-only"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        decision, reason = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("not allowlisted", reason)

    def test_or_picks_most_favourable(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)

    def test_and_picks_least_favourable(self) -> None:
        self.assertEqual(decide("MIT AND GPL-3.0-only"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence(self) -> None:
        self.assertEqual(decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        self.assertEqual(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(AGPL-3.0-only OR (GPL-3.0-only AND MIT)) AND BSD-3-Clause"), REVIEW)

    def test_with_exception_term_overrides_base_license(self) -> None:
        decision, reason = evaluate_expression(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), POLICY
        )
        self.assertEqual(decision, ALLOW)
        self.assertIn("Classpath-exception-2.0", reason)

    def test_with_unknown_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Bison-exception-2.2"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Bison-exception-2.2"), DENY)

    def test_invalid_policy_entry_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy.build(allow=["MIT OR"])


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0", "2.31.0"),
                {"name": "click", "license": "BSD-3-Clause", "version": "8.1.7"},
                Component("jre-lib", "GPL-2.0-only WITH Classpath-exception-2.0"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("network", "AGPL-3.0-only"),
                Component("broken", "MIT OR (Apache-2.0"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {item.component.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertIn("copyleft review", decisions["copyleft"].reason)
        self.assertEqual(decisions["network"].decision, DENY)
        self.assertIn("denylisted", decisions["network"].reason)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression", decisions["broken"].reason)
        self.assertEqual([item.component.name for item in report.by_decision(DENY)], ["network", "broken"])

    def test_review_status_when_only_copyleft(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "GPL-3.0-only")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_missing_license_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "mystery"}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
