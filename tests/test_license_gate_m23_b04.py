import unittest

from repo_ready.license_gate_m23_b04 import (
    And,
    LicenseExpressionError,
    LicenseId,
    LicensePolicy,
    Or,
    With,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    review={"GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"},
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseId("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Or(LicenseId("MIT"), And(LicenseId("Apache-2.0"), LicenseId("GPL-2.0-only"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-2.0-only"),
            And(Or(LicenseId("MIT"), LicenseId("Apache-2.0")), LicenseId("GPL-2.0-only")),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (BSD-3-Clause OR MPL-2.0)))"),
            And(LicenseId("MIT"), Or(LicenseId("BSD-3-Clause"), LicenseId("MPL-2.0"))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(With(LicenseId("GPL-2.0-only"), "Classpath-exception-2.0"), LicenseId("MIT")),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            And(LicenseId("LicenseRef-Custom"), LicenseId("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        self.assertIn(message, str(context.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_missing_operand(self) -> None:
        self.assert_rejected("MIT AND", "end of expression")
        self.assert_rejected("OR MIT", "found 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT)", "unbalanced ')'")

    def test_with_requires_identifiers(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "exception identifier")
        self.assert_rejected("(MIT) WITH Classpath-exception-2.0", "WITH must follow")

    def test_invalid_identifier(self) -> None:
        self.assert_rejected("MIT AND Apache/2.0", "invalid license identifier")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_list_decisions(self) -> None:
        self.assertEqual(decide("mit"), "allow")
        self.assertEqual(decide("MPL-2.0"), "review")
        self.assertEqual(decide("AGPL-3.0-only"), "deny")
        self.assertEqual(decide("LicenseRef-Unknown"), "deny")

    def test_or_picks_most_lenient(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), "allow")

    def test_and_picks_strictest(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR Apache-2.0 AND SSPL-1.0"), "allow")
        self.assertEqual(decide("(MIT OR Apache-2.0) AND SSPL-1.0"), "deny")
        self.assertEqual(decide("SSPL-1.0 OR (MPL-2.0 AND (MIT OR AGPL-3.0-only))"), "review")

    def test_with_exception_listed_as_a_whole(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")

    def test_with_exception_falls_back_to_license(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH LLVM-exception"), "review")
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        self.assertEqual(evaluate_expression(parse_expression("MIT"), policy), "deny")


class TestInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_review_without_denials(self) -> None:
        report = evaluate_inventory([{"name": "certifi", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reason, "copyleft license requires review")

    def test_failures_are_reported_per_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-or-later"},
                {"name": "banned", "license": "SSPL-1.0"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [
                ("ok", "allow"),
                ("copyleft", "review"),
                ("banned", "deny"),
                ("broken", "deny"),
                ("missing", "deny"),
            ],
        )
        self.assertEqual([d.name for d in report.by_decision("review")], ["copyleft"])
        self.assertIn("unknown operator 'XOR'", report.decisions[3].reason)
        self.assertIn("empty", report.decisions[4].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
