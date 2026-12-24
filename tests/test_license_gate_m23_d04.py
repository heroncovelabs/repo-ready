import unittest

from repo_ready.license_gate_m23_d04 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denied=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


def _decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (Apache-2.0 OR MPL-2.0)))"),
            And((License("MIT"), Or((License("Apache-2.0"), License("MPL-2.0"))))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_lowercase_operators_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme or Apache-2.0+"),
            Or((License("LicenseRef-acme"), License("Apache-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(message, str(context.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_mixed_case_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT And Apache-2.0", "unknown operator 'And'")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "invalid character '&'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "end of expression")

    def test_consecutive_operators(self) -> None:
        self.assert_rejected("MIT AND OR Apache-2.0", "got 'OR'")

    def test_missing_close_paren(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "missing ')'")

    def test_unbalanced_close_paren(self) -> None:
        self.assert_rejected("MIT)", "unbalanced ')'")

    def test_empty_parentheses(self) -> None:
        self.assert_rejected("()", "got ')'")

    def test_with_requires_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "expected exception identifier")

    def test_exception_cannot_be_parenthesized(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH (MIT)", "got '('")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_list_decisions(self) -> None:
        self.assertEqual(_decide("MIT"), "allow")
        self.assertEqual(_decide("MPL-2.0"), "review")
        self.assertEqual(_decide("AGPL-3.0-only"), "deny")

    def test_unlisted_license_is_denied(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, "deny")
        self.assertEqual(reasons, ("WTFPL is not on the allowlist",))

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(_decide("mit"), "allow")

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(_decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(_decide("AGPL-3.0-only OR MPL-2.0"), "review")

    def test_and_picks_most_restrictive(self) -> None:
        self.assertEqual(_decide("MIT AND MPL-2.0"), "review")
        self.assertEqual(_decide("MIT AND AGPL-3.0-only"), "deny")

    def test_nested_precedence(self) -> None:
        # MIT OR (AGPL AND Apache) -> allow; (MIT OR AGPL) AND MPL -> review.
        self.assertEqual(_decide("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(_decide("AGPL-3.0-only AND Apache-2.0 OR MPL-2.0"), "review")
        self.assertEqual(_decide("(MIT OR AGPL-3.0-only) AND MPL-2.0"), "review")
        self.assertEqual(
            _decide("MIT AND (AGPL-3.0-only OR (GPL-2.0-only AND Apache-2.0))"), "deny"
        )

    def test_with_exception_term_overrides_base_license(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only"), "deny")
        decision, reasons = evaluate_expression(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), POLICY
        )
        self.assertEqual(decision, "allow")
        self.assertEqual(reasons, ("GPL-2.0-only WITH Classpath-exception-2.0 is allowed",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Autoconf-exception-2.0"), "deny")
        self.assertEqual(_decide("MPL-2.0 WITH Autoconf-exception-2.0"), "review")

    def test_and_reasons_list_restrictive_terms(self) -> None:
        _, reasons = evaluate_expression(
            parse_expression("MIT AND MPL-2.0 AND LGPL-2.1-only"), POLICY
        )
        self.assertEqual(
            reasons, ("MPL-2.0 requires copyleft review", "LGPL-2.1-only requires copyleft review")
        )


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_review_component_blocks_gate(self) -> None:
        report = evaluate_inventory(
            [{"name": "ok", "license": "MIT"}, {"name": "moz", "license": "MPL-2.0"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")

    def test_per_component_decisions_and_failure(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "agpl", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "unlicensed", "license": ""},
                {"name": "nolicense"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, "allow")
        self.assertEqual(by_name["agpl"].decision, "deny")
        self.assertEqual(by_name["agpl"].reasons, ("AGPL-3.0-only is denied",))
        self.assertEqual(by_name["broken"].decision, "deny")
        self.assertIn("invalid license expression", by_name["broken"].reasons[0])
        self.assertEqual(by_name["unlicensed"].reasons, ("no license declared",))
        self.assertEqual(by_name["nolicense"].decision, "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"MIT"}))
        report = evaluate_inventory([{"name": "x", "license": "MIT"}], policy)
        self.assertEqual(report.decisions[0].decision, "deny")


if __name__ == "__main__":
    unittest.main()
