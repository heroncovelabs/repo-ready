import unittest

from repo_ready.license_gate_m23_c04 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
    allowed_exceptions={"LLVM-exception"},
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            Or(License("MIT"), And(License("Apache-2.0"), License("GPL-3.0-only"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only"),
            And(Or(License("MIT"), License("Apache-2.0")), License("GPL-3.0-only")),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (BSD-3-Clause OR ISC)))"),
            And(License("MIT"), Or(License("BSD-3-Clause"), License("ISC"))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 WITH LLVM-exception OR MIT"),
            Or(License("Apache-2.0", "LLVM-exception"), License("MIT")),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme"),
            And(License("GPL-2.0+"), License("LicenseRef-acme")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end")

    def test_leading_operator(self) -> None:
        self.assert_rejected("OR MIT", "expected license identifier")

    def test_missing_close_paren(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", r"missing '\)'")

    def test_extra_close_paren(self) -> None:
        self.assert_rejected("MIT)", r"unbalanced '\)'")

    def test_empty_parentheses(self) -> None:
        self.assert_rejected("()", "expected license identifier")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_with_after_group(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0) WITH LLVM-exception", "single license")

    def test_with_missing_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "unexpected end")

    def test_double_with(self) -> None:
        self.assert_rejected("Apache-2.0 WITH LLVM-exception WITH Foo", "unknown operator 'WITH'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def decide(self, expression: str) -> str:
        return evaluate_expression(expression, POLICY).decision

    def test_list_lookup_is_case_insensitive(self) -> None:
        self.assertEqual(self.decide("mit"), ALLOW)
        self.assertEqual(self.decide("GPL-3.0-only"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only"), DENY)

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(self.decide("LicenseRef-mystery"), DENY)

    def test_or_picks_most_lenient(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), ALLOW)

    def test_and_picks_strictest(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-3.0-only"), REVIEW)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("MIT AND (GPL-2.0-only OR (SSPL-1.0 AND BSD-3-Clause))"), REVIEW)

    def test_with_exact_entry_overrides_base_license(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_with_allowed_exception_uses_base_license(self) -> None:
        self.assertEqual(self.decide("Apache-2.0 WITH LLVM-exception"), ALLOW)

    def test_with_unapproved_exception_is_denied(self) -> None:
        self.assertEqual(self.decide("MIT WITH Unknown-exception"), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_terms_explain_decision(self) -> None:
        result = evaluate_expression("MIT AND GPL-3.0-only AND LGPL-2.1-only", POLICY)
        self.assertEqual(result.terms, ("GPL-3.0-only", "LGPL-2.1-only"))

    def test_accepts_parsed_ast(self) -> None:
        node = parse_expression("MIT OR Apache-2.0")
        self.assertEqual(evaluate_expression(node, POLICY).decision, ALLOW)


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_components(
            [Component("requests", "2.31.0", "Apache-2.0"), Component("click", "8.1.7", "BSD-3-Clause")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[0].reason, "allowed by Apache-2.0")

    def test_per_component_decisions(self) -> None:
        report = evaluate_components(
            [
                Component("ok", "1.0", "MIT OR GPL-3.0-only"),
                Component("copyleft", "2.0", "GPL-3.0-only"),
                Component("banned", "3.0", "AGPL-3.0-only"),
                Component("broken", "4.0", "MIT AND (Apache-2.0"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(item.name, item.decision) for item in report.decisions],
            [("ok", ALLOW), ("copyleft", REVIEW), ("banned", DENY), ("broken", DENY)],
        )
        self.assertEqual([item.name for item in report.needs_review], ["copyleft"])
        self.assertEqual([item.name for item in report.denied], ["banned", "broken"])
        self.assertEqual(report.decisions[1].reason, "copyleft review required for GPL-3.0-only")
        self.assertEqual(report.decisions[2].reason, "denied or unapproved: AGPL-3.0-only")
        self.assertTrue(report.decisions[3].reason.startswith("malformed license expression:"))

    def test_review_alone_does_not_pass(self) -> None:
        report = evaluate_components([Component("lib", "1.0", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.denied, ())

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
