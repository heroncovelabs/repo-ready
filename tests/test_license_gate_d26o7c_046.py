import unittest

from repo_ready.license_gate_d26o7c_046 import (
    AndExpression,
    License,
    LicenseExpressionError,
    LicensePolicy,
    OrExpression,
    WithException,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(License("MIT"), AndExpression(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpression(
                OrExpression(License("MIT"), License("Apache-2.0")),
                OrExpression(License("BSD-3-Clause"), AndExpression(License("ISC"), License("Zlib"))),
            ),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            AndExpression(WithException(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_and_license_ref_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ OR DocumentRef-spdx:LicenseRef-Custom"),
            OrExpression(License("GPL-2.0+"), License("DocumentRef-spdx:LicenseRef-Custom")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        self.assertIn(message, str(caught.exception))

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_unexpected_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced ')'")

    def test_dangling_or_missing_operands(self) -> None:
        self.assert_rejected("MIT AND", "expected license identifier, found end of expression")
        self.assert_rejected("OR MIT", "expected license identifier, found 'OR'")
        self.assert_rejected("()", "expected license identifier, found ')'")
        self.assert_rejected("   ", "empty expression")

    def test_invalid_with_usage(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "expected exception identifier")
        self.assert_rejected("(MIT) WITH Foo", "WITH must follow a license identifier")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_permissive_option(self) -> None:
        decision = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(decision.verdict, "allow")
        self.assertEqual(decision.reason, "MIT is allowlisted")

    def test_and_picks_most_restrictive_term(self) -> None:
        decision = evaluate_expression("MIT AND LGPL-2.1-only", POLICY)
        self.assertEqual(decision.verdict, "review")
        self.assertEqual(decision.reason, "LGPL-2.1-only requires copyleft review")

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).verdict, "allow")
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND SSPL-1.0", POLICY).verdict, "deny")

    def test_allowlisted_exception_overrides_base_license(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(decision.verdict, "allow")

    def test_unlisted_exception_falls_back_to_base_license(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)
        self.assertEqual(decision.verdict, "review")
        self.assertEqual(decision.reason, "GPL-2.0-only requires copyleft review")

    def test_unknown_license_is_denied(self) -> None:
        decision = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision.verdict, "deny")
        self.assertEqual(decision.reason, "WTFPL is not on any policy list")

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).verdict, "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy).verdict, "deny")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_with_allowed_and_review_components(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "chardet", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.verdict for d in report.decisions], ["allow", "review"])
        self.assertEqual([d.name for d in report.by_verdict("review")], ["chardet"])

    def test_gate_fails_on_denied_missing_or_malformed_licenses(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT OR AGPL-3.0-only"},
                {"name": "mongo", "license": "SSPL-1.0"},
                {"name": "mystery", "license": ""},
                {"name": "broken", "license": "MIT XOR BSD-3-Clause"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        verdicts = {d.name: (d.verdict, d.reason) for d in report.decisions}
        self.assertEqual(verdicts["ok"], ("allow", "MIT is allowlisted"))
        self.assertEqual(verdicts["mongo"], ("deny", "SSPL-1.0 is denylisted"))
        self.assertEqual(verdicts["mystery"], ("deny", "no license declared"))
        self.assertEqual(verdicts["broken"][0], "deny")
        self.assertIn("unknown operator 'XOR'", verdicts["broken"][1])


if __name__ == "__main__":
    unittest.main()
