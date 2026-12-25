import unittest

from repo_ready.license_gate_d25o5_110 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"],
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            And((License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_missing_closing_paren(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "missing closing")

    def test_unbalanced_closing_paren(self) -> None:
        self.assert_rejected("MIT)", "unbalanced")

    def test_empty_parentheses(self) -> None:
        self.assert_rejected("()", "expected license identifier")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end")

    def test_operator_without_left_operand(self) -> None:
        self.assert_rejected("OR MIT", "expected license identifier")

    def test_missing_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "unexpected end")

    def test_with_on_compound_expression(self) -> None:
        self.assert_rejected("(MIT OR ISC) WITH Classpath-exception-2.0", "unknown operator 'WITH'")

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text):
                self.assert_rejected(text, "unknown operator")

    def test_invalid_characters(self) -> None:
        for text in ("MIT / Apache-2.0", "MIT & ISC", "MIT, ISC"):
            with self.subTest(text=text):
                self.assert_rejected(text, "invalid character")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def decision(self, text: str) -> str:
        return evaluate_expression(text, POLICY).decision

    def test_single_license_decisions(self) -> None:
        self.assertEqual(self.decision("MIT"), ALLOW)
        self.assertEqual(self.decision("mit"), ALLOW)
        self.assertEqual(self.decision("GPL-3.0-or-later"), REVIEW)
        self.assertEqual(self.decision("SSPL-1.0"), DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertEqual(verdict.reasons, ("WTFPL is not allowlisted",))

    def test_or_picks_most_permissive(self) -> None:
        verdict = evaluate_expression("SSPL-1.0 OR MIT", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.reasons, ("MIT is allowlisted",))

    def test_and_picks_most_restrictive(self) -> None:
        verdict = evaluate_expression("MIT AND LGPL-2.1-only AND GPL-2.0-only", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(
            verdict.reasons,
            ("LGPL-2.1-only requires copyleft review", "GPL-2.0-only requires copyleft review"),
        )

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decision("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(self.decision("(MIT OR SSPL-1.0) AND SSPL-1.0"), DENY)
        self.assertEqual(self.decision("(MIT OR SSPL-1.0) AND (GPL-2.0-only OR SSPL-1.0)"), REVIEW)

    def test_with_exception_listed_in_full_form(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, ALLOW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(self.decision("GPL-2.0-only WITH GCC-exception-2.0"), REVIEW)
        self.assertEqual(self.decision("SSPL-1.0 WITH Classpath-exception-2.0"), DENY)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-or-later"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_policy_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "MIT AND GPL-2.0-only"},
                {"name": "banned", "license": "SSPL-1.0"},
                {"name": "broken", "license": "MIT AND (ISC"},
                {"name": "unlicensed", "license": ""},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(item.name, item.decision) for item in report.decisions],
            [
                ("ok", ALLOW),
                ("copyleft", REVIEW),
                ("banned", DENY),
                ("broken", DENY),
                ("unlicensed", DENY),
            ],
        )
        self.assertEqual(report.decisions[2].reasons, ("SSPL-1.0 is denylisted",))
        self.assertIn("malformed license expression", report.decisions[3].reasons[0])
        self.assertEqual(report.decisions[4].reasons, ("missing license expression",))
        self.assertEqual([item.name for item in report.by_decision(DENY)], ["banned", "broken", "unlicensed"])

    def test_review_alone_blocks_the_gate(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reasons, ("LGPL-2.1-only requires copyleft review",))


if __name__ == "__main__":
    unittest.main()
