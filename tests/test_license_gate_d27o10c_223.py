import unittest

from repo_ready.license_gate_d27o10c_223 import (
    ALLOW,
    DENY,
    REVIEW,
    LicenseAnd,
    LicenseExpressionError,
    LicenseOr,
    LicensePolicy,
    LicenseTerm,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            LicenseOr(
                (
                    LicenseTerm("MIT"),
                    LicenseAnd((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-3.0-only))"),
            LicenseAnd(
                (
                    LicenseOr((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    LicenseOr((LicenseTerm("BSD-3-Clause"), LicenseTerm("GPL-3.0-only"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            LicenseOr(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT WITH",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT Apache-2.0",
            "MIT & Apache-2.0",
            "MIT / Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_rejected(self) -> None:
        for text in ("MIT and Apache-2.0", "MIT XOR Apache-2.0", "MIT or Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        verdict = evaluate_expression("GPL-3.0-only OR MIT", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.licenses, ("MIT",))

    def test_and_imposes_most_restrictive(self) -> None:
        verdict = evaluate_expression("MIT AND GPL-3.0-only", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(verdict.licenses, ("GPL-3.0-only",))

    def test_nested_precedence(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND Apache-2.0", POLICY).decision, ALLOW)
        self.assertEqual(
            evaluate_expression("(MIT OR GPL-3.0-only) AND (AGPL-3.0-only OR Unlisted-1.0)", POLICY).decision,
            DENY,
        )

    def test_with_exception_uses_full_term_then_base(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, ALLOW
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY).decision, REVIEW
        )

    def test_matching_is_case_insensitive_and_unknown_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("LicenseRef-Custom", POLICY).decision, DENY)


class TestGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_components(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "Apache-2.0 OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_components(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "copyleft", "version": "1", "license": "LGPL-2.1-only"},
                {"name": "denied", "version": "1", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "1", "license": "MIT and BSD-3-Clause"},
                {"name": "missing", "version": "1"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertIn("copyleft review", decisions["copyleft"].reason)
        self.assertEqual(decisions["denied"].decision, DENY)
        self.assertIn("AGPL-3.0-only", decisions["denied"].reason)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("malformed expression", decisions["broken"].reason)
        self.assertEqual(decisions["missing"].decision, DENY)

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_components([{"name": "c", "license": "GPL-3.0-only"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
