import unittest

from repo_ready.license_gate_d26o8b_085 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression(
                        (
                            LicenseTerm("BSD-3-Clause"),
                            AndExpression((LicenseTerm("ISC"), LicenseTerm("Zlib"))),
                        )
                    ),
                )
            ),
        )

    def test_with_exception_attaches_to_identifier(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_accepts_or_later_and_license_refs(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0+"))
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            LicenseTerm("DocumentRef-spdx:LicenseRef-custom"),
        )

    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT/Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Or Apache-2.0", "MIT ISC"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(caught.exception.position, 4)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestSatisfies(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND AGPL-3.0-only", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND AGPL-3.0-only", {"MIT"}))

    def test_with_exception_matches_identifier_or_full_term(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"gpl-2.0-only with classpath-exception-2.0"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expression, {"Classpath-exception-2.0"}))


class TestEvaluateInventory(unittest.TestCase):
    def decide(self, expression: object) -> tuple[str, tuple[str, ...]]:
        report = evaluate_inventory(
            [{"name": "pkg", "version": "1.0", "license": expression}], POLICY
        )
        (decision,) = report.decisions
        return decision.decision, decision.reasons

    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "apache-2.0 OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reasons, ("apache-2.0: allowlisted",))

    def test_policy_fail_on_denylist(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual(report.decisions[1].decision, DENY)
        self.assertEqual(report.decisions[1].reasons, ("AGPL-3.0-only: denylisted",))

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1.0", "license": "MIT AND LGPL-2.1-only"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(
            report.decisions[0].reasons, ("LGPL-2.1-only: copyleft license requires review",)
        )

    def test_nested_precedence_in_policy(self) -> None:
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND GPL-3.0-only")[0], ALLOW)
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND GPL-3.0-only")[0], REVIEW)
        self.assertEqual(self.decide("SSPL-1.0 AND (MIT OR GPL-3.0-only)")[0], DENY)

    def test_with_exception_allowlisted_as_full_term(self) -> None:
        self.assertEqual(
            self.decide("GPL-2.0-only WITH Classpath-exception-2.0"),
            (ALLOW, ("GPL-2.0-only WITH Classpath-exception-2.0: allowlisted",)),
        )
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-2.0")[0], REVIEW)

    def test_denylist_wins_over_exception(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0")[0], DENY)

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(
            self.decide("LicenseRef-custom"), (DENY, ("LicenseRef-custom: not on the allowlist",))
        )

    def test_malformed_or_missing_expression_is_denied(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "(MIT", None, ""):
            with self.subTest(expression=expression):
                decision, reasons = self.decide(expression)
                self.assertEqual(decision, DENY)
                self.assertTrue(reasons[0].startswith("invalid license expression"))


if __name__ == "__main__":
    unittest.main()
