import unittest

from repo_ready.license_gate_d25o3_046 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"SSPL-1.0", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        expression = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            expression,
            OrExpression((LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        expression = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only AND LGPL-2.1-only))")
        self.assertEqual(
            str(expression),
            "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (GPL-2.0-only AND LGPL-2.1-only))",
        )

    def test_with_exception(self) -> None:
        expression = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expression,
            OrExpression((LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LGPL-2.1+ and mit"),
            AndExpression((LicenseTerm("LGPL-2.1+"), LicenseTerm("mit"))),
        )

    def test_syntax_errors(self) -> None:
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
            "MIT WITH Foo WITH Bar",
            "MIT AND AND Apache-2.0",
            "MIT WITH Foo+",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT And Apache-2.0", "MIT & Apache-2.0", "MIT | Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text), self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                parse_expression(text)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(context.exception.position, 4)


class TestEvaluateExpression(unittest.TestCase):
    def decide(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)[0]

    def test_or_picks_best_alternative(self) -> None:
        self.assertEqual(self.decide("SSPL-1.0 OR MIT"), ALLOW)
        self.assertEqual(self.decide("SSPL-1.0 OR GPL-2.0-only"), REVIEW)

    def test_and_requires_every_term(self) -> None:
        self.assertEqual(self.decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decide("MIT AND SSPL-1.0"), DENY)

    def test_nested_precedence(self) -> None:
        # Parsed as MIT OR (SSPL-1.0 AND Apache-2.0): MIT alone satisfies it.
        self.assertEqual(self.decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        # Parentheses force SSPL-1.0 into every alternative.
        self.assertEqual(self.decide("(MIT OR SSPL-1.0) AND SSPL-1.0"), DENY)
        self.assertEqual(self.decide("(SSPL-1.0 OR (MIT AND (Apache-2.0 OR AGPL-3.0-only)))"), ALLOW)

    def test_with_exception_uses_full_term_when_listed(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH LLVM-exception"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only WITH LLVM-exception"), DENY)

    def test_unlisted_license_is_denied(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("WTFPL is not on the allowlist",))

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(self.decide("mit AND apache-2.0"), ALLOW)

    def test_and_reasons_name_the_worst_terms(self) -> None:
        _, reasons = evaluate_expression(parse_expression("MIT AND SSPL-1.0 AND AGPL-3.0-only"), POLICY)
        self.assertEqual(reasons, ("SSPL-1.0 is denylisted", "AGPL-3.0-only is denylisted"))


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause"},
                {"name": "dual", "version": "1.0", "license": "SSPL-1.0 OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW, ALLOW])
        self.assertEqual(report.denied, ())
        self.assertEqual(report.needs_review, ())

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "2.0", "GPL-3.0-or-later"),
                Component("blocked", "3.0", "MIT AND SSPL-1.0"),
                Component("unknown", "4.0", "LicenseRef-Custom"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, REVIEW, DENY, DENY])
        self.assertEqual([item.component.name for item in report.needs_review], ["copyleft"])
        self.assertEqual([item.component.name for item in report.denied], ["blocked", "unknown"])
        self.assertEqual(report.decisions[1].reasons, ("GPL-3.0-or-later requires copyleft review",))

    def test_review_alone_fails_the_gate(self) -> None:
        report = evaluate_inventory([Component("lib", "1.0", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)

    def test_malformed_or_missing_expression_is_denied(self) -> None:
        report = evaluate_inventory(
            [
                Component("bad", "1.0", "MIT XOR Apache-2.0"),
                {"name": "missing", "version": "1.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [DENY, DENY])
        self.assertTrue(report.decisions[0].reasons[0].startswith("invalid license expression: unknown operator"))


if __name__ == "__main__":
    unittest.main()
