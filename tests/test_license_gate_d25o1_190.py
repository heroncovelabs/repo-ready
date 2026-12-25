import unittest

from repo_ready.license_gate_d25o1_190 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"},
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class ParseTest(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                LicenseTerm("MIT"),
                AndExpression(LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause")),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            AndExpression(
                OrExpression(LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                LicenseTerm("BSD-3-Clause"),
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (Apache-2.0 OR MPL-2.0)))")
        self.assertEqual(str(node), "(MIT AND (Apache-2.0 OR MPL-2.0))")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
        )


class SyntaxErrorTest(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH AND",
            "MIT Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class EvaluateTest(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR MPL-2.0"), REVIEW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND SSPL-1.0"), DENY)

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(MIT OR (SSPL-1.0 AND Apache-2.0)) AND (MPL-2.0 OR AGPL-3.0-only)"), REVIEW)

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-2.0"), REVIEW)

    def test_unknown_license_fails_closed(self) -> None:
        decision, reason = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("not covered", reason)

    def test_matching_is_case_insensitive_and_denylist_wins(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"mit"})
        self.assertEqual(evaluate_expression(parse_expression("Mit"), policy)[0], DENY)


class InventoryTest(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "certifi", "version": "2024.2.2", "license": "MPL-2.0"},
                {"name": "dual", "version": "1.0", "license": "AGPL-3.0-only OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, REVIEW, ALLOW])
        self.assertEqual([item.name for item in report.by_decision(REVIEW)], ["certifi"])
        self.assertEqual(report.decisions[1].reason, "MPL-2.0 requires copyleft review")

    def test_policy_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "db", "version": "7.0", "license": "SSPL-1.0"},
                {"name": "broken", "version": "0.1", "license": "MIT XOR GPL-2.0-only"},
                {"name": "bare", "version": "0.2"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        denied = {item.name: item.reason for item in report.by_decision(DENY)}
        self.assertEqual(set(denied), {"db", "broken", "bare"})
        self.assertEqual(denied["db"], "SSPL-1.0 is denylisted")
        self.assertIn("malformed license expression", denied["broken"])
        self.assertEqual(denied["bare"], "missing license expression")


if __name__ == "__main__":
    unittest.main()
