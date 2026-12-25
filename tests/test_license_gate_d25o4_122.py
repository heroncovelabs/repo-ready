import unittest

from repo_ready.license_gate_d25o4_122 import (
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
    allowlist=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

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

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    LicenseTerm("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)))"),
            AndExpression(
                (
                    LicenseTerm("MIT"),
                    OrExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (
                    LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"),
                    LicenseTerm("MIT"),
                )
            ),
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT",
            "MIT)",
            "()",
            "MIT AND AND Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
        ):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "(MIT NOT BSD-3-Clause)"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence(self) -> None:
        # AND binds tighter: MIT OR (AGPL AND Apache) -> allow.
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), ALLOW)
        # Parentheses force the AND over the OR result -> deny.
        self.assertEqual(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(MPL-2.0 OR (SSPL-1.0 AND MIT)) AND Apache-2.0"), REVIEW)

    def test_with_exception_matches_exact_term_first(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-2.0"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_unknown_license_fails_closed(self) -> None:
        decision, reason = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("not covered", reason)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "MIT OR BSD-3-Clause"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[1].decision, REVIEW)
        self.assertIn("copyleft review", report.decisions[1].reason)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "bad", "version": "2.0", "license": "SSPL-1.0"},
                {"name": "broken", "version": "3.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "4.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertEqual(by_name["bad"].decision, DENY)
        self.assertIn("denylisted", by_name["bad"].reason)
        self.assertEqual(by_name["broken"].decision, DENY)
        self.assertIn("malformed", by_name["broken"].reason)
        self.assertEqual(by_name["missing"].decision, DENY)
        self.assertEqual(by_name["missing"].reason, "no license declared")

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
