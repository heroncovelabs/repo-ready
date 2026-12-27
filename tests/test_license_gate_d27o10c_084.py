import unittest

from repo_ready.license_gate_d27o10c_084 import (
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
    allowlist=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class ParseExpressionTests(unittest.TestCase):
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

    def test_with_exception_binds_to_license(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
            "MIT/Apache-2.0",
        ]
        for text in malformed:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_are_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class EvaluateExpressionTests(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)

    def test_and_imposes_most_restrictive(self) -> None:
        verdict = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(verdict.licenses, ("GPL-2.0-only",))

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR Apache-2.0 AND AGPL-3.0-only", POLICY).decision, ALLOW
        )
        self.assertEqual(
            evaluate_expression("(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY).decision, DENY
        )

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision,
            ALLOW,
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY).decision, REVIEW
        )

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL", POLICY).decision, DENY)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit AND apache-2.0", POLICY).decision, ALLOW)


class EvaluateInventoryTests(unittest.TestCase):
    def test_gate_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR MIT")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("banned", "AGPL-3.0-only"),
                Component("broken", "MIT OR"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertIn("copyleft review", decisions["copyleft"].reason)
        self.assertEqual(decisions["banned"].decision, DENY)
        self.assertIn("AGPL-3.0-only", decisions["banned"].reason)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression", decisions["broken"].reason)
        self.assertEqual([item.name for item in report.by_decision(DENY)], ["banned", "broken"])

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        report = evaluate_inventory([Component("pkg", "MIT")], policy)
        self.assertEqual(report.decisions[0].decision, DENY)


if __name__ == "__main__":
    unittest.main()
