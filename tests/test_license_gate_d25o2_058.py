import unittest

from repo_ready.license_gate_d25o2_058 import (
    ALLOW,
    DENY,
    REVIEW,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    Operation,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"},
)


class ParseTest(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0+"))
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-acme"),
            LicenseTerm("DocumentRef-spdx:LicenseRef-acme"),
        )

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only")
        self.assertEqual(
            node,
            Operation(
                "OR",
                (
                    LicenseTerm("MIT"),
                    Operation("AND", (LicenseTerm("Apache-2.0"), LicenseTerm("GPL-2.0-only"))),
                ),
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))")
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))")
        self.assertEqual(node.operator, "AND")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Operation(
                "OR",
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT")),
            ),
        )


class SyntaxErrorTest(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "unexpected end")
        self.assert_rejected("MIT)", "unbalanced")
        self.assert_rejected("()", "expected license identifier")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assert_rejected("(MIT Apache-2.0)", "unknown operator 'Apache-2.0'")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT OR", "unexpected end")
        self.assert_rejected("AND MIT", "expected license identifier")
        self.assert_rejected("MIT OR OR Apache-2.0", "expected license identifier")

    def test_bad_with_clause(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "unexpected end")
        self.assert_rejected("GPL-2.0-only WITH (MIT)", "expected exception")
        self.assert_rejected("MIT WITH A WITH B", "unknown operator 'WITH'")

    def test_invalid_characters(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unknown operator '&'")
        self.assert_rejected("MIT OR &", "invalid license identifier '&'")
        self.assert_rejected("MIT/Apache-2.0", "invalid license identifier")

    def test_non_string(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class EvaluateTest(unittest.TestCase):
    def test_or_picks_best_option(self) -> None:
        verdict = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.terms, (LicenseTerm("MIT"),))

    def test_and_picks_worst_option(self) -> None:
        verdict = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(verdict.terms, (LicenseTerm("MPL-2.0"),))

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).decision, ALLOW)
        self.assertEqual(
            evaluate_expression("(MIT OR SSPL-1.0) AND SSPL-1.0", POLICY).decision, DENY
        )
        self.assertEqual(
            evaluate_expression("(MIT OR SSPL-1.0) AND (MPL-2.0 OR AGPL-3.0-only)", POLICY).decision,
            REVIEW,
        )

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, ALLOW
        )
        # Unlisted exceptions fall back to the bare license.
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY).decision, REVIEW
        )

    def test_case_insensitive_identifiers(self) -> None:
        self.assertEqual(evaluate_expression("mit AND apache-2.0", POLICY).decision, ALLOW)

    def test_unknown_license_fails_closed(self) -> None:
        verdict = evaluate_expression("MIT AND LicenseRef-mystery", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertEqual(verdict.terms, (LicenseTerm("LicenseRef-mystery"),))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_accepts_parsed_tree(self) -> None:
        node = parse_expression("BSD-3-Clause")
        self.assertEqual(evaluate_expression(node, POLICY).decision, ALLOW)


class InventoryTest(unittest.TestCase):
    def test_policy_passes(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause OR AGPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "allowed by BSD-3-Clause")

    def test_policy_fails_with_per_component_decisions(self) -> None:
        components = [
            Component("ok", "1.0", "MIT"),
            Component("copyleft", "2.0", "MIT AND LGPL-2.1-or-later"),
            Component("banned", "3.0", "SSPL-1.0"),
            Component("broken", "4.0", "MIT OR"),
            Component("mystery", "5.0", "LicenseRef-mystery"),
        ]
        report = evaluate_inventory(components, POLICY)

        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            [(d.component.name, d.decision) for d in report.decisions],
            [
                ("ok", ALLOW),
                ("copyleft", REVIEW),
                ("banned", DENY),
                ("broken", DENY),
                ("mystery", DENY),
            ],
        )
        reasons = {d.component.name: d.reason for d in report.decisions}
        self.assertEqual(reasons["copyleft"], "copyleft review required for LGPL-2.1-or-later")
        self.assertEqual(reasons["banned"], "denied or not allowlisted: SSPL-1.0")
        self.assertTrue(reasons["broken"].startswith("invalid license expression:"))
        self.assertEqual(
            [d.component.name for d in report.by_decision(DENY)], ["banned", "broken", "mystery"]
        )

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("lib", "1.0", "MPL-2.0")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
