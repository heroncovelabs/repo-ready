import unittest

from repo_ready.license_gate_d25o1_041 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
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
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only AND ISC))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or(
                        (
                            License("BSD-3-Clause"),
                            And((License("GPL-2.0-only"), License("ISC"))),
                        )
                    ),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(message, str(context.exception))

    def test_empty_expression(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_unexpected_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "missing ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_missing_operands(self) -> None:
        self.assert_rejected("MIT AND", "expected license identifier at end")
        self.assert_rejected("OR MIT", "expected license identifier")
        self.assert_rejected("()", "expected license identifier")
        self.assert_rejected("GPL-2.0-only WITH", "expected exception identifier")

    def test_with_after_parenthesized_group(self) -> None:
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", "unexpected 'WITH'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def decision(self, expression: str) -> str:
        return evaluate_expression(expression, POLICY).decision

    def test_single_terms(self) -> None:
        self.assertEqual(self.decision("MIT"), "allow")
        self.assertEqual(self.decision("GPL-2.0-only"), "review")
        self.assertEqual(self.decision("AGPL-3.0-only"), "deny")
        self.assertEqual(self.decision("WTFPL"), "deny")

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(self.decision("mit"), "allow")

    def test_and_takes_most_restrictive(self) -> None:
        self.assertEqual(self.decision("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(self.decision("MIT AND AGPL-3.0-only"), "deny")

    def test_or_takes_least_restrictive(self) -> None:
        self.assertEqual(self.decision("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(self.decision("AGPL-3.0-only OR LGPL-2.1-only"), "review")

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decision("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(self.decision("(MIT OR AGPL-3.0-only) AND GPL-2.0-only"), "review")
        self.assertEqual(self.decision("(MIT OR Apache-2.0) AND (AGPL-3.0-only OR WTFPL)"), "deny")

    def test_with_exception_full_term_overrides_base_license(self) -> None:
        evaluation = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(evaluation.decision, "allow")
        self.assertEqual(
            evaluation.causes, (("GPL-2.0-only WITH Classpath-exception-2.0", "allowlist"),)
        )

    def test_with_unlisted_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(self.decision("GPL-2.0-only WITH Bison-exception-2.2"), "review")
        self.assertEqual(self.decision("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).causes, (("MIT", "denylist"),))

    def test_causes_name_deciding_terms(self) -> None:
        evaluation = evaluate_expression("MIT AND (WTFPL OR AGPL-3.0-only)", POLICY)
        self.assertEqual(
            evaluation.causes, (("WTFPL", "not allowlisted"), ("AGPL-3.0-only", "denylist"))
        )

    def test_accepts_parsed_tree(self) -> None:
        self.assertEqual(evaluate_expression(parse_expression("MIT"), POLICY).decision, "allow")


class TestEvaluateComponents(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_components(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[1].reason, "MIT (allowlist)")

    def test_policy_review(self) -> None:
        report = evaluate_components(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.by_decision("review")], ["b"])
        self.assertEqual(report.decisions[1].reason, "LGPL-2.1-only (copyleft review)")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_components(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "agpl", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "unknown", "version": "3", "license": "WTFPL"},
                {"name": "gpl", "version": "4", "license": "GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("ok", "allow"), ("agpl", "deny"), ("unknown", "deny"), ("gpl", "review")],
        )
        self.assertEqual(report.decisions[1].reason, "AGPL-3.0-only (denylist)")
        self.assertEqual(report.decisions[2].reason, "WTFPL (not allowlisted)")

    def test_malformed_or_missing_license_fails_closed(self) -> None:
        report = evaluate_components(
            [
                {"name": "bad", "license": "MIT XOR Apache-2.0"},
                {"name": "none"},
                {"name": "blank", "license": "  "},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.decision for d in report.decisions], ["deny", "deny", "deny"])
        self.assertIn("malformed license expression: unknown operator", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].reason, "missing license expression")

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_components([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
