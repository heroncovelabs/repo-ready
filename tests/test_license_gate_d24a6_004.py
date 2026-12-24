import unittest

from repo_ready.license_gate_d24a6_004 import (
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


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseTerm("GPL-2.0+"))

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

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))
            ),
        )
        self.assertEqual(
            str(parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")),
            "GPL-2.0-only WITH Classpath-exception-2.0",
        )

    def test_document_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            LicenseTerm("DocumentRef-spdx:LicenseRef-custom"),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        self.assertIn(message, str(caught.exception))

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_malformed_expressions(self) -> None:
        self.assertRejected("", "empty license expression")
        self.assertRejected("   ", "empty license expression")
        self.assertRejected("MIT AND", "expected license identifier at position 7")
        self.assertRejected("OR MIT", "expected license identifier but found 'OR'")
        self.assertRejected("(MIT OR Apache-2.0", "unclosed '('")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")
        self.assertRejected("()", "expected license identifier but found ')'")
        self.assertRejected("MIT WITH", "expected exception identifier")
        self.assertRejected("MIT WITH (Foo)", "expected exception identifier but found '('")
        self.assertRejected("MIT WITH A WITH B", "unexpected 'WITH'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def decision(self, expression: str) -> str:
        return evaluate_expression(expression, POLICY).decision

    def test_single_terms(self) -> None:
        self.assertEqual(self.decision("mit"), "allow")
        self.assertEqual(self.decision("GPL-2.0-only"), "review")
        self.assertEqual(self.decision("AGPL-3.0-only"), "deny")
        self.assertEqual(
            evaluate_expression("WTFPL", POLICY).reason, "WTFPL is not on the allowlist"
        )

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(self.decision("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(self.decision("AGPL-3.0-only AND MIT"), "deny")
        self.assertEqual(self.decision("GPL-2.0-only AND MIT"), "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decision("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        self.assertEqual(self.decision("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only"), "review")
        self.assertEqual(
            self.decision("(AGPL-3.0-only OR (GPL-2.0-only AND MIT)) AND Apache-2.0"), "review"
        )

    def test_with_exception_matches_full_term_first(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, "allow")
        self.assertEqual(verdict.reason, "GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted")

    def test_with_exception_falls_back_to_base_license(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Bison-exception-2.2", POLICY)
        self.assertEqual(verdict.decision, "review")
        self.assertEqual(verdict.reason, "GPL-2.0-only requires copyleft review")
        self.assertEqual(self.decision("AGPL-3.0-only WITH Bison-exception-2.2"), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), {"name": "click", "license": "BSD-3-Clause"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory([Component("chardet", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual([d.name for d in report.needs_review], ["chardet"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT OR AGPL-3.0-only"),
                Component("agpl", "AGPL-3.0-only"),
                Component("broken", "MIT XOR Apache-2.0"),
                Component("missing", None),
                Component("gpl", "GPL-2.0-only"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual(
            {d.name: d.decision for d in report.decisions},
            {"ok": "allow", "agpl": "deny", "broken": "deny", "missing": "deny", "gpl": "review"},
        )
        reasons = {d.name: d.reason for d in report.decisions}
        self.assertEqual(reasons["agpl"], "AGPL-3.0-only is denylisted")
        self.assertTrue(reasons["broken"].startswith("invalid license expression: unknown operator"))
        self.assertEqual(reasons["missing"], "no license declared")
        self.assertEqual([d.name for d in report.denied], ["agpl", "broken", "missing"])

    def test_to_dict(self) -> None:
        report = evaluate_inventory([Component("lib", "MIT")], POLICY)
        self.assertEqual(
            report.to_dict(),
            {
                "status": "pass",
                "decisions": [
                    {"name": "lib", "license": "MIT", "decision": "allow", "reason": "MIT is allowlisted"}
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
