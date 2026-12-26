import unittest

from repo_ready.license_gate_d25o6b_185 import (
    Component,
    Conjunction,
    Disjunction,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"SSPL-1.0", "AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))
        self.assertEqual(parse_expression("  GPL-2.0+ "), LicenseTerm("GPL-2.0+"))
        self.assertEqual(
            parse_expression("LicenseRef-acme-internal"), LicenseTerm("LicenseRef-acme-internal")
        )

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction(
                (
                    LicenseTerm("MIT"),
                    Conjunction((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Disjunction(
                (
                    Conjunction((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    LicenseTerm("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            Conjunction(
                (
                    Disjunction((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    Disjunction((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Disjunction(
                (
                    LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"),
                    LicenseTerm("MIT"),
                )
            ),
        )
        self.assertEqual(
            str(parse_expression("Apache-2.0 WITH LLVM-exception")),
            "Apache-2.0 WITH LLVM-exception",
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        self.assertIn(fragment, str(caught.exception))
        self.assertEqual(caught.exception.expression, expression)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assertRejected("MIT Apache-2.0", "unknown operator 'Apache-2.0'")

    def test_invalid_characters(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "invalid character '&'")
        self.assertRejected("MIT, Apache-2.0", "invalid character ','")

    def test_empty_and_dangling_operators(self) -> None:
        self.assertRejected("", "empty license expression")
        self.assertRejected("   ", "empty license expression")
        self.assertRejected("MIT OR", "expected license identifier, found end of expression")
        self.assertRejected("AND MIT", "expected license identifier, found 'AND'")
        self.assertRejected("MIT OR OR Apache-2.0", "expected license identifier, found 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "missing closing parenthesis")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")
        self.assertRejected("()", "expected license identifier, found ')'")
        self.assertRejected("MIT (Apache-2.0)", "unexpected '('")

    def test_malformed_with(self) -> None:
        self.assertRejected("MIT WITH", "expected exception identifier after WITH")
        self.assertRejected("MIT WITH OR", "expected exception identifier after WITH")
        self.assertRejected("(MIT OR ISC) WITH foo", "WITH must directly follow a license identifier")
        self.assertRejected("WITH foo", "expected license identifier, found 'WITH'")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR ISC")
        self.assertEqual(caught.exception.position, 4)

    def test_excessive_nesting_is_rejected(self) -> None:
        self.assertRejected("(" * 100 + "MIT" + ")" * 100, "parentheses nested too deeply")


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("GPL-3.0-only", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("SSPL-1.0", POLICY).decision, "deny")

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")

    def test_unknown_license_fails_closed(self) -> None:
        verdict = evaluate_expression("LicenseRef-mystery", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.reasons, ("LicenseRef-mystery is not on the allowlist",))

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(evaluate_expression("SSPL-1.0 OR MIT", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0-only", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("MIT AND SSPL-1.0", POLICY).decision, "deny")

    def test_nested_precedence_changes_outcome(self) -> None:
        # Without parentheses: MIT OR (Apache-2.0 AND SSPL-1.0) -> MIT is enough.
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND SSPL-1.0", POLICY).decision, "allow")
        # With parentheses: (MIT OR Apache-2.0) AND SSPL-1.0 -> SSPL-1.0 is required.
        verdict = evaluate_expression("(MIT OR Apache-2.0) AND SSPL-1.0", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.reasons, ("SSPL-1.0 is on the denylist",))

    def test_with_exception_entry_takes_precedence(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, "allow")
        self.assertEqual(
            verdict.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0 is on the allowlist",)
        )

    def test_with_exception_falls_back_to_bare_license(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY).decision, "review"
        )
        self.assertEqual(
            evaluate_expression("Apache-2.0 WITH LLVM-exception", POLICY).decision, "allow"
        )

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"}, copyleft_review={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")

    def test_accepts_parsed_expression(self) -> None:
        node = parse_expression("MIT OR GPL-3.0-only")
        self.assertEqual(evaluate_expression(node, POLICY).decision, "allow")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause"),
                Component("dual", "1.0", "GPL-3.0-only OR MIT"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow"] * 3)

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("readline", "8.2", "GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        (item,) = report.with_decision("review")
        self.assertEqual(item.component.name, "readline")
        self.assertEqual(item.reasons, ("GPL-3.0-only requires copyleft review",))

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("mongo-thing", "1.0", "SSPL-1.0"),
                Component("readline", "8.2", "GPL-3.0-only"),
                Component("broken", "0.1", "MIT XOR ISC"),
                Component("unlicensed", "0.1", ""),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {item.component.name: item.decision for item in report.decisions}
        self.assertEqual(
            decisions,
            {
                "requests": "allow",
                "mongo-thing": "deny",
                "readline": "review",
                "broken": "deny",
                "unlicensed": "deny",
            },
        )
        broken = next(item for item in report.decisions if item.component.name == "broken")
        self.assertIn("invalid license expression", broken.reasons[0])
        self.assertIn("unknown operator 'XOR'", broken.reasons[0])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
