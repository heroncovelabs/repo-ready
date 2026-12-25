import unittest

from repo_ready.license_gate_d25o5_073 import (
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
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression((LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression(
                        (LicenseTerm("BSD-3-Clause"), AndExpression((LicenseTerm("ISC"), LicenseTerm("Zlib"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpression((LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_lowercase_operators_and_plus_and_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ and LicenseRef-Custom"),
            AndExpression((LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        self.assertIn(fragment, str(context.exception))

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT And Apache-2.0", "unknown operator 'And'")
        self.assertRejected("MIT && Apache-2.0", "unexpected character '&'")

    def test_malformed_expressions(self) -> None:
        self.assertRejected("", "empty expression")
        self.assertRejected("   ", "empty expression")
        self.assertRejected("MIT AND", "unexpected end")
        self.assertRejected("OR MIT", "expected license identifier")
        self.assertRejected("(MIT OR Apache-2.0", "missing ')'")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")
        self.assertRejected("()", "expected license identifier")
        self.assertRejected("MIT WITH", "unexpected end")
        self.assertRejected("MIT WITH (Foo)", "expected exception identifier")
        self.assertRejected("MIT WITH Foo WITH Bar", "unexpected 'WITH'")
        self.assertRejected("MIT++", "invalid license identifier")

    def test_error_is_value_error_with_position(self) -> None:
        with self.assertRaises(ValueError) as context:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(context.exception.position, 4)


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        evaluation = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(evaluation.decision, "allow")
        self.assertEqual([str(t.term) for t in evaluation.terms], ["MIT"])

    def test_and_picks_most_restrictive(self) -> None:
        evaluation = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(evaluation.decision, "deny")
        self.assertEqual(evaluation.reason, "AGPL-3.0-only is on the denylist")

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND AGPL-3.0-only", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY).decision, "deny")

    def test_with_exception_overrides_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, "deny")
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, "allow"
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY).decision, "deny")

    def test_copyleft_requires_review(self) -> None:
        evaluation = evaluate_expression("MIT AND LGPL-2.1-only", POLICY)
        self.assertEqual(evaluation.decision, "review")
        self.assertEqual(evaluation.reason, "LGPL-2.1-only is copyleft and requires review")

    def test_unknown_license_fails_closed(self) -> None:
        evaluation = evaluate_expression("LicenseRef-Mystery", POLICY)
        self.assertEqual(evaluation.decision, "deny")
        self.assertIn("not on the allowlist", evaluation.reason)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0", "2.32.0"), Component("click", "BSD-3-Clause OR MIT")], POLICY
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_denied_component_fails(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("lib", "LGPL-3.0-only"),
                Component("server", "AGPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.component.name: (d.decision, d.reason) for d in report.decisions}
        self.assertEqual(decisions["ok"], ("allow", "MIT is on the allowlist"))
        self.assertEqual(decisions["lib"][0], "review")
        self.assertEqual(decisions["server"], ("deny", "AGPL-3.0-only is on the denylist"))

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("lib", "MPL-2.0")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_malformed_expression_is_denied(self) -> None:
        report = evaluate_inventory([Component("odd", "MIT XOR Apache-2.0")], POLICY)
        self.assertEqual(report.status, "fail")
        self.assertEqual(report.decisions[0].decision, "deny")
        self.assertIn("unknown operator 'XOR'", report.decisions[0].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
