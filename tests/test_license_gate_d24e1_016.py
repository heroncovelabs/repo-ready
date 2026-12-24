import unittest

from repo_ready.license_gate_d24e1_016 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (Apache-2.0 OR MPL-2.0)))"),
            And((License("MIT"), Or((License("Apache-2.0"), License("MPL-2.0"))))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        self.assertIn(message, str(context.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator")

    def test_lower_case_operator(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "must be upper case")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced ')'")
        self.assert_rejected("()", "expected a license identifier")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end")
        self.assert_rejected("OR MIT", "expected a license identifier")

    def test_with_requires_single_license(self) -> None:
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", "WITH must follow")
        self.assert_rejected("GPL-2.0-only WITH", "unexpected end")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, "deny")

    def test_unlisted_license_is_denied(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.basis, ("WTFPL (not allowlisted)",))

    def test_and_takes_worst(self) -> None:
        verdict = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.basis, ("AGPL-3.0-only (denylist)",))

    def test_or_takes_best(self) -> None:
        verdict = evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY)
        self.assertEqual(verdict.decision, "review")
        self.assertEqual(verdict.basis, ("MPL-2.0 (copyleft review)",))

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND AGPL-3.0-only", POLICY).decision, "deny")

    def test_nested_expression(self) -> None:
        verdict = evaluate_expression("(MIT AND (SSPL-1.0 OR (Apache-2.0 AND BSD-3-Clause)))", POLICY)
        self.assertEqual(verdict.decision, "allow")
        self.assertEqual(
            verdict.basis,
            ("MIT (allowlist)", "Apache-2.0 (allowlist)", "BSD-3-Clause (allowlist)"),
        )

    def test_with_exception_matches_whole_term_first(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, "allow")
        self.assertEqual(verdict.basis, ("GPL-2.0-only WITH Classpath-exception-2.0 (allowlist)",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY).decision, "review")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")

    def test_accepts_parsed_tree(self) -> None:
        self.assertEqual(evaluate_expression(License("Apache-2.0"), POLICY).decision, "allow")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause"),
                Component("dual", "1.0", "MIT OR GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow", "allow"])
        self.assertEqual(report.decisions[2].reason, "MIT (allowlist)")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "2.0", "LGPL-2.1-or-later"),
                Component("server", "3.0", "MIT AND AGPL-3.0-only"),
                Component("broken", "4.0", "MIT XOR Apache-2.0"),
                Component("unlicensed", "5.0", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [
                ("ok", "allow"),
                ("copyleft", "review"),
                ("server", "deny"),
                ("broken", "deny"),
                ("unlicensed", "deny"),
            ],
        )
        self.assertEqual(report.decisions[1].reason, "LGPL-2.1-or-later (copyleft review)")
        self.assertEqual(report.decisions[2].reason, "AGPL-3.0-only (denylist)")
        self.assertIn("malformed license expression", report.decisions[3].reason)
        self.assertEqual(report.decisions[4].reason, "missing license expression")
        self.assertEqual([d.name for d in report.by_decision("deny")], ["server", "broken", "unlicensed"])

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("lib", "1.0", "MPL-2.0")], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
