import unittest

from repo_ready.license_gate_d24a6_016 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
    allowed_exceptions=frozenset({"Classpath-exception-2.0"}),
)


class TestParse(unittest.TestCase):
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
        node = parse_expression("((MIT AND (Apache-2.0 OR GPL-2.0-only)))")
        self.assertEqual(node, And((License("MIT"), Or((License("Apache-2.0"), License("GPL-2.0-only"))))))
        self.assertEqual(str(node), "MIT AND (Apache-2.0 OR GPL-2.0-only)")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            And((License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        self.assertIn(message, str(caught.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lower_case_operator(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "end of expression")
        self.assert_rejected("OR MIT", "found 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "missing ')'")
        self.assert_rejected("MIT)", "unbalanced ')'")
        self.assert_rejected("()", "found ')'")

    def test_with_requires_single_license(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0) WITH Classpath-exception-2.0", "WITH must follow")
        self.assert_rejected("GPL-2.0-only WITH", "license exception")

    def test_invalid_character(self) -> None:
        self.assert_rejected("MIT / Apache-2.0", "unexpected character '/'")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_or_picks_most_favourable(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, "allow")

    def test_and_picks_least_favourable(self) -> None:
        result = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertEqual(result.decision, "review")
        self.assertEqual(result.reasons, ("MIT: on allowlist", "GPL-2.0-only: requires copyleft review"))

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND AGPL-3.0-only", POLICY).decision, "deny")

    def test_unlisted_license_is_denied(self) -> None:
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertIn("not on any policy list", result.reasons[0])

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")

    def test_allowed_exception_uses_base_license(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.decision, "review")

    def test_unknown_exception_is_denied(self) -> None:
        result = evaluate_expression("Apache-2.0 WITH LLVM-exception", POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertIn("exception LLVM-exception not allowed", result.reasons[0])

    def test_full_with_term_overrides_base_license(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            copyleft_review=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy).decision, "allow"
        )

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)

    def test_copyleft_review(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "MIT AND LGPL-2.1-only"}], POLICY)
        self.assertEqual(report.decisions[0].decision, "review")
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "bad", "version": "2.0", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "3.0", "license": "MIT XOR Apache-2.0"},
                {"name": "unlicensed", "version": "4.0"},
            ],
            POLICY,
        )
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["bad"].decision, "deny")
        self.assertEqual(decisions["bad"].reasons, ("AGPL-3.0-only: on denylist",))
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("invalid expression: unknown operator 'XOR'", decisions["broken"].reasons[0])
        self.assertEqual(decisions["unlicensed"].decision, "deny")
        self.assertEqual(decisions["unlicensed"].reasons, ("missing license expression",))
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
