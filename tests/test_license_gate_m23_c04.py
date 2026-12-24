import unittest

from repo_ready.license_gate_m23_c04 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause"],
    denylist=["AGPL-3.0-only"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-only"],
    approved_exceptions=["Classpath-exception-2.0"],
)


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Or(License("MIT"), And(License("Apache-2.0"), License("GPL-2.0-only"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("GPL-2.0-only")),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Internal AND GPL-2.0+"),
            And(License("LicenseRef-Internal"), License("GPL-2.0+")),
        )

    def test_syntax_errors(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
            "M!T",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT / Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)


class TestEvaluate(unittest.TestCase):
    def test_or_picks_most_favourable(self) -> None:
        decision, _ = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(decision, "allow")

    def test_and_picks_least_favourable(self) -> None:
        decision, terms = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertEqual(decision, "review")
        self.assertEqual([t.decision for t in terms], ["allow", "review"])

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND AGPL-3.0-only", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY)[0], "deny")

    def test_approved_exception_allows_copyleft(self) -> None:
        decision, terms = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(decision, "allow")
        self.assertEqual(terms[0].term, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_unapproved_exception_still_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)[0], "review")

    def test_exception_does_not_lift_denylist(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY)[0], "deny")

    def test_unknown_license_is_denied(self) -> None:
        decision, terms = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision, "deny")
        self.assertEqual(terms[0].reason, "not on any list")

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY)[0], "allow")
        direct = LicensePolicy(allowlist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", direct)[0], "allow")


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "requests", "license": "Apache-2.0"}, {"name": "click", "license": "BSD-3-Clause OR MIT"}],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "requests", "license": "Apache-2.0"}, {"name": "chardet", "license": "LGPL-2.1-only"}],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "review"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "agpl", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR GPL-2.0-only"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, "allow")
        self.assertEqual(by_name["agpl"].decision, "deny")
        self.assertEqual(by_name["agpl"].terms[0].reason, "on denylist")
        self.assertEqual(by_name["broken"].decision, "deny")
        self.assertIn("unknown operator", by_name["broken"].error)
        self.assertEqual(by_name["missing"].decision, "deny")
        self.assertIsNotNone(by_name["missing"].error)

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
