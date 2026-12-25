import unittest

from repo_ready.license_gate_d25o4_010 import (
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
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), And(License("ISC"), License("Zlib"))),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT WITH",
            "(MIT) WITH Foo",
            "MIT WITH AND",
            "MIT & Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, "deny")

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).decision, "allow"
        )
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only", POLICY).decision,
            "deny",
        )

    def test_with_exception_can_be_allowlisted(self) -> None:
        evaluation = evaluate_expression("gpl-2.0-only WITH classpath-exception-2.0", POLICY)
        self.assertEqual(evaluation.decision, "allow")
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY).decision,
            "review",
        )

    def test_unlisted_license_is_denied(self) -> None:
        evaluation = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(evaluation.decision, "deny")
        self.assertIn("not in the allowlist", evaluation.reason)


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory([{"name": "chardet", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertIn("copyleft", report.decisions[0].reason)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "agpl", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["agpl"].decision, "deny")
        self.assertIn("denylisted", decisions["agpl"].reason)
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("malformed expression", decisions["broken"].reason)
        self.assertEqual(decisions["missing"].decision, "deny")
        self.assertEqual(decisions["missing"].reason, "no license declared")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
