import unittest

from repo_ready.license_gate_d27o9a_158 import (
    And,
    Component,
    LicenseExpressionError,
    License,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-3.0-only", "LGPL-2.1-only", "GPL-2.0-only"},
    accepted_exceptions={"LLVM-exception"},
)


def _decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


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
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 WITH LLVM-exception OR MIT"),
            Or((License("Apache-2.0", "LLVM-exception"), License("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Internal AND GPL-2.0+"),
            And((License("LicenseRef-Internal"), License("GPL-2.0+"))),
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
            "MIT WITH (LLVM-exception)",
            "(MIT) WITH LLVM-exception",
            "MIT AND OR Apache-2.0",
            "MIT, Apache-2.0",
            "MIT / Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operator(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_lower_case_operator_rejected(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "upper case") as context:
            parse_expression("MIT or Apache-2.0")
        self.assertEqual(context.exception.position, 4)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(_decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(_decide("AGPL-3.0-only OR GPL-3.0-only"), "review")

    def test_and_picks_most_restrictive(self) -> None:
        self.assertEqual(_decide("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(_decide("MIT AND AGPL-3.0-only"), "deny")

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(_decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), "allow")
        self.assertEqual(_decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decide("MIT AND (AGPL-3.0-only OR (SSPL-1.0 OR Apache-2.0))"), "allow")

    def test_with_exception_listed_as_a_whole(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")

    def test_with_accepted_exception_uses_base_license(self) -> None:
        self.assertEqual(_decide("Apache-2.0 WITH LLVM-exception"), "allow")
        self.assertEqual(_decide("GPL-2.0-only WITH LLVM-exception"), "review")

    def test_with_unaccepted_exception_denied(self) -> None:
        decision, reason = evaluate_expression(
            parse_expression("MIT WITH Bison-exception-2.2"), POLICY
        )
        self.assertEqual(decision, "deny")
        self.assertIn("Bison-exception-2.2", reason)

    def test_unknown_license_fails_closed(self) -> None:
        decision, reason = evaluate_expression(parse_expression("Zlib"), POLICY)
        self.assertEqual(decision, "deny")
        self.assertIn("not on the allowlist", reason)

    def test_identifiers_case_insensitive(self) -> None:
        self.assertEqual(_decide("mit AND apache-2.0"), "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"MIT"})
        self.assertEqual(evaluate_expression(License("MIT"), policy)[0], "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), {"name": "click", "license": "BSD-3-Clause OR MIT"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.name for d in report.decisions], ["requests", "click"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [Component("ok", "MIT"), Component("readline", "GPL-3.0-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        (flagged,) = report.by_decision("review")
        self.assertEqual(flagged.name, "readline")
        self.assertEqual(flagged.reason, "GPL-3.0-only requires copyleft review")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("mongo", "SSPL-1.0"),
                Component("broken", "MIT AND (Apache-2.0"),
                Component("unlicensed", None),
                {"name": "lgpl", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {"ok": "allow", "mongo": "deny", "broken": "deny", "unlicensed": "deny", "lgpl": "review"},
        )
        reasons = {d.name: d.reason for d in report.decisions}
        self.assertEqual(reasons["mongo"], "SSPL-1.0 is denylisted")
        self.assertTrue(reasons["broken"].startswith("invalid expression:"))
        self.assertEqual(reasons["unlicensed"], "no license declared")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
