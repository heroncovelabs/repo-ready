import unittest

from repo_ready.license_gate_d25o5_058 import (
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
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
    allowed_exceptions=frozenset({"LLVM-exception"}),
)


def _decision(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(parse_expression(expression), policy)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-2.0-only"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (GPL-2.0-only))"),
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("GPL-2.0-only"))),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 WITH LLVM-exception OR MIT"),
            OrExpression((LicenseTerm("Apache-2.0", "LLVM-exception"), LicenseTerm("MIT"))),
        )

    def test_license_refs_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            AndExpression((LicenseTerm("LicenseRef-acme"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "(MIT OR Apache-2.0) WITH LLVM-exception",
            "Apache-2.0 WITH LLVM-exception WITH Other",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, BSD"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(_decision("MIT"), "allow")
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("GPL-3.0-only"), "review")
        self.assertEqual(_decision("AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("WTFPL"), "deny")

    def test_and_or_precedence(self) -> None:
        # MIT OR (AGPL AND Apache) -> MIT is allowed.
        self.assertEqual(_decision("MIT OR AGPL-3.0-only AND Apache-2.0"), "allow")
        # (MIT OR AGPL) AND GPL -> strictest of allow and review.
        self.assertEqual(_decision("(MIT OR AGPL-3.0-only) AND GPL-3.0-only"), "review")
        self.assertEqual(_decision("MIT AND (SSPL-1.0 OR (AGPL-3.0-only AND MIT))"), "deny")

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decision("Apache-2.0 WITH LLVM-exception"), "allow")
        self.assertEqual(_decision("Apache-2.0 WITH Unknown-exception"), "deny")
        policy = LicensePolicy(
            allow=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            copyleft_review=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(_decision("GPL-2.0-only WITH Classpath-exception-2.0", policy), "allow")
        self.assertEqual(_decision("GPL-2.0-only", policy), "review")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(_decision("MIT", policy), "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0", "2.32.0"), Component("six", "MIT OR GPL-3.0-only")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[0].version, "2.32.0")
        self.assertEqual(report.decisions[0].reasons, ("Apache-2.0 is allowlisted",))

    def test_per_component_decisions_and_failure(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("banned", "MIT AND SSPL-1.0"),
                Component("broken", "MIT XOR BSD-3-Clause"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertEqual(decisions["banned"].decision, "deny")
        self.assertEqual(decisions["banned"].reasons, ("SSPL-1.0 is denylisted",))
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("invalid license expression", decisions["broken"].reasons[0])
        self.assertEqual([d.name for d in report.by_decision("deny")], ["banned", "broken"])

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("gpl", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reasons, ("GPL-2.0-only is copyleft and requires review",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
