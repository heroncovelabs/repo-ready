import unittest

from repo_ready.license_gate_d25o1_141 import (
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
    allow=frozenset({"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"SSPL-1.0"}),
)


def _decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(parse_expression(expression), policy)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (ISC OR (BSD-2-Clause AND 0BSD))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("ISC"), And((License("BSD-2-Clause"), License("0BSD"))))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT)",
            "()",
            "MIT Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT && Apache-2.0",
            "MIT WITH",
            "MIT WITH (Foo)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "AND",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator_message(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(_decide("mit"), "allow")
        self.assertEqual(_decide("SSPL-1.0"), "deny")
        self.assertEqual(_decide("GPL-3.0-only"), "review")
        self.assertEqual(_decide("Made-Up-1.0"), "deny")

    def test_and_or_combination(self) -> None:
        self.assertEqual(_decide("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(_decide("MIT OR SSPL-1.0"), "allow")
        self.assertEqual(_decide("SSPL-1.0 OR GPL-3.0-only"), "review")
        # AND binds tighter: SSPL-1.0 OR (MIT AND Apache-2.0)
        self.assertEqual(_decide("SSPL-1.0 OR MIT AND Apache-2.0"), "allow")
        self.assertEqual(_decide("(SSPL-1.0 OR MIT) AND SSPL-1.0"), "deny")

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decide("GPL-2.0-only WITH LLVM-exception"), "review")
        self.assertEqual(_decide("SSPL-1.0 WITH Classpath-exception-2.0"), "deny")

    def test_deny_wins_over_allow(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(_decide("MIT", policy), "deny")

    def test_allow_overrides_copyleft_review(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MPL-2.0"}))
        self.assertEqual(_decide("MPL-2.0", policy), "allow")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[1].reasons, ("MIT is on the allowlist",))

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "copyleft", "version": "2", "license": "LGPL-2.1-only"},
                {"name": "banned", "version": "3", "license": "SSPL-1.0"},
                {"name": "broken", "version": "4", "license": "MIT OR"},
                {"name": "missing", "version": "5"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {
                "ok": "allow",
                "copyleft": "review",
                "banned": "deny",
                "broken": "deny",
                "missing": "deny",
            },
        )
        broken = report.decisions[3]
        self.assertTrue(broken.reasons[0].startswith("invalid license expression:"))

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "gpl", "version": "1", "license": "GPL-3.0-or-later"}], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
