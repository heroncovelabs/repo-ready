import unittest

from repo_ready.license_gate_d27o9a_098 import (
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
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"SSPL-1.0", "AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"},
)


def _decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (GPL-3.0-only OR BSD-3-Clause))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("GPL-3.0-only"), License("BSD-3-Clause")),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND DocumentRef-x:LicenseRef-y"),
            And(License("GPL-2.0+"), License("DocumentRef-x:LicenseRef-y")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
            "MIT Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_rejected(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "upper case") as context:
            parse_expression("MIT and Apache-2.0")
        self.assertEqual(context.exception.position, 4)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(_decide("mit"), "allow")
        self.assertEqual(_decide("GPL-3.0-only"), "review")
        self.assertEqual(_decide("SSPL-1.0"), "deny")
        self.assertEqual(_decide("WTFPL"), "deny")

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(_decide("SSPL-1.0 OR MIT"), "allow")
        self.assertEqual(_decide("SSPL-1.0 AND MIT"), "deny")
        self.assertEqual(_decide("GPL-3.0-only AND MIT"), "review")

    def test_nested_precedence(self) -> None:
        # MIT OR (SSPL-1.0 AND Apache-2.0) -> allow
        self.assertEqual(_decide("MIT OR SSPL-1.0 AND Apache-2.0"), "allow")
        # (MIT OR SSPL-1.0) AND GPL-3.0-only -> review
        self.assertEqual(_decide("(MIT OR SSPL-1.0) AND GPL-3.0-only"), "review")
        self.assertEqual(
            _decide("(MIT OR (SSPL-1.0 AND (Apache-2.0 OR GPL-3.0-only))) AND AGPL-3.0-only"),
            "deny",
        )

    def test_with_exception_term_overrides_base_license(self) -> None:
        decision, reason = evaluate_expression(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), POLICY
        )
        self.assertEqual(decision, "allow")
        self.assertIn("Classpath-exception-2.0", reason)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(_decide("GPL-3.0-only WITH GCC-exception-3.1"), "review")
        self.assertEqual(_decide("AGPL-3.0-only WITH Some-exception"), "deny")
        self.assertEqual(_decide("WTFPL WITH Some-exception"), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        self.assertEqual(evaluate_expression(License("MIT"), policy)[0], "deny")


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "Apache-2.0", "2.32.0"),
                {"name": "click", "license": "BSD-3-Clause OR SSPL-1.0", "version": "8.1"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])
        self.assertEqual(report.decisions[1].version, "8.1")

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [Component("readline", "GPL-3.0-only"), Component("six", "MIT")], POLICY
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reason, "GPL-3.0-only requires copyleft review")

    def test_policy_fail(self) -> None:
        report = evaluate_inventory(
            [
                Component("six", "MIT"),
                Component("mongo", "SSPL-1.0"),
                Component("mystery", "WTFPL"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.name: (d.decision, d.reason) for d in report.decisions}
        self.assertEqual(decisions["six"], ("allow", "MIT is allowlisted"))
        self.assertEqual(decisions["mongo"], ("deny", "SSPL-1.0 is denylisted"))
        self.assertEqual(decisions["mystery"], ("deny", "WTFPL is not allowlisted"))

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory(
            [Component("odd", "MIT XOR Apache-2.0"), {"name": "unlabelled"}], POLICY
        )
        self.assertEqual(report.status, "fail")
        for decision in report.decisions:
            self.assertEqual(decision.decision, "deny")
            self.assertTrue(decision.reason.startswith("invalid SPDX expression"))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
