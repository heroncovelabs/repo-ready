import unittest

from repo_ready.license_gate_d26o8a_010 import (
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
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denylist={"AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
    allowed_exceptions={"Classpath-exception-2.0"},
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR 0BSD)))"),
            And(License("MIT"), Or(License("ISC"), License("0BSD"))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-custom"),
            And(License("GPL-2.0+"), License("LicenseRef-custom")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT Apache-2.0",
            "MIT & Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT and Apache-2.0")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_option(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), "allow")

    def test_and_picks_worst_option(self) -> None:
        self.assertEqual(decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), "deny")

    def test_precedence_affects_decision(self) -> None:
        self.assertEqual(decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), "allow")
        self.assertEqual(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), "deny")

    def test_with_allowed_exception_keeps_license_decision(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "review")
        self.assertEqual(decide("Apache-2.0 WITH Classpath-exception-2.0"), "allow")

    def test_with_unknown_exception_is_denied(self) -> None:
        self.assertEqual(decide("MIT WITH Bogus-exception"), "deny")

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(decide("WTFPL"), "deny")

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(decide("mit OR apache-2.0"), "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})
        self.assertEqual(evaluate_expression(License("MIT"), policy)[0], "deny")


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
        self.assertEqual(report.status, "pass")
        self.assertEqual([c.decision for c in report.components], ["allow", "allow"])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT AND (Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        decisions = {c.name: c.decision for c in report.components}
        self.assertEqual(
            decisions,
            {"ok": "allow", "copyleft": "review", "banned": "deny", "broken": "deny", "missing": "deny"},
        )
        broken = report.components[3]
        self.assertIn("invalid license expression", broken.reasons[0])
        self.assertIn("denylisted", report.components[2].reasons[0])

    def test_review_status_when_only_copyleft(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "MIT AND GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.components[0].reasons, ("GPL-2.0-only requires copyleft review",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
