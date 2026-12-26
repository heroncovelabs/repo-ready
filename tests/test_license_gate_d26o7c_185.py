import unittest

from repo_ready.license_gate_d26o7c_185 import (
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
    allow={"MIT", "Apache-2.0", "BSD-3-Clause"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
    allowed_exceptions={"Classpath-exception-2.0"},
)


def decide(text):
    return evaluate_expression(parse_expression(text), POLICY)[0]


class ParseTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self):
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), And(License("ISC"), License("Zlib"))),
            ),
        )

    def test_with_exception(self):
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_syntax_errors_raise_dedicated_error(self):
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT && Apache-2.0",
            "MIT WITH",
            "MIT WITH (Apache-2.0)",
            "MIT Apache-2.0",
        ]:
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_non_string_rejected(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)


class EvaluateTests(unittest.TestCase):
    def test_or_picks_most_permissive(self):
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(decide("AGPL-3.0-only OR GPL-2.0-only"), "review")

    def test_and_imposes_most_restrictive(self):
        self.assertEqual(decide("MIT AND GPL-2.0-only"), "review")
        self.assertEqual(decide("MIT AND SSPL-1.0"), "deny")

    def test_nested_precedence_changes_outcome(self):
        self.assertEqual(decide("MIT OR Apache-2.0 AND SSPL-1.0"), "allow")
        self.assertEqual(decide("(MIT OR Apache-2.0) AND SSPL-1.0"), "deny")

    def test_allowed_exception_lifts_review(self):
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), "review")

    def test_exception_does_not_lift_denylist(self):
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_unknown_license_fails_closed(self):
        self.assertEqual(decide("LicenseRef-Custom"), "deny")

    def test_identifiers_match_case_insensitively(self):
        self.assertEqual(decide("mit"), "allow")


class InventoryTests(unittest.TestCase):
    def test_policy_pass(self):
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

    def test_policy_fail_with_per_component_decisions(self):
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "SSPL-1.0"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertIn("needs review", decisions["copyleft"].reasons[0])
        self.assertEqual(decisions["banned"].decision, "deny")
        self.assertIn("denylisted", decisions["banned"].reasons[0])
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("unknown operator", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].decision, "deny")
        self.assertEqual([d.name for d in report.by_decision("deny")], ["banned", "broken", "missing"])

    def test_review_only_inventory_does_not_pass(self):
        report = evaluate_inventory([{"name": "gpl", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
