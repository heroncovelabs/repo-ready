import unittest

from repo_ready.license_gate_d27o9b_198 import (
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
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    review=["GPL-2.0-only", "LGPL-2.1-or-later"],
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or(And(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Internal AND GPL-2.0+"),
            And(License("LicenseRef-Internal"), License("GPL-2.0+")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT Apache-2.0",
            "MIT, Apache-2.0",
            "MIT AND AND Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Or Apache-2.0", "MIT with X"]:
            with self.subTest(text=text), self.assertRaisesRegex(LicenseExpressionError, "operator"):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_most_lenient(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, "allow")

    def test_and_picks_strictest(self) -> None:
        verdict = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertEqual(verdict.decision, "review")
        self.assertEqual(verdict.reasons, ("GPL-2.0-only requires copyleft review",))

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND AGPL-3.0-only", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY).decision, "deny")

    def test_with_exception_matches_full_term(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, "allow")

    def test_unlisted_exception_falls_back_to_base_license(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, "review")

    def test_unknown_license_is_denied(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertIn("not on the allowlist", verdict.reasons[0])

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allow=["MIT"], deny=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory([{"name": "chardet", "license": "LGPL-2.1-or-later"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "GPL-2.0-only"},
                {"name": "banned", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT AND (Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {"ok": "allow", "copyleft": "review", "banned": "deny", "broken": "deny", "missing": "deny"},
        )
        self.assertEqual([d.name for d in report.by_decision("deny")], ["banned", "broken", "missing"])
        broken = report.by_decision("deny")[1]
        self.assertIn("invalid license expression", broken.reasons[0])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
