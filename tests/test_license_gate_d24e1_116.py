import unittest

from repo_ready.license_gate_d24e1_116 import (
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-3.0-only))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction((License("BSD-3-Clause"), License("GPL-3.0-only"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        expression = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expression,
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(expression), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_round_trip_keeps_grouping(self) -> None:
        text = "(MIT OR Apache-2.0) AND BSD-3-Clause"
        self.assertEqual(str(parse_expression(text)), text)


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
            "(MIT) WITH Classpath-exception-2.0",
            "MIT (Apache-2.0)",
            "MIT, Apache-2.0",
            "MIT AND OR Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_most_lenient_option(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, "allow")

    def test_and_picks_strictest_operand(self) -> None:
        verdict = evaluate_expression("MIT AND GPL-3.0-only", POLICY)
        self.assertEqual(verdict.decision, "review")
        self.assertEqual(verdict.reasons, ("GPL-3.0-only requires copyleft review",))

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND Apache-2.0", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY).decision, "deny")

    def test_with_exception_matches_full_form_first(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, "allow"
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, "review")

    def test_with_unlisted_exception_falls_back_to_license(self) -> None:
        verdict = evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(verdict.decision, "review")

    def test_unknown_license_is_denied(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.reasons, ("WTFPL is not in the allowlist",))

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "requests", "license": "Apache-2.0"}, {"name": "attrs", "license": "MIT"}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.outcome, "pass")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_copyleft_component_needs_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "attrs", "license": "MIT"}, {"name": "chardet", "license": "LGPL-2.1-only"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.outcome, "review")
        self.assertEqual(report.decisions[1].reasons, ("LGPL-2.1-only requires copyleft review",))

    def test_denied_malformed_and_missing_components_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "agpl", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "license": ""},
                {"name": "review", "license": "GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.outcome, "fail")
        self.assertFalse(report.passed)
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, "allow")
        self.assertEqual(by_name["agpl"].decision, "deny")
        self.assertEqual(by_name["agpl"].reasons, ("AGPL-3.0-only is denylisted",))
        self.assertEqual(by_name["broken"].decision, "deny")
        self.assertIn("malformed license expression", by_name["broken"].reasons[0])
        self.assertEqual(by_name["missing"].decision, "deny")
        self.assertEqual(by_name["review"].decision, "review")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
