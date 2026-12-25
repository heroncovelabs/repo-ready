import unittest

from repo_ready.license_gate_d24e1_179 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"],
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-2.0-or-later)")
        self.assertEqual(
            node,
            Or((And((License("MIT"), Or((License("ISC"), License("Zlib"))))), License("GPL-2.0-or-later"))),
        )
        self.assertEqual(str(node), "MIT AND (ISC OR Zlib) OR GPL-2.0-or-later")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_plus(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            And((License("LicenseRef-acme"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT, Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT | ISC", "MIT ISC"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestSatisfies(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND BSD-3-Clause", ["MIT"]))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND BSD-3-Clause", ["MIT"]))

    def test_with_exception_terms(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, ["gpl-2.0-only with classpath-exception-2.0"]))
        self.assertTrue(satisfies(expression, ["GPL-2.0-only"]))
        self.assertFalse(satisfies("GPL-2.0-only", [expression]))


class TestPolicy(unittest.TestCase):
    def test_allowlisted_passes(self) -> None:
        verdict = evaluate_expression("MIT", POLICY)
        self.assertEqual(verdict.decision, "allow")
        self.assertEqual(verdict.reason, "MIT is allowlisted")

    def test_or_picks_best_option(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, "allow")

    def test_and_picks_worst_operand(self) -> None:
        verdict = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.reason, "AGPL-3.0-only is denylisted")

    def test_nested_precedence_under_policy(self) -> None:
        self.assertEqual(evaluate_expression("SSPL-1.0 OR MIT AND GPL-2.0-only", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("(SSPL-1.0 OR MIT) AND Apache-2.0", POLICY).decision, "allow")

    def test_copyleft_requires_review(self) -> None:
        verdict = evaluate_expression("GPL-3.0-or-later", POLICY)
        self.assertEqual(verdict.decision, "review")
        self.assertIn("copyleft review", verdict.reason)

    def test_with_exception_entry_overrides_base_license(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, "allow"
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY).decision, "review")

    def test_unknown_license_denied(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.reason, "WTFPL is not allowlisted")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allowlist=["MIT"], denylist=["mit"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")


class TestInventory(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_failing_inventory_reports_each_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "copyleft", "version": "2.0", "license": "LGPL-2.1-only"},
                {"name": "banned", "version": "3.0", "license": "SSPL-1.0"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR ISC"},
                {"name": "missing", "version": "5.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("ok", "allow"), ("copyleft", "review"), ("banned", "deny"), ("broken", "deny"), ("missing", "deny")],
        )
        self.assertEqual([d.name for d in report.by_decision("review")], ["copyleft"])
        self.assertTrue(report.decisions[3].reason.startswith("invalid license expression:"))
        self.assertEqual(report.decisions[4].reason, "missing license expression")

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "gpl", "version": "1", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_component_decision_fields(self) -> None:
        decision = evaluate_component({"name": "lib", "version": "0.1", "license": "MIT"}, POLICY)
        self.assertEqual((decision.name, decision.version, decision.expression), ("lib", "0.1", "MIT"))


if __name__ == "__main__":
    unittest.main()
