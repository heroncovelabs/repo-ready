import unittest

from repo_ready.license_gate_d24a6_204 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


def _decisions(components: list[dict[str, str]]) -> dict[str, str]:
    report = evaluate_inventory(components, POLICY)
    return {item.name: item.decision for item in report.decisions}


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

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
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_with_exception_binds_to_license(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And(License("GPL-2.0+"), License("LicenseRef-Custom")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT AND OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT, Apache-2.0",
            "MIT / Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operator_is_rejected(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'NOT'"):
            parse_expression("(MIT NOT Apache-2.0)")

    def test_lowercase_operator_is_rejected(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "uppercase"):
            parse_expression("MIT or Apache-2.0")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate("MIT OR Apache-2.0 AND GPL-3.0-only", accepted))
        self.assertFalse(evaluate("(MIT OR Apache-2.0) AND GPL-3.0-only", accepted))

    def test_nested_and_or(self) -> None:
        expression = "(MIT AND (BSD-3-Clause OR ISC)) OR GPL-3.0-only"
        self.assertTrue(evaluate(expression, {"mit", "isc"}))
        self.assertFalse(evaluate(expression, {"MIT"}))

    def test_with_exception_matches_whole_term_or_base(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate(expression, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT AND", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause AND MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.by_decision("allow")[1].reasons, ("BSD-3-Clause is allowlisted", "MIT is allowlisted"))

    def test_denylisted_component_fails(self) -> None:
        report = evaluate_inventory([{"name": "mongo", "license": "SSPL-1.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, "deny")
        self.assertEqual(report.decisions[0].reasons, ("SSPL-1.0 is denylisted",))

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([{"name": "readline", "license": "GPL-3.0-or-later"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, "review")
        self.assertEqual(report.decisions[0].reasons, ("GPL-3.0-or-later requires copyleft review",))

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        decisions = _decisions(
            [
                {"name": "dual", "license": "AGPL-3.0-only OR MIT"},
                {"name": "combined", "license": "MIT AND AGPL-3.0-only"},
                {"name": "mixed", "license": "MIT AND (LGPL-2.1-only OR SSPL-1.0)"},
                {"name": "precedence", "license": "SSPL-1.0 AND LGPL-2.1-only OR Apache-2.0"},
            ]
        )
        self.assertEqual(
            decisions,
            {"dual": "allow", "combined": "deny", "mixed": "review", "precedence": "allow"},
        )

    def test_with_exception_policy(self) -> None:
        decisions = _decisions(
            [
                {"name": "openjdk", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "other", "license": "GPL-2.0-only WITH Autoconf-exception-2.0"},
                {"name": "agpl", "license": "AGPL-3.0-only WITH Classpath-exception-2.0"},
            ]
        )
        self.assertEqual(decisions, {"openjdk": "allow", "other": "review", "agpl": "deny"})

    def test_unlisted_license_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "odd", "license": "WTFPL"}], POLICY)
        self.assertEqual(report.decisions[0].decision, "deny")
        self.assertEqual(report.decisions[0].reasons, ("WTFPL is not in the allowlist",))

    def test_missing_and_malformed_licenses_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "blank", "license": "  "},
                {"name": "absent"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([item.name for item in report.by_decision("deny")], ["blank", "absent", "broken"])
        self.assertEqual(report.decisions[0].reasons, ("no license declared",))
        self.assertIn("unknown operator 'XOR'", report.decisions[2].reasons[0])
        self.assertEqual(report.decisions[3].decision, "allow")

    def test_policy_matching_is_case_insensitive(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"mit"}))
        report = evaluate_inventory([{"name": "x", "license": "MIT"}], policy)
        self.assertTrue(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
