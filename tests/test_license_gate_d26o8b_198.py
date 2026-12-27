import unittest

from repo_ready.license_gate_d26o8b_198 import (
    And,
    Decision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


def decide(expression: str) -> Decision:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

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
        self.assertEqual(
            parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)))"),
            And((License("MIT"), Or((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_or_later_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            And((License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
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
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in (
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT Apache-2.0",
            "(MIT XOR Apache-2.0)",
            "BSD-3-Clause AND (MIT or Apache-2.0)",
        ):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertIs(decide("MIT"), Decision.ALLOW)
        self.assertIs(decide("mit"), Decision.ALLOW)
        self.assertIs(decide("MPL-2.0"), Decision.REVIEW)
        self.assertIs(decide("AGPL-3.0-only"), Decision.DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertIs(decide("WTFPL"), Decision.DENY)

    def test_or_picks_least_restrictive(self) -> None:
        self.assertIs(decide("AGPL-3.0-only OR MIT"), Decision.ALLOW)
        self.assertIs(decide("AGPL-3.0-only OR MPL-2.0"), Decision.REVIEW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertIs(decide("MIT AND MPL-2.0"), Decision.REVIEW)
        self.assertIs(decide("MIT AND AGPL-3.0-only"), Decision.DENY)

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertIs(decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), Decision.ALLOW)
        self.assertIs(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), Decision.DENY)
        self.assertIs(decide("AGPL-3.0-only AND (MIT OR (MPL-2.0 AND Apache-2.0))"), Decision.DENY)
        self.assertIs(decide("AGPL-3.0-only OR (MPL-2.0 AND (BSD-3-Clause OR WTFPL))"), Decision.REVIEW)

    def test_with_exception_uses_full_term_first(self) -> None:
        self.assertIs(decide("GPL-2.0-only"), Decision.DENY)
        self.assertIs(decide("GPL-2.0-only WITH Classpath-exception-2.0"), Decision.ALLOW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertIs(decide("GPL-2.0-only WITH GCC-exception-2.0"), Decision.DENY)
        self.assertIs(decide("LGPL-2.1-only WITH GCC-exception-2.0"), Decision.REVIEW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        decision, reasons = evaluate_expression(parse_expression("MIT"), policy)
        self.assertIs(decision, Decision.DENY)
        self.assertEqual(reasons, ("MIT: denylisted",))

    def test_reasons_follow_chosen_branches(self) -> None:
        _, reasons = evaluate_expression(parse_expression("AGPL-3.0-only OR (MIT AND MPL-2.0)"), POLICY)
        self.assertEqual(reasons, ("MIT: allowlisted", "MPL-2.0: copyleft, needs review"))


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertIs(report.outcome, Decision.ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [Decision.ALLOW, Decision.ALLOW])

    def test_policy_fails_on_denied_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "lib", "version": "2.0", "license": "MPL-2.0"},
                {"name": "bad", "version": "3.0", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertIs(report.outcome, Decision.DENY)
        self.assertEqual(
            report.to_dict(),
            {
                "outcome": "deny",
                "passed": False,
                "components": [
                    {"name": "ok", "version": "1.0", "expression": "MIT", "decision": "allow", "reasons": ["MIT: allowlisted"]},
                    {
                        "name": "lib",
                        "version": "2.0",
                        "expression": "MPL-2.0",
                        "decision": "review",
                        "reasons": ["MPL-2.0: copyleft, needs review"],
                    },
                    {
                        "name": "bad",
                        "version": "3.0",
                        "expression": "AGPL-3.0-only",
                        "decision": "deny",
                        "reasons": ["AGPL-3.0-only: denylisted"],
                    },
                ],
            },
        )

    def test_copyleft_review_blocks_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "LGPL-2.1-only"}], POLICY)
        self.assertIs(report.outcome, Decision.REVIEW)
        self.assertFalse(report.passed)

    def test_malformed_and_missing_licenses_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "version": "1.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "1.0"},
                {"name": "typed", "version": "1.0", "license": 42},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [Decision.DENY] * 3)
        self.assertTrue(report.decisions[0].reasons[0].startswith("malformed expression: unknown operator"))
        self.assertEqual(report.decisions[1].reasons, ("missing license expression",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
