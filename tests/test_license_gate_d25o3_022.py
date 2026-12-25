import unittest

from repo_ready.license_gate_d25o3_022 import (
    And,
    ComponentDecision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    With,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("  GPL-2.0+  "), License("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or((And((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((With(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT / Apache-2.0",
            "MIT & Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
        ]
        for expression in malformed:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operator_message(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, "deny")

    def test_unknown_license_fails_closed(self) -> None:
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertIn("not on any policy list", result.reason)

    def test_or_picks_most_permissive_and_picks_most_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, "allow")
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("MIT AND SSPL-1.0", POLICY).decision, "deny")

    def test_nested_precedence_changes_outcome(self) -> None:
        # MIT OR (Apache-2.0 AND SSPL-1.0): MIT alone suffices.
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND SSPL-1.0", POLICY).decision, "allow")
        # (MIT OR Apache-2.0) AND SSPL-1.0: SSPL is unavoidable.
        result = evaluate_expression("(MIT OR Apache-2.0) AND SSPL-1.0", POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertEqual(result.reason, "SSPL-1.0 is on the denylist")

    def test_with_exception_listed_as_a_whole(self) -> None:
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.decision, "allow")
        self.assertIn("Classpath-exception-2.0", result.reason)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY).decision, "review")
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", POLICY).decision, "allow")

    def test_accepts_parsed_tree(self) -> None:
        node = parse_expression("LGPL-2.1-only OR MPL-2.0")
        self.assertEqual(evaluate_expression(node, POLICY).decision, "review")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR OR Apache-2.0", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause"},
                {"name": "dual", "license": "MIT OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow"] * 3)

    def test_policy_review(self) -> None:
        report = evaluate_inventory([{"name": "certifi", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(
            report.decisions[0],
            ComponentDecision("certifi", "MPL-2.0", "review", "MPL-2.0 requires copyleft review"),
        )

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "MIT AND AGPL-3.0-only"},
                {"name": "mystery", "license": "Unknown-1.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions, {"ok": "allow", "copyleft": "review", "banned": "deny", "mystery": "deny"}
        )

    def test_malformed_or_missing_expression_is_denied(self) -> None:
        report = evaluate_inventory(
            [{"name": "broken", "license": "MIT XOR ISC"}, {"name": "missing"}, {"name": "null", "license": None}],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        for decision in report.decisions:
            with self.subTest(name=decision.name):
                self.assertEqual(decision.decision, "deny")
                self.assertIn("invalid license expression", decision.reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
