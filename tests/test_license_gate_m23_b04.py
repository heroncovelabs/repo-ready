import unittest

from repo_ready.license_gate_m23_b04 import (
    ALLOW,
    DENY,
    REVIEW,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Operation,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0", "GPL-3.0-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Operation("OR", (License("MIT"), Operation("AND", (License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0)))")
        self.assertEqual(
            node,
            Operation(
                "AND",
                (
                    Operation("OR", (License("MIT"), License("Apache-2.0"))),
                    Operation("OR", (License("BSD-3-Clause"), License("MPL-2.0"))),
                ),
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0)")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Operation("OR", (License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_syntax_errors(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "MIT AND AND Apache-2.0",
            "()",
            "MIT WITH",
            "MIT WITH (Apache-2.0)",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for expression in malformed:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators(self) -> None:
        for expression in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"]:
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(expression)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_unknown_license_denied(self) -> None:
        result = evaluate_expression("Proprietary-Thing", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertEqual(result.reasons, ("Proprietary-Thing: not in policy",))

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MPL-2.0 AND MIT", POLICY).decision, REVIEW)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MPL-2.0", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(
            evaluate_expression("(MIT OR (AGPL-3.0-only AND Apache-2.0)) AND AGPL-3.0-only", POLICY).decision,
            DENY,
        )

    def test_with_exception_overrides_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, DENY)
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(result.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: allowlisted",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        result = evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(result.decision, REVIEW)
        self.assertEqual(result.reasons, ("GPL-3.0-only WITH GCC-exception-3.1: copyleft requires review",))

    def test_and_reports_all_decisive_terms(self) -> None:
        result = evaluate_expression("AGPL-3.0-only AND MIT AND Unknown-1.0", POLICY)
        self.assertEqual(result.reasons, ("AGPL-3.0-only: denylisted", "Unknown-1.0: not in policy"))


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "review-me", "version": "2.0", "license": "LGPL-2.1-only"},
                {"name": "blocked", "version": "3.0", "license": "AGPL-3.0-only AND MIT"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "5.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["review-me"].decision, REVIEW)
        self.assertEqual(decisions["blocked"].decision, DENY)
        self.assertEqual(decisions["blocked"].reasons, ("AGPL-3.0-only: denylisted",))
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("unknown operator 'XOR'", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertEqual(decisions["missing"].expression, "")

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "version": "1", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
