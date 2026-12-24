import unittest

from repo_ready.license_gate_d24e1_040 import (
    And,
    ComponentDecision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("  GPL-2.0+ "), License("GPL-2.0+"))
        self.assertEqual(parse_expression("LicenseRef-acme"), License("LicenseRef-acme"))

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

    def test_operators_are_left_associative(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND ISC AND Zlib"),
            And(And(License("MIT"), License("ISC")), License("Zlib")),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )
        self.assertEqual(
            str(License("GPL-2.0-only", "Classpath-exception-2.0")),
            "GPL-2.0-only WITH Classpath-exception-2.0",
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "(MIT Apache-2.0)",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
        ):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT | ISC", "MIT, ISC", "MIT and ISC", "MIT or ISC"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluateExpression(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY), "allow")
        self.assertEqual(evaluate_expression("mit", POLICY), "allow")
        self.assertEqual(evaluate_expression("GPL-3.0-only", POLICY), "review")
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY), "deny")

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(evaluate_expression("LicenseRef-mystery", POLICY), "deny")

    def test_or_picks_most_lenient_and_picks_strictest(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY), "allow")
        self.assertEqual(evaluate_expression("AGPL-3.0-only AND MIT", POLICY), "deny")
        self.assertEqual(evaluate_expression("GPL-3.0-only AND MIT", POLICY), "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        # Without parentheses: MIT OR (Apache-2.0 AND SSPL-1.0) -> MIT allowed.
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND SSPL-1.0", POLICY), "allow")
        # With parentheses: (MIT OR Apache-2.0) AND SSPL-1.0 -> SSPL denied.
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND SSPL-1.0", POLICY), "deny")
        self.assertEqual(
            evaluate_expression("(GPL-3.0-only OR (MIT AND (SSPL-1.0 OR BSD-3-Clause))) AND ISC", POLICY),
            "deny",
        )
        self.assertEqual(
            evaluate_expression("(GPL-3.0-only OR (MIT AND (SSPL-1.0 OR BSD-3-Clause))) AND Apache-2.0", POLICY),
            "allow",
        )

    def test_with_exception_terms(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), "allow")
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH LLVM-exception", POLICY), "review")
        self.assertEqual(evaluate_expression("MIT WITH LLVM-exception", POLICY), "allow")
        policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"MIT WITH Bad-exception"}))
        self.assertEqual(evaluate_expression("MIT WITH Bad-exception", policy), "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy), "deny")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT XOR ISC", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "click": "BSD-3-Clause", "attrs": "MIT"}, POLICY)
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.component for d in report.decisions], ["attrs", "click", "requests"])
        self.assertEqual(report.decisions[0].reason, "allowed by MIT")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory({}, POLICY).passed)

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory({"attrs": "MIT", "readline": "GPL-3.0-only OR LGPL-2.1-only"}, POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.components_with("review"), ("readline",))
        self.assertEqual(
            report.decisions[1].reason,
            "copyleft review required for GPL-3.0-only, LGPL-2.1-only",
        )

    def test_denied_and_malformed_components_fail(self) -> None:
        report = evaluate_inventory(
            {
                "attrs": "MIT",
                "mongo": "SSPL-1.0 AND MIT",
                "broken": "MIT OR (Apache-2.0",
                "mystery": "LicenseRef-mystery",
                "gpl": "GPL-3.0-only",
            },
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        self.assertEqual(report.components_with("deny"), ("broken", "mongo", "mystery"))
        self.assertEqual(report.components_with("review"), ("gpl",))
        self.assertEqual(report.components_with("allow"), ("attrs",))
        by_name = {d.component: d for d in report.decisions}
        self.assertEqual(
            by_name["mongo"],
            ComponentDecision("mongo", "SSPL-1.0 AND MIT", "deny", "denied or not allowlisted: SSPL-1.0"),
        )
        self.assertTrue(by_name["broken"].reason.startswith("malformed expression:"))


if __name__ == "__main__":
    unittest.main()
