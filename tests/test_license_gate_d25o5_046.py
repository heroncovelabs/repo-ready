import unittest

from repo_ready.license_gate_d25o5_046 import (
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
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-or-later"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-a:LicenseRef-b AND GPL-2.0+"),
            And((License("DocumentRef-a:LicenseRef-b"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_are_rejected(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_are_rejected(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT / Apache-2.0", "MIT, Apache-2.0"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_lower_case_operators_are_rejected(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "upper case"):
            parse_expression("MIT or Apache-2.0")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_changes_the_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate("MIT OR Apache-2.0 AND BSD-3-Clause", accepted))
        self.assertFalse(evaluate("(MIT OR Apache-2.0) AND BSD-3-Clause", accepted))

    def test_nested_expression(self) -> None:
        expression = "(MIT AND (ISC OR BSD-3-Clause)) OR GPL-3.0-only"
        self.assertTrue(evaluate(expression, {"mit", "bsd-3-clause"}))
        self.assertFalse(evaluate(expression, {"MIT"}))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate(expression, {"MIT"}))
        self.assertFalse(evaluate("GPL-2.0-only", {"GPL-2.0-only WITH Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT AND (", {"MIT"})


class TestEvaluateInventory(unittest.TestCase):
    def _decisions(self, components: dict[str, str]) -> dict[str, str]:
        report = evaluate_inventory(components, POLICY)
        return {d.component: d.decision for d in report.decisions}

    def test_policy_pass(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "attrs": "MIT OR AGPL-3.0-only"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.component for d in report.decisions], ["attrs", "requests"])
        self.assertEqual(report.decisions[0].reasons, ("MIT is allowlisted",))

    def test_policy_fail_on_denylist(self) -> None:
        report = evaluate_inventory({"ok": "MIT", "bad": "MIT AND AGPL-3.0-only"}, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        bad = report.decisions[0]
        self.assertEqual((bad.component, bad.decision), ("bad", "deny"))
        self.assertEqual(bad.reasons, ("AGPL-3.0-only is denylisted",))

    def test_unlisted_license_is_denied(self) -> None:
        report = evaluate_inventory({"mystery": "LicenseRef-Proprietary"}, POLICY)
        self.assertEqual(report.status, "fail")
        self.assertEqual(report.decisions[0].reasons, ("LicenseRef-Proprietary is not on the allowlist",))

    def test_copyleft_review(self) -> None:
        report = evaluate_inventory({"lib": "LGPL-2.1-or-later AND MIT"}, POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reasons, ("LGPL-2.1-or-later requires copyleft review",))

    def test_or_picks_the_best_option(self) -> None:
        self.assertEqual(
            self._decisions(
                {
                    "a": "GPL-2.0-only OR AGPL-3.0-only",
                    "b": "(GPL-2.0-only OR MIT) AND (Apache-2.0 OR AGPL-3.0-only)",
                }
            ),
            {"a": "review", "b": "allow"},
        )

    def test_with_exception_term_overrides_base_license(self) -> None:
        self.assertEqual(
            self._decisions(
                {
                    "jdk": "GPL-2.0-only WITH Classpath-exception-2.0",
                    "other": "GPL-2.0-only WITH Autoconf-exception-2.0",
                    "agpl": "AGPL-3.0-only WITH Classpath-exception-2.0",
                }
            ),
            {"jdk": "allow", "other": "review", "agpl": "deny"},
        )

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(self._decisions({"x": "mit AND apache-2.0"}), {"x": "allow"})

    def test_malformed_expression_fails_closed(self) -> None:
        report = evaluate_inventory({"broken": "MIT XOR Apache-2.0", "ok": "MIT"}, POLICY)
        self.assertEqual(report.status, "fail")
        broken = report.decisions[0]
        self.assertEqual(broken.decision, "deny")
        self.assertTrue(broken.reasons[0].startswith("invalid license expression:"))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory({}, POLICY).passed)


if __name__ == "__main__":
    unittest.main()
