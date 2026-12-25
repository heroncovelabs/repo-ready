import unittest

from repo_ready.license_gate_d25o1_166 import (
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    Operation,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Operation(
                "OR",
                LicenseTerm("MIT"),
                Operation("AND", LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause")),
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            Operation(
                "AND",
                Operation("OR", LicenseTerm("MIT"), LicenseTerm("Apache-2.0")),
                Operation(
                    "OR",
                    LicenseTerm("BSD-3-Clause"),
                    Operation("AND", LicenseTerm("ISC"), LicenseTerm("Zlib")),
                ),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 AND MIT"),
            Operation(
                "AND",
                LicenseTerm("GPL-2.0-or-later", "Bison-exception-2.2"),
                LicenseTerm("MIT"),
            ),
        )

    def test_license_refs_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom OR GPL-2.0+"),
            Operation("OR", LicenseTerm("DocumentRef-spdx:LicenseRef-custom"), LicenseTerm("GPL-2.0+")),
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_are_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        accepted = {"MIT"}

        def accepts(term: LicenseTerm) -> bool:
            return term.identifier in accepted

        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND Apache-2.0", accepts))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND Apache-2.0", accepts))

    def test_predicate_sees_exception(self) -> None:
        def accepts(term: LicenseTerm) -> bool:
            return term.exception == "Classpath-exception-2.0"

        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", accepts))
        self.assertFalse(evaluate_expression("GPL-2.0-only", accepts))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT AND (", lambda term: True)


class TestEvaluateInventory(unittest.TestCase):
    def decision(self, expression: str) -> str:
        return evaluate_inventory({"pkg": expression}, POLICY).decisions[0].decision

    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            {"requests": "Apache-2.0", "click": "BSD-3-Clause", "attrs": "mit"}, POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.name for d in report.decisions], ["attrs", "click", "requests"])
        self.assertEqual(report.decisions[0].reasons, ("mit is on the allowlist",))

    def test_policy_fail_on_denylist(self) -> None:
        report = evaluate_inventory({"ok": "MIT", "bad": "AGPL-3.0-only"}, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        bad = report.decisions[0]
        self.assertEqual((bad.name, bad.decision), ("bad", "deny"))
        self.assertEqual(bad.reasons, ("AGPL-3.0-only is on the denylist",))

    def test_unlisted_license_fails_closed(self) -> None:
        report = evaluate_inventory({"pkg": "WTFPL"}, POLICY)
        self.assertEqual(report.decisions[0].reasons, ("WTFPL is not on the allowlist",))
        self.assertEqual(report.status, "deny")

    def test_copyleft_review(self) -> None:
        report = evaluate_inventory({"ok": "MIT", "gpl": "GPL-3.0-only"}, POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reasons, ("GPL-3.0-only requires copyleft review",))

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self.decision("AGPL-3.0-only OR MIT"), "allow")
        self.assertEqual(self.decision("AGPL-3.0-only OR GPL-3.0-only"), "review")
        self.assertEqual(self.decision("MIT AND GPL-3.0-only"), "review")
        self.assertEqual(self.decision("MIT AND (GPL-3.0-only OR SSPL-1.0)"), "review")
        self.assertEqual(self.decision("MIT AND GPL-3.0-only OR Apache-2.0"), "allow")
        self.assertEqual(self.decision("MIT AND (GPL-3.0-only OR Apache-2.0) AND SSPL-1.0"), "deny")

    def test_with_exception_policy(self) -> None:
        self.assertEqual(self.decision("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self.decision("GPL-2.0-only"), "review")
        self.assertEqual(self.decision("GPL-2.0-only WITH Bison-exception-2.2"), "review")
        self.assertEqual(self.decision("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_malformed_component_is_denied(self) -> None:
        report = evaluate_inventory({"pkg": "MIT XOR Apache-2.0"}, POLICY)
        decision = report.decisions[0]
        self.assertEqual(decision.decision, "deny")
        self.assertIn("malformed license expression", decision.reasons[0])
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory({}, POLICY).passed)


if __name__ == "__main__":
    unittest.main()
