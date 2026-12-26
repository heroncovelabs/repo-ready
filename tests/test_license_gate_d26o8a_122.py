import unittest

from repo_ready.license_gate_d26o8a_122 import (
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        expected = OrExpression(
            (LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))
        )
        self.assertEqual(parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"), expected)

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        expected = AndExpression(
            (
                OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
            )
        )
        self.assertEqual(tree, expected)
        self.assertEqual(str(tree), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception(self) -> None:
        tree = parse_expression("MIT OR GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            tree,
            OrExpression((LicenseTerm("MIT"), LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0"))),
        )

    def test_license_refs_and_or_later(self) -> None:
        tree = parse_expression("LicenseRef-Custom AND DocumentRef-spdx:LicenseRef-X AND GPL-2.0+")
        self.assertEqual(
            tree,
            AndExpression(
                (
                    LicenseTerm("LicenseRef-Custom"),
                    LicenseTerm("DocumentRef-spdx:LicenseRef-X"),
                    LicenseTerm("GPL-2.0+"),
                )
            ),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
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
            "(MIT) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
            "MIT Apache-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "(MIT Or Apache-2.0)"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_best_option(self) -> None:
        decision, _ = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(decision, "allow")

    def test_and_takes_worst_operand(self) -> None:
        decision, reasons = evaluate_expression("MIT AND GPL-2.0-only", POLICY)
        self.assertEqual(decision, "review")
        self.assertEqual(reasons, ["GPL-2.0-only is copyleft and requires review"])

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY)[0], "allow")
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND AGPL-3.0-only", POLICY)[0], "deny")
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND Apache-2.0", POLICY)[0], "allow")

    def test_exception_entry_overrides_bare_license(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0], "allow"
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH LLVM-exception", POLICY)[0], "review"
        )

    def test_unlisted_license_is_denied(self) -> None:
        decision, reasons = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision, "deny")
        self.assertEqual(reasons, ["WTFPL is not allowlisted"])

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit AND apache-2.0", POLICY)[0], "allow")

    def test_denylist_beats_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy)[0], "deny")


class TestEvaluateComponents(unittest.TestCase):
    def test_policy_passes_when_all_allowed(self) -> None:
        report = evaluate_components(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR MIT")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report], ["allow", "allow"])

    def test_policy_fails_with_per_component_decisions(self) -> None:
        report = evaluate_components(
            [
                Component("ok", "MIT"),
                Component("copyleft", "LGPL-2.1-only"),
                Component("denied", "AGPL-3.0-only"),
                Component("broken", "MIT XOR Apache-2.0"),
                Component("missing", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.component.name: item.decision for item in report}
        self.assertEqual(
            decisions,
            {
                "ok": "allow",
                "copyleft": "review",
                "denied": "deny",
                "broken": "deny",
                "missing": "deny",
            },
        )
        self.assertEqual([item.component.name for item in report.with_decision("review")], ["copyleft"])
        broken = report.with_decision("deny")[1]
        self.assertTrue(broken.reasons[0].startswith("malformed license expression"))
        self.assertEqual(report.with_decision("deny")[2].reasons, ("no license declared",))

    def test_review_alone_does_not_pass(self) -> None:
        report = evaluate_components([Component("gpl", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
