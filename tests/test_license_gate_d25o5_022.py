import unittest

from repo_ready.license_gate_d25o5_022 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (LicenseTerm("MIT"), AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertEqual(
            node,
            AndExpression(
                (
                    OrExpression((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    OrExpression((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 AND MIT"),
            AndExpression((LicenseTerm("GPL-2.0-or-later", "Bison-exception-2.2"), LicenseTerm("MIT"))),
        )

    def test_license_refs_and_or_later_suffix(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2 OR GPL-2.0+"),
            OrExpression((LicenseTerm("DocumentRef-spdx-tool-1.2:LicenseRef-MIT-Style-2"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(text)
        self.assertIn(fragment, str(caught.exception))

    def test_empty_expression(self) -> None:
        self.assert_rejected("   ", "empty expression")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND", "expected a license identifier, got end of input")
        self.assert_rejected("OR MIT", "expected a license identifier, got 'OR'")
        self.assert_rejected("MIT WITH", "expected an exception identifier")

    def test_with_requires_a_single_license(self) -> None:
        self.assert_rejected("(MIT OR ISC) WITH Classpath-exception-2.0", "unexpected 'WITH'")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT & Apache-2.0", "unknown operator '&'")
        self.assert_rejected("MIT, Apache-2.0", "unknown operator ','")

    def test_lowercase_operator(self) -> None:
        self.assert_rejected("MIT or Apache-2.0", "operator 'or' must be uppercase")

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR ISC")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)


class TestSatisfies(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", accepted))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", accepted))

    def test_case_insensitive_identifiers(self) -> None:
        self.assertTrue(satisfies("mit AND apache-2.0", {"MIT", "Apache-2.0"}))

    def test_with_exception_matches_full_term_or_base(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expression, {"Classpath-exception-2.0"}))


class TestEvaluateExpression(unittest.TestCase):
    def test_or_picks_best_option(self) -> None:
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR MIT", POLICY),
            (ALLOW, ("MIT is on the allowlist",)),
        )

    def test_and_keeps_worst_option(self) -> None:
        decision, reasons = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(decision, REVIEW)
        self.assertEqual(reasons, ("MIT is on the allowlist", "MPL-2.0 requires copyleft review"))

    def test_nested_precedence(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR LGPL-2.1-only AND AGPL-3.0-only", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR LGPL-2.1-only) AND AGPL-3.0-only", POLICY)[0], DENY)
        self.assertEqual(evaluate_expression("(AGPL-3.0-only OR LGPL-2.1-only) AND MIT", POLICY)[0], REVIEW)

    def test_with_exception_term_overrides_base_denial(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY),
            (ALLOW, ("GPL-2.0-only WITH Classpath-exception-2.0 is on the allowlist",)),
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Bison-exception-2.2", POLICY),
            (DENY, ("GPL-2.0-only WITH Bison-exception-2.2 is on the denylist",)),
        )

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL", POLICY), (DENY, ("WTFPL is not on the allowlist",)))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"mit"})
        self.assertEqual(evaluate_expression("MIT", policy)[0], DENY)

    def test_policy_rejects_string_lists(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT AND (ISC"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual(
            {d.name: d.decision for d in report.decisions},
            {"ok": ALLOW, "copyleft": REVIEW, "banned": DENY, "broken": DENY, "missing": DENY},
        )
        self.assertEqual([d.name for d in report.by_decision(DENY)], ["banned", "broken", "missing"])
        broken = report.by_decision(DENY)[1]
        self.assertTrue(broken.reasons[0].startswith("invalid license expression: expected ')'"))

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "mpl", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
