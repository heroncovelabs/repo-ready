import unittest

from repo_ready.license_gate_d24a6_091 import (
    And,
    Decision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denylist=frozenset({"AGPL-3.0-only", "GPL-3.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only"}),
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
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-3.0-only)"),
            Or(
                (
                    And((License("MIT"), Or((License("ISC"), License("Zlib"))))),
                    License("GPL-3.0-only"),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_plus_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(text)
        self.assertIn(message, str(ctx.exception))

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_symbol_operator(self) -> None:
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "end of expression")

    def test_leading_operator(self) -> None:
        self.assert_rejected("OR MIT", "got 'OR'")

    def test_missing_close_paren(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "missing ')'")

    def test_extra_close_paren(self) -> None:
        self.assert_rejected("MIT)", "unbalanced ')'")

    def test_empty_parentheses(self) -> None:
        self.assert_rejected("()", "got ')'")

    def test_with_without_exception(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "expected exception id")

    def test_with_on_group(self) -> None:
        self.assert_rejected("(MIT OR ISC) WITH Foo-exception", "unknown operator 'WITH'")

    def test_non_string(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        decision, reasons = evaluate_expression("GPL-3.0-only OR MIT", POLICY)
        self.assertIs(decision, Decision.ALLOW)
        self.assertEqual(reasons, ("MIT: allowlisted",))

    def test_and_imposes_most_restrictive(self) -> None:
        decision, reasons = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertIs(decision, Decision.REVIEW)
        self.assertEqual(reasons, ("MPL-2.0: copyleft, needs review",))

    def test_precedence_changes_outcome(self) -> None:
        self.assertIs(evaluate_expression("MIT OR MIT AND GPL-3.0-only", POLICY)[0], Decision.ALLOW)
        self.assertIs(
            evaluate_expression("(MIT OR MIT) AND GPL-3.0-only", POLICY)[0], Decision.DENY
        )

    def test_with_exception_full_form_allowlisted(self) -> None:
        decision, _ = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertIs(decision, Decision.ALLOW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        decision, reasons = evaluate_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY)
        self.assertIs(decision, Decision.REVIEW)
        self.assertEqual(reasons, ("GPL-2.0-only WITH GCC-exception-2.0: copyleft, needs review",))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertIs(evaluate_expression("MIT", policy)[0], Decision.DENY)

    def test_unknown_license_fails_closed(self) -> None:
        decision, reasons = evaluate_expression("WTFPL", POLICY)
        self.assertIs(decision, Decision.DENY)
        self.assertEqual(reasons, ("WTFPL: not covered by policy",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertIs(evaluate_expression("apache-2.0", POLICY)[0], Decision.ALLOW)


class TestGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_components(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "GPL-3.0-only OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertIs(report.decision, Decision.ALLOW)
        self.assertEqual([c.decision for c in report.components], [Decision.ALLOW] * 2)

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_components(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "weak", "license": "LGPL-2.1-only"},
                {"name": "strong", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR ISC"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertIs(report.decision, Decision.DENY)
        decisions = {c.name: c for c in report.components}
        self.assertIs(decisions["ok"].decision, Decision.ALLOW)
        self.assertIs(decisions["weak"].decision, Decision.REVIEW)
        self.assertIs(decisions["strong"].decision, Decision.DENY)
        self.assertEqual(decisions["strong"].reasons, ("AGPL-3.0-only: denylisted",))
        self.assertIs(decisions["broken"].decision, Decision.DENY)
        self.assertIn("unknown operator 'XOR'", decisions["broken"].reasons[0])
        self.assertIs(decisions["missing"].decision, Decision.DENY)
        self.assertEqual(decisions["missing"].reasons, ("missing license expression",))

    def test_review_blocks_gate(self) -> None:
        report = evaluate_components([{"name": "moz", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertIs(report.decision, Decision.REVIEW)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
